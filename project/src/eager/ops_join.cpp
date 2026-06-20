#include "eager_dataframe.h"
#include "eval_helpers.h"

#include <arrow/api.h>
#include <stdexcept>
#include <algorithm>
#include <map>

namespace dataframelib {

// simple hash join (inner / left / outer)
EagerDataFrame EagerDataFrame::join(const EagerDataFrame& other,
                                     const std::vector<std::string>& on,
                                     const std::string& how) const {

    if (how != "inner" && how != "left" && how != "outer")
        throw std::runtime_error("join: invalid type");

    int64_t ln = table_->num_rows();
    int64_t rn = other.table_->num_rows();

    // fetch scalar from chunked column
    auto get_scalar = [](const std::shared_ptr<arrow::Table>& t,
                         int col_idx, int64_t row) {
        auto col = t->column(col_idx);
        int64_t off = 0;

        for (int c = 0; c < col->num_chunks(); c++) {
            auto chunk = col->chunk(c);
            if (row < off + chunk->length())
                return chunk->GetScalar(row - off).ValueOrDie();
            off += chunk->length();
        }
        return std::shared_ptr<arrow::Scalar>{};
    };

    // build key for a row
    auto make_key = [&](const std::shared_ptr<arrow::Table>& t,
                        int64_t row) {
        std::string key;

        for (auto& k : on) {
            auto col = t->GetColumnByName(k);

            int64_t off = 0;
            for (int c = 0; c < col->num_chunks(); c++) {
                auto chunk = col->chunk(c);
                if (row < off + chunk->length()) {
                    key += chunk->GetScalar(row - off)
                               .ValueOrDie()->ToString() + "|";
                    break;
                }
                off += chunk->length();
            }
        }
        return key;
    };

    // build hash map from right table
    std::map<std::string, std::vector<int64_t>> right_map;
    for (int64_t i = 0; i < rn; i++)
        right_map[make_key(other.table_, i)].push_back(i);

    // find matching pairs
    std::vector<std::pair<int64_t, int64_t>> pairs;
    std::vector<bool> right_used(rn, false);

    for (int64_t li = 0; li < ln; li++) {
        auto key = make_key(table_, li);
        auto it  = right_map.find(key);

        if (it != right_map.end()) {
            for (auto ri : it->second) {
                pairs.emplace_back(li, ri);
                right_used[ri] = true;
            }
        }
        else if (how == "left" || how == "outer") {
            pairs.emplace_back(li, -1);
        }
    }

    // add unmatched right rows (outer join)
    if (how == "outer") {
        for (int64_t ri = 0; ri < rn; ri++) {
            if (!right_used[ri])
                pairs.emplace_back(-1, ri);
        }
    }

    std::vector<std::shared_ptr<arrow::Field>> out_fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> out_arrays;

    // build one column
    auto build_column = [&](const std::shared_ptr<arrow::Table>& src,
                            int col_idx,
                            bool from_left) {

        auto type = src->schema()->field(col_idx)->type();
        std::shared_ptr<arrow::Array> out;

        auto append = [&]<typename Builder, typename ScalarT>() {
            Builder b;

            for (auto& [li, ri] : pairs) {
                std::shared_ptr<arrow::Table> tbl = src;
                int64_t row = from_left ? li : ri;
                int ci = col_idx;

                // Full outer: right-only rows have li == -1; coalesce join keys from the right side.
                if (how == "outer" && from_left && li < 0 && ri >= 0) {
                    const std::string& fname = tbl->schema()->field(ci)->name();
                    if (std::find(on.begin(), on.end(), fname) != on.end()) {
                        int rci = other.table_->schema()->GetFieldIndex(fname);
                        if (rci >= 0) {
                            tbl = other.table_;
                            row = ri;
                            ci = rci;
                        }
                    }
                }

                if (row < 0) {
                    b.AppendNull();
                    continue;
                }

                auto s = std::static_pointer_cast<ScalarT>(
                    get_scalar(tbl, ci, row));

                if (!s || !s->is_valid) b.AppendNull();
                else b.Append(s->value);
            }

            b.Finish(&out);
        };

        if (type->id() == arrow::Type::INT32)
            append.template operator()<arrow::Int32Builder, arrow::Int32Scalar>();
        else if (type->id() == arrow::Type::INT64)
            append.template operator()<arrow::Int64Builder, arrow::Int64Scalar>();
        else if (type->id() == arrow::Type::FLOAT)
            append.template operator()<arrow::FloatBuilder, arrow::FloatScalar>();
        else if (type->id() == arrow::Type::DOUBLE)
            append.template operator()<arrow::DoubleBuilder, arrow::DoubleScalar>();
        else if (type->id() == arrow::Type::STRING) {
            arrow::StringBuilder b;

            for (auto& [li, ri] : pairs) {
                std::shared_ptr<arrow::Table> tbl = src;
                int64_t row = from_left ? li : ri;
                int ci = col_idx;

                if (how == "outer" && from_left && li < 0 && ri >= 0) {
                    const std::string& fname = tbl->schema()->field(ci)->name();
                    if (std::find(on.begin(), on.end(), fname) != on.end()) {
                        int rci = other.table_->schema()->GetFieldIndex(fname);
                        if (rci >= 0) {
                            tbl = other.table_;
                            row = ri;
                            ci = rci;
                        }
                    }
                }

                if (row < 0) {
                    b.AppendNull();
                    continue;
                }

                auto s = std::static_pointer_cast<arrow::StringScalar>(
                    get_scalar(tbl, ci, row));

                if (!s || !s->is_valid) b.AppendNull();
                else b.Append(s->value->ToString());
            }

            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::BOOL) {
            arrow::BooleanBuilder b;

            for (auto& [li, ri] : pairs) {
                std::shared_ptr<arrow::Table> tbl = src;
                int64_t row = from_left ? li : ri;
                int ci = col_idx;

                if (how == "outer" && from_left && li < 0 && ri >= 0) {
                    const std::string& fname = tbl->schema()->field(ci)->name();
                    if (std::find(on.begin(), on.end(), fname) != on.end()) {
                        int rci = other.table_->schema()->GetFieldIndex(fname);
                        if (rci >= 0) {
                            tbl = other.table_;
                            row = ri;
                            ci = rci;
                        }
                    }
                }

                if (row < 0) {
                    b.AppendNull();
                    continue;
                }

                auto s = std::static_pointer_cast<arrow::BooleanScalar>(
                    get_scalar(tbl, ci, row));

                if (!s || !s->is_valid) b.AppendNull();
                else b.Append(s->value);
            }

            b.Finish(&out);
        }
        else {
            throw std::runtime_error("join: unsupported type");
        }

        return make_chunked(out);
    };

    // left columns
    for (int ci = 0; ci < table_->num_columns(); ci++) {
        out_fields.push_back(table_->schema()->field(ci));
        out_arrays.push_back(build_column(table_, ci, true));
    }

    // right columns (skip join keys)
    for (int ci = 0; ci < other.table_->num_columns(); ci++) {
        auto name = other.table_->schema()->field(ci)->name();

        if (std::find(on.begin(), on.end(), name) != on.end())
            continue;

        out_fields.push_back(other.table_->schema()->field(ci));
        out_arrays.push_back(build_column(other.table_, ci, false));
    }

    return EagerDataFrame(
        arrow::Table::Make(std::make_shared<arrow::Schema>(out_fields), out_arrays));
}

} // namespace dataframelib