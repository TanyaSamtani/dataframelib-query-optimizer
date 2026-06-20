#include "eager_dataframe.h"
#include "eval_helpers.h"

#include <arrow/api.h>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <optional>

namespace dataframelib {

// sort rows based on given columns (stable)
EagerDataFrame EagerDataFrame::sort(const std::vector<std::string>& cols,
                                    bool asc) const {
    int64_t n = table_->num_rows();

    // initial indices [0..n-1]
    std::vector<int64_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);

    // store flattened values for comparison
    struct SortCol {
        bool is_str;
        std::vector<std::optional<double>> num;
        std::vector<std::optional<std::string>> str;
    };

    std::vector<SortCol> sort_cols;

    for (auto& name : cols) {
        auto col = table_->GetColumnByName(name);
        if (!col)
            throw std::runtime_error("sort: column not found: " + name);

        SortCol sc;
        sc.is_str = is_string_type(*col->type());

        if (sc.is_str) {
            sc.str = extract_string_column(*col);
        } else {
            sc.num.reserve(col->length());

            for (int c = 0; c < col->num_chunks(); c++) {
                auto chunk = col->chunk(c);

                for (int64_t i = 0; i < chunk->length(); i++) {
                    if (chunk->IsNull(i)) {
                        sc.num.push_back(std::nullopt);
                        continue;
                    }

                    switch (chunk->type()->id()) {
                        case arrow::Type::INT32:
                            sc.num.push_back(
                                std::static_pointer_cast<arrow::Int32Array>(chunk)->Value(i));
                            break;
                        case arrow::Type::INT64:
                            sc.num.push_back(
                                std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(i));
                            break;
                        case arrow::Type::FLOAT:
                            sc.num.push_back(
                                std::static_pointer_cast<arrow::FloatArray>(chunk)->Value(i));
                            break;
                        case arrow::Type::DOUBLE:
                            sc.num.push_back(
                                std::static_pointer_cast<arrow::DoubleArray>(chunk)->Value(i));
                            break;
                        default:
                            throw std::runtime_error("sort: unsupported type");
                    }
                }
            }
        }

        sort_cols.push_back(std::move(sc));
    }

    // comparator across multiple columns
    std::stable_sort(idx.begin(), idx.end(),
        [&](int64_t a, int64_t b) {
            for (auto& sc : sort_cols) {
                if (sc.is_str) {
                    auto& av = sc.str[a];
                    auto& bv = sc.str[b];

                    if (!av && !bv) continue;
                    if (!av) return false;
                    if (!bv) return true;

                    if (*av != *bv)
                        return asc ? (*av < *bv) : (*av > *bv);
                } else {
                    auto& av = sc.num[a];
                    auto& bv = sc.num[b];

                    if (!av && !bv) continue;
                    if (!av) return false;
                    if (!bv) return true;

                    if (*av != *bv)
                        return asc ? (*av < *bv) : (*av > *bv);
                }
            }
            return false;
        });

    // helper to fetch value by global row index
    auto get_val = [](const std::shared_ptr<arrow::ChunkedArray>& col,
                      int64_t row) {
        int64_t off = 0;

        for (int c = 0; c < col->num_chunks(); c++) {
            auto chunk = col->chunk(c);

            if (row < off + chunk->length())
                return chunk->GetScalar(row - off).ValueOrDie();

            off += chunk->length();
        }

        return std::shared_ptr<arrow::Scalar>{};
    };

    std::vector<std::shared_ptr<arrow::ChunkedArray>> new_cols;

    for (int ci = 0; ci < table_->num_columns(); ci++) {
        auto col  = table_->column(ci);
        auto type = col->type();

        std::shared_ptr<arrow::Array> out;

        if (type->id() == arrow::Type::INT32) {
            arrow::Int32Builder b;
            for (auto i : idx) {
                auto s = std::static_pointer_cast<arrow::Int32Scalar>(get_val(col, i));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::INT64) {
            arrow::Int64Builder b;
            for (auto i : idx) {
                auto s = std::static_pointer_cast<arrow::Int64Scalar>(get_val(col, i));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::FLOAT) {
            arrow::FloatBuilder b;
            for (auto i : idx) {
                auto s = std::static_pointer_cast<arrow::FloatScalar>(get_val(col, i));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::DOUBLE) {
            arrow::DoubleBuilder b;
            for (auto i : idx) {
                auto s = std::static_pointer_cast<arrow::DoubleScalar>(get_val(col, i));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::STRING) {
            arrow::StringBuilder b;
            for (auto i : idx) {
                auto s = std::static_pointer_cast<arrow::StringScalar>(get_val(col, i));
                if (!s->is_valid) b.AppendNull();
                else b.Append(s->value->ToString());
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::BOOL) {
            arrow::BooleanBuilder b;
            for (auto i : idx) {
                auto s = std::static_pointer_cast<arrow::BooleanScalar>(get_val(col, i));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&out);
        }
        else {
            throw std::runtime_error("sort: unsupported type");
        }

        new_cols.push_back(make_chunked(out));
    }

    return EagerDataFrame(
        arrow::Table::Make(table_->schema(), new_cols));
}

} // namespace dataframelib