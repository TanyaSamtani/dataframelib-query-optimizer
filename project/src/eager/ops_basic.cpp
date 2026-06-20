#include "eager_dataframe.h"
#include "eval_helpers.h"

#include <arrow/api.h>
#include <algorithm>
#include <stdexcept>

namespace dataframelib {

EagerDataFrame EagerDataFrame::head(int64_t n) const {
    return EagerDataFrame(table_->Slice(0, n));
}

EagerDataFrame EagerDataFrame::select(const std::vector<std::string>& col_names) const {
    std::vector<Expr> exprs;
    exprs.reserve(col_names.size());
    for (const auto& c : col_names)
        exprs.push_back(col(c));
    return select_exprs(exprs);
}

EagerDataFrame EagerDataFrame::select(const std::vector<Expr>& exprs) const {
    return select_exprs(exprs);
}

EagerDataFrame EagerDataFrame::select_exprs(const std::vector<Expr>& exprs) const {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;

    for (const auto& e : exprs) {
        std::string name;

        if (auto* a = std::get_if<AliasExpr>(&e.inner())) {
            name = a->name;
        }
        else if (auto* c = std::get_if<ColExpr>(&e.inner())) {
            name = c->name;
        }
        else {
            name = "expr_" + std::to_string(fields.size());
        }

        auto arr = evaluate(e);
        fields.push_back(arrow::field(name, arr->type()));
        arrays.push_back(arr);
    }

    return EagerDataFrame(
        arrow::Table::Make(std::make_shared<arrow::Schema>(fields), arrays));
}

EagerDataFrame EagerDataFrame::filter(const Expr& pred) const {
    auto mask_col = evaluate(pred);

    if (!is_bool_type(*mask_col->type()))
        throw std::runtime_error("filter: predicate must be boolean");

    if (mask_col->length() == 1 && table_->num_rows() > 1) {
        auto chunk = std::static_pointer_cast<arrow::BooleanArray>(
            mask_col->chunk(0));
        bool val = !chunk->IsNull(0) && chunk->Value(0);
        arrow::BooleanBuilder builder;
        for (int64_t i = 0; i < table_->num_rows(); i++)
            builder.Append(val);
        std::shared_ptr<arrow::Array> arr;
        builder.Finish(&arr);
        mask_col = make_chunked(arr);
    }
    std::vector<bool> mask;
    mask.reserve(mask_col->length());

    for (int c = 0; c < mask_col->num_chunks(); c++) {
        auto chunk = std::static_pointer_cast<arrow::BooleanArray>(
            mask_col->chunk(c));

        for (int64_t i = 0; i < chunk->length(); i++) {
            mask.push_back(!chunk->IsNull(i) && chunk->Value(i));
        }
    }

    std::vector<std::shared_ptr<arrow::ChunkedArray>> new_cols;

    for (int ci = 0; ci < table_->num_columns(); ci++) {
        auto col_arr = table_->column(ci);
        auto type = col_arr->type();

        std::shared_ptr<arrow::Array> out;

        if (type->id() == arrow::Type::INT32) {
            arrow::Int32Builder b;
            int64_t gi = 0;

            for (int ch = 0; ch < col_arr->num_chunks(); ch++) {
                auto arr = std::static_pointer_cast<arrow::Int32Array>(col_arr->chunk(ch));

                for (int64_t i = 0; i < arr->length(); i++, gi++) {
                    if (!mask[gi]) continue;
                    arr->IsNull(i) ? b.AppendNull() : b.Append(arr->Value(i));
                }
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::INT64) {
            arrow::Int64Builder b;
            int64_t gi = 0;

            for (int ch = 0; ch < col_arr->num_chunks(); ch++) {
                auto arr = std::static_pointer_cast<arrow::Int64Array>(col_arr->chunk(ch));

                for (int64_t i = 0; i < arr->length(); i++, gi++) {
                    if (!mask[gi]) continue;
                    arr->IsNull(i) ? b.AppendNull() : b.Append(arr->Value(i));
                }
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::FLOAT) {
            arrow::FloatBuilder b;
            int64_t gi = 0;

            for (int ch = 0; ch < col_arr->num_chunks(); ch++) {
                auto arr = std::static_pointer_cast<arrow::FloatArray>(col_arr->chunk(ch));

                for (int64_t i = 0; i < arr->length(); i++, gi++) {
                    if (!mask[gi]) continue;
                    arr->IsNull(i) ? b.AppendNull() : b.Append(arr->Value(i));
                }
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::DOUBLE) {
            arrow::DoubleBuilder b;
            int64_t gi = 0;

            for (int ch = 0; ch < col_arr->num_chunks(); ch++) {
                auto arr = std::static_pointer_cast<arrow::DoubleArray>(col_arr->chunk(ch));

                for (int64_t i = 0; i < arr->length(); i++, gi++) {
                    if (!mask[gi]) continue;
                    arr->IsNull(i) ? b.AppendNull() : b.Append(arr->Value(i));
                }
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::STRING) {
            arrow::StringBuilder b;
            int64_t gi = 0;

            for (int ch = 0; ch < col_arr->num_chunks(); ch++) {
                auto arr = std::static_pointer_cast<arrow::StringArray>(col_arr->chunk(ch));

                for (int64_t i = 0; i < arr->length(); i++, gi++) {
                    if (!mask[gi]) continue;
                    arr->IsNull(i) ? b.AppendNull() : b.Append(arr->GetString(i));
                }
            }
            b.Finish(&out);
        }
        else if (type->id() == arrow::Type::BOOL) {
            arrow::BooleanBuilder b;
            int64_t gi = 0;

            for (int ch = 0; ch < col_arr->num_chunks(); ch++) {
                auto arr = std::static_pointer_cast<arrow::BooleanArray>(col_arr->chunk(ch));

                for (int64_t i = 0; i < arr->length(); i++, gi++) {
                    if (!mask[gi]) continue;
                    arr->IsNull(i) ? b.AppendNull() : b.Append(arr->Value(i));
                }
            }
            b.Finish(&out);
        }
        else {
            throw std::runtime_error("filter: unsupported type");
        }

        new_cols.push_back(make_chunked(out));
    }

    return EagerDataFrame(
        arrow::Table::Make(table_->schema(), new_cols));
}

EagerDataFrame EagerDataFrame::with_column(const std::string& name,
                                           const Expr& expr) const {
    auto arr = evaluate(expr);
    auto field = arrow::field(name, arr->type());

    int idx = table_->schema()->GetFieldIndex(name);
    std::shared_ptr<arrow::Table> new_t;

    if (idx >= 0) {
        auto r = table_->SetColumn(idx, field, arr);
        if (!r.ok())
            throw std::runtime_error(r.status().ToString());
        new_t = r.ValueOrDie();
    }
    else {
        auto r = table_->AddColumn(table_->num_columns(), field, arr);
        if (!r.ok())
            throw std::runtime_error(r.status().ToString());
        new_t = r.ValueOrDie();
    }

    return EagerDataFrame(new_t);
}

} // namespace dataframelib
