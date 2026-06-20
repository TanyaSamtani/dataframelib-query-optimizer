#include "eager_dataframe.h"
#include "eval_helpers.h"

#include <arrow/api.h>
#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>

namespace dataframelib {

static AggOp parse_agg_op(const std::string& op) {
    if (op == "sum") return AggOp::Sum;
    if (op == "mean") return AggOp::Mean;
    if (op == "count") return AggOp::Count;
    if (op == "min") return AggOp::Min;
    if (op == "max") return AggOp::Max;
    throw std::runtime_error("aggregate: unknown op: " + op);
}

static std::string agg_op_name(AggOp op) {
    switch (op) {
        case AggOp::Sum:   return "sum";
        case AggOp::Mean:  return "mean";
        case AggOp::Count: return "count";
        case AggOp::Min:   return "min";
        case AggOp::Max:   return "max";
    }
    throw std::runtime_error("aggregate: unknown op");
}

static std::pair<std::string, std::string> parse_agg_expr(const Expr& expr) {
    if (expr.empty())
        throw std::runtime_error("aggregate: empty expression");

    const Expr* current = &expr;
    Expr unwrapped;
    if (auto* alias = std::get_if<AliasExpr>(&current->inner())) {
        unwrapped = Expr(alias->expr);
        current = &unwrapped;
    }

    auto* agg = std::get_if<AggExpr>(&current->inner());
    if (!agg)
        throw std::runtime_error("aggregate: expected an aggregation expression");

    Expr inner(agg->expr);
    auto* c = std::get_if<ColExpr>(&inner.inner());
    if (!c)
        throw std::runtime_error("aggregate: aggregation must reference a column");

    return {c->name, agg_op_name(agg->op)};
}

EagerDataFrame EagerDataFrame::group_by(
    const std::vector<std::string>& keys) const
{
    auto copy = *this;
    copy.group_keys_ = keys;
    return copy;
}

EagerDataFrame EagerDataFrame::aggregate(
    const std::vector<std::pair<std::string, std::string>>& agg_specs) const
{
    if (group_keys_.empty())
        throw std::runtime_error("aggregate: call group_by first");

    int64_t n = table_->num_rows();

    std::vector<std::string> row_keys(n);

    for (auto& key_name : group_keys_) {
        auto c = table_->GetColumnByName(key_name);
        if (!c)
            throw std::runtime_error("group_by: column not found: " + key_name);

        int64_t gi = 0;
        for (int ch = 0; ch < c->num_chunks(); ch++) {
            auto chunk = c->chunk(ch);
            for (int64_t i = 0; i < chunk->length(); i++, gi++) {
                auto s = chunk->GetScalar(i).ValueOrDie();
                row_keys[gi] += s->ToString() + "|";
            }
        }
    }

    std::vector<std::string> key_order;
    std::map<std::string, std::vector<int64_t>> groups;

    for (int64_t i = 0; i < n; i++) {
        if (!groups.count(row_keys[i]))
            key_order.push_back(row_keys[i]);
        groups[row_keys[i]].push_back(i);
    }

    auto get_scalar = [](const std::shared_ptr<arrow::ChunkedArray>& col,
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

    std::vector<std::shared_ptr<arrow::Field>> out_fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> out_arrays;

    for (auto& key_name : group_keys_) {
        auto c = table_->GetColumnByName(key_name);
        auto type = c->type();

        std::shared_ptr<arrow::Array> arr;

        if (type->id() == arrow::Type::INT32) {
            arrow::Int32Builder b;
            for (auto& k : key_order) {
                auto s = std::static_pointer_cast<arrow::Int32Scalar>(
                    get_scalar(c, groups[k][0]));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::INT64) {
            arrow::Int64Builder b;
            for (auto& k : key_order) {
                auto s = std::static_pointer_cast<arrow::Int64Scalar>(
                    get_scalar(c, groups[k][0]));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::FLOAT) {
            arrow::FloatBuilder b;
            for (auto& k : key_order) {
                auto s = std::static_pointer_cast<arrow::FloatScalar>(
                    get_scalar(c, groups[k][0]));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::DOUBLE) {
            arrow::DoubleBuilder b;
            for (auto& k : key_order) {
                auto s = std::static_pointer_cast<arrow::DoubleScalar>(
                    get_scalar(c, groups[k][0]));
                s->is_valid ? b.Append(s->value) : b.AppendNull();
            }
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::STRING) {
            arrow::StringBuilder b;
            for (auto& k : key_order) {
                auto s = std::static_pointer_cast<arrow::StringScalar>(
                    get_scalar(c, groups[k][0]));
                if (!s->is_valid) b.AppendNull();
                else b.Append(s->value->ToString());
            }
            b.Finish(&arr);
        }
        else {
            throw std::runtime_error("group_by: unsupported key type");
        }

        out_fields.push_back(arrow::field(key_name, type));
        out_arrays.push_back(make_chunked(arr));
    }

    for (const auto& spec : agg_specs) {
        const std::string& col_name = spec.first;
        AggOp op = parse_agg_op(spec.second);
        std::string out_name = col_name + "_" + spec.second;

        auto c = table_->GetColumnByName(col_name);
        if (!c)
            throw std::runtime_error("aggregate: column not found: " + col_name);

        auto type = c->type();
        bool is_count = (op == AggOp::Count);

        if (!is_count && !is_numeric_type(*type))
            throw std::runtime_error("aggregate: non-numeric column for " + col_name);

        if (is_count) {
            arrow::Int64Builder b;
            for (auto& k : key_order) {
                int64_t cnt = 0;
                for (auto row : groups[k]) {
                    auto s = get_scalar(c, row);
                    if (s && s->is_valid) cnt++;
                }
                b.Append(cnt);
            }

            std::shared_ptr<arrow::Array> arr;
            b.Finish(&arr);

            out_fields.push_back(arrow::field(out_name, arrow::int64()));
            out_arrays.push_back(make_chunked(arr));
        }
        else {
            arrow::DoubleBuilder b;

            for (auto& k : key_order) {
                std::vector<double> vals;

                for (auto row : groups[k]) {
                    int64_t off = 0;
                    for (int ch = 0; ch < c->num_chunks(); ch++) {
                        auto chunk = c->chunk(ch);
                        if (row < off + chunk->length()) {
                            int64_t i = row - off;

                            if (!chunk->IsNull(i)) {
                                switch (type->id()) {
                                    case arrow::Type::INT32: {
                                        auto arr = std::static_pointer_cast<arrow::Int32Array>(chunk);
                                        vals.push_back(arr->Value(i));
                                        break;
                                    }
                                    case arrow::Type::INT64: {
                                        auto arr = std::static_pointer_cast<arrow::Int64Array>(chunk);
                                        vals.push_back(arr->Value(i));
                                        break;
                                    }
                                    case arrow::Type::FLOAT: {
                                        auto arr = std::static_pointer_cast<arrow::FloatArray>(chunk);
                                        vals.push_back(arr->Value(i));
                                        break;
                                    }
                                    case arrow::Type::DOUBLE: {
                                        auto arr = std::static_pointer_cast<arrow::DoubleArray>(chunk);
                                        vals.push_back(arr->Value(i));
                                        break;
                                    }
                                    default: break;
                                }
                            }
                            break;
                        }
                        off += chunk->length();
                    }
                }

                if (vals.empty()) {
                    b.AppendNull();
                    continue;
                }

                double res = 0;
                switch (op) {
                    case AggOp::Sum:
                        res = std::accumulate(vals.begin(), vals.end(), 0.0);
                        break;
                    case AggOp::Mean:
                        res = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
                        break;
                    case AggOp::Min:
                        res = *std::min_element(vals.begin(), vals.end());
                        break;
                    case AggOp::Max:
                        res = *std::max_element(vals.begin(), vals.end());
                        break;
                    default: break;
                }

                b.Append(res);
            }

            std::shared_ptr<arrow::Array> arr;
            b.Finish(&arr);

            out_fields.push_back(arrow::field(out_name, arrow::float64()));
            out_arrays.push_back(make_chunked(arr));
        }
    }

    return EagerDataFrame(
        arrow::Table::Make(std::make_shared<arrow::Schema>(out_fields), out_arrays));
}

EagerDataFrame EagerDataFrame::aggregate(
    const std::vector<std::pair<std::string, Expr>>& agg_specs) const
{
    std::vector<std::pair<std::string, std::string>> parsed;
    parsed.reserve(agg_specs.size());

    for (const auto& [out_name, expr] : agg_specs) {
        if (out_name.empty())
            throw std::runtime_error("aggregate: output name cannot be empty");
        parsed.push_back(parse_agg_expr(expr));
    }

    auto result = aggregate(parsed);
    auto table = result.table();

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;
    fields.reserve(table->num_columns());
    arrays.reserve(table->num_columns());

    for (int i = 0; i < table->num_columns(); i++) {
        auto field = table->schema()->field(i);
        if (i >= static_cast<int>(group_keys_.size())) {
            int agg_idx = i - static_cast<int>(group_keys_.size());
            field = arrow::field(agg_specs[agg_idx].first, field->type());
        }
        fields.push_back(field);
        arrays.push_back(table->column(i));
    }

    return EagerDataFrame(
        arrow::Table::Make(std::make_shared<arrow::Schema>(fields), arrays));
}

} // namespace dataframelib
