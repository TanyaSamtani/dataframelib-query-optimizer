#include "eager_dataframe.h"
#include "eval_helpers.h"
#include "../io/io.h"

#include <arrow/api.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace dataframelib {

static bool is_supported_dataframe_type(const arrow::DataType& type) {
    return type.id() == arrow::Type::INT32 ||
           type.id() == arrow::Type::INT64 ||
           type.id() == arrow::Type::FLOAT ||
           type.id() == arrow::Type::DOUBLE ||
           type.id() == arrow::Type::STRING ||
           type.id() == arrow::Type::BOOL;
}

static void validate_table_schema(const std::shared_ptr<arrow::Table>& table) {
    if (!table)
        throw std::runtime_error("EagerDataFrame: table cannot be null");

    for (int i = 0; i < table->schema()->num_fields(); i++) {
        const auto& field = table->schema()->field(i);
        if (!is_supported_dataframe_type(*field->type())) {
            throw std::runtime_error(
                "unsupported column type for '" + field->name() + "': " +
                field->type()->ToString());
        }
    }
}

std::shared_ptr<arrow::ChunkedArray> apply_binary(
    const arrow::ChunkedArray& left,
    const arrow::ChunkedArray& right,
    BinaryOp op);

std::shared_ptr<arrow::ChunkedArray> apply_unary(
    const arrow::ChunkedArray& col,
    UnaryOp op);

std::shared_ptr<arrow::ChunkedArray> apply_str_match(
    const arrow::ChunkedArray& col,
    StrMatchOp op,
    const std::string& pattern);

std::shared_ptr<arrow::ChunkedArray> apply_agg(
    const arrow::ChunkedArray& col,
    AggOp op);

EagerDataFrame::EagerDataFrame(std::shared_ptr<arrow::Table> table)
    : table_(std::move(table)) {
    validate_table_schema(table_);
}

EagerDataFrame EagerDataFrame::from_columns(
    const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& cols)
{
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;

    for (auto& [name, arr] : cols) {
        auto chunked = make_chunked(arr);
        fields.push_back(arrow::field(name, chunked->type()));
        arrays.push_back(std::move(chunked));
    }

    auto schema = std::make_shared<arrow::Schema>(fields);
    return EagerDataFrame(arrow::Table::Make(schema, arrays));
}

EagerDataFrame EagerDataFrame::read_csv(const std::string& path) {
    auto res = load_csv_table(path);
    if (!res.ok())
        throw std::runtime_error("read_csv: " + res.status().ToString());
    return EagerDataFrame(res.ValueOrDie());
}

EagerDataFrame EagerDataFrame::read_parquet(const std::string& path) {
    auto res = load_parquet_table(path);
    if (!res.ok())
        throw std::runtime_error("read_parquet: " + res.status().ToString());
    return EagerDataFrame(res.ValueOrDie());
}

void EagerDataFrame::write_csv(const std::string& path) const {
    auto st = save_csv_table(table_, path);
    if (!st.ok())
        throw std::runtime_error("write_csv: " + st.ToString());
}

void EagerDataFrame::write_parquet(const std::string& path) const {
    auto st = save_parquet_table(table_, path);
    if (!st.ok())
        throw std::runtime_error("write_parquet: " + st.ToString());
}

std::shared_ptr<arrow::ChunkedArray>
EagerDataFrame::evaluate(const Expr& expr) const {
    if (expr.empty())
        throw std::runtime_error("evaluate: empty expression");

    return std::visit(
        [&](auto&& node) -> std::shared_ptr<arrow::ChunkedArray> {
            using T = std::decay_t<decltype(node)>;

            if constexpr (std::is_same_v<T, ColExpr>) {
                auto c = table_->GetColumnByName(node.name);
                if (!c)
                    throw std::runtime_error("Column not found: " + node.name);
                return c;
            }
            else if constexpr (std::is_same_v<T, LitExpr>) {
                return lit_to_chunked(node);
            }
            else if constexpr (std::is_same_v<T, AliasExpr>) {
                return evaluate(Expr(node.expr));
            }
            else if constexpr (std::is_same_v<T, BinaryExpr>) {
                auto left = evaluate(Expr(node.left));
                auto right = evaluate(Expr(node.right));

                int64_t len = std::max(left->length(), right->length());

                if (left->length() == 1 && len > 1)
                    left = broadcast_scalar(*left, len);

                if (right->length() == 1 && len > 1)
                    right = broadcast_scalar(*right, len);

                return apply_binary(*left, *right, node.op);
            }
            else if constexpr (std::is_same_v<T, UnaryExpr>) {
                auto val = evaluate(Expr(node.expr));
                return apply_unary(*val, node.op);
            }
            else if constexpr (std::is_same_v<T, StrMatchExpr>) {
                auto val = evaluate(Expr(node.expr));
                return apply_str_match(*val, node.op, node.pattern);
            }
            else if constexpr (std::is_same_v<T, AggExpr>) {
                auto val = evaluate(Expr(node.expr));
                return apply_agg(*val, node.op);
            }

            throw std::runtime_error("evaluate: unknown expr");
        },
        expr.inner());
}

} // namespace dataframelib
