#pragma once

#include <arrow/api.h>

#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../expression/expression.h"

namespace dataframelib {

class EagerDataFrame {
public:
    explicit EagerDataFrame(std::shared_ptr<arrow::Table> table);

    static EagerDataFrame from_columns(
        const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& columns);

    static EagerDataFrame read_csv(const std::string& path);
    static EagerDataFrame read_parquet(const std::string& path);

    void write_csv(const std::string& path) const;
    void write_parquet(const std::string& path) const;

    EagerDataFrame select(std::initializer_list<std::string> col_names) const {
        return select(std::vector<std::string>(col_names.begin(), col_names.end()));
    }
    EagerDataFrame select(const std::vector<std::string>& col_names) const;
    EagerDataFrame select(std::initializer_list<Expr> exprs) const {
        return select(std::vector<Expr>(exprs.begin(), exprs.end()));
    }
    EagerDataFrame select(const std::vector<Expr>& exprs) const;
    /// Used by the lazy engine and optimizer (expression projections).
    EagerDataFrame select_exprs(const std::vector<Expr>& exprs) const;

    EagerDataFrame filter(const Expr& predicate) const;

    EagerDataFrame with_column(const std::string& name, const Expr& expr) const;

    EagerDataFrame sort(const std::vector<std::string>& cols, bool asc = true) const;

    EagerDataFrame head(int64_t n) const;

    EagerDataFrame group_by(const std::vector<std::string>& keys) const;

    EagerDataFrame aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_specs) const;
    EagerDataFrame aggregate(
        const std::vector<std::pair<std::string, Expr>>& agg_specs) const;

    EagerDataFrame join(const EagerDataFrame& other,
                        const std::vector<std::string>& on,
                        const std::string& how = "inner") const;

    void print() const;

    int64_t num_rows() const { return table_->num_rows(); }
    int64_t num_columns() const { return table_->num_columns(); }

    std::shared_ptr<arrow::Schema> schema() const {
        return table_->schema();
    }

    std::shared_ptr<arrow::Table> table() const {
        return table_;
    }

private:
    std::shared_ptr<arrow::Table> table_;
    std::vector<std::string> group_keys_;

    std::shared_ptr<arrow::ChunkedArray> evaluate(const Expr& expr) const;
};

} // namespace dataframelib
