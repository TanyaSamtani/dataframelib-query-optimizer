#pragma once

#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <arrow/api.h>

#include "../expression/expression.h"
#include "../eager/eager_dataframe.h"

namespace dataframelib {

struct PlanNode {
    virtual ~PlanNode() = default;
    virtual EagerDataFrame execute() const = 0;
    virtual std::string label() const = 0;
    std::shared_ptr<PlanNode> input;
};

struct ScanCsvNode : PlanNode {
    std::string path;
    explicit ScanCsvNode(std::string p) : path(std::move(p)) {}
    EagerDataFrame execute() const override {
        return EagerDataFrame::read_csv(path);
    }
    std::string label() const override {
        return "ScanCSV\\n" + path;
    }
};

struct ScanParquetNode : PlanNode {
    std::string path;
    explicit ScanParquetNode(std::string p) : path(std::move(p)) {}
    EagerDataFrame execute() const override {
        return EagerDataFrame::read_parquet(path);
    }
    std::string label() const override {
        return "ScanParquet\\n" + path;
    }
};

struct FilterNode : PlanNode {
    Expr predicate;
    FilterNode(std::shared_ptr<PlanNode> in, const Expr& pred) {
        input = std::move(in);
        predicate = pred;
    }
    EagerDataFrame execute() const override {
        return input->execute().filter(predicate);
    }
    std::string label() const override { return "Filter"; }
};

struct SelectNode : PlanNode {
    std::vector<Expr> exprs;
    SelectNode(std::shared_ptr<PlanNode> in, std::vector<Expr> e) {
        input = std::move(in);
        exprs = std::move(e);
    }
    EagerDataFrame execute() const override {
        return input->execute().select_exprs(exprs);
    }
    std::string label() const override { return "Select"; }
};

struct WithColumnNode : PlanNode {
    std::string name;
    Expr expr;
    WithColumnNode(std::shared_ptr<PlanNode> in, std::string n, const Expr& e) {
        input = std::move(in);
        name  = std::move(n);
        expr  = e;
    }
    EagerDataFrame execute() const override {
        return input->execute().with_column(name, expr);
    }
    std::string label() const override {
        return "WithColumn\\n" + name;
    }
};

struct SortNode : PlanNode {
    std::vector<std::string> cols;
    bool asc;
    SortNode(std::shared_ptr<PlanNode> in, std::vector<std::string> c, bool a) {
        input = std::move(in);
        cols  = std::move(c);
        asc   = a;
    }
    EagerDataFrame execute() const override {
        return input->execute().sort(cols, asc);
    }
    std::string label() const override { return "Sort"; }
};

struct LimitNode : PlanNode {
    int64_t n;
    LimitNode(std::shared_ptr<PlanNode> in, int64_t n_) {
        input = std::move(in);
        n = n_;
    }
    EagerDataFrame execute() const override {
        return input->execute().head(n);
    }
    std::string label() const override {
        return "Limit\\n" + std::to_string(n);
    }
};

struct AggregateNode : PlanNode {
    std::vector<std::string> keys;
    std::vector<std::pair<std::string, std::string>> agg_specs;
    AggregateNode(std::shared_ptr<PlanNode> in,
                  std::vector<std::string> k,
                  std::vector<std::pair<std::string, std::string>> specs) {
        input   = std::move(in);
        keys    = std::move(k);
        agg_specs = std::move(specs);
    }
    EagerDataFrame execute() const override {
        return input->execute().group_by(keys).aggregate(agg_specs);
    }
    std::string label() const override { return "Aggregate"; }
};

struct AggregateExprNode : PlanNode {
    std::vector<std::string> keys;
    std::vector<std::pair<std::string, Expr>> agg_specs;
    AggregateExprNode(std::shared_ptr<PlanNode> in,
                      std::vector<std::string> k,
                      std::vector<std::pair<std::string, Expr>> specs) {
        input = std::move(in);
        keys = std::move(k);
        agg_specs = std::move(specs);
    }
    EagerDataFrame execute() const override {
        return input->execute().group_by(keys).aggregate(agg_specs);
    }
    std::string label() const override { return "Aggregate"; }
};

struct JoinNode : PlanNode {
    std::shared_ptr<PlanNode> right_input;
    std::vector<std::string> on;
    std::string how;
    JoinNode(std::shared_ptr<PlanNode> left,
             std::shared_ptr<PlanNode> right,
             std::vector<std::string> on_,
             std::string how_) {
        input       = std::move(left);
        right_input = std::move(right);
        on          = std::move(on_);
        how         = std::move(how_);
    }
    EagerDataFrame execute() const override {
        auto left_df  = input->execute();
        auto right_df = right_input->execute();
        return left_df.join(right_df, on, how);
    }
    std::string label() const override {
        return "Join\\n" + how;
    }
};

class LazyDataFrame {
public:
    LazyDataFrame(std::shared_ptr<PlanNode> node,
                  std::vector<std::string> pending_keys = {});

    static LazyDataFrame scan_csv(const std::string& path);
    static LazyDataFrame scan_parquet(const std::string& path);

    LazyDataFrame filter(const Expr& pred) const;
    LazyDataFrame select(std::initializer_list<std::string> col_names) const {
        return select(std::vector<std::string>(col_names.begin(), col_names.end()));
    }
    LazyDataFrame select(const std::vector<std::string>& col_names) const;
    LazyDataFrame select(std::initializer_list<Expr> exprs) const {
        return select(std::vector<Expr>(exprs.begin(), exprs.end()));
    }
    LazyDataFrame select(const std::vector<Expr>& exprs) const;
    LazyDataFrame with_column(const std::string& name, const Expr& expr) const;
    LazyDataFrame sort(const std::vector<std::string>& cols,
                       bool asc = true) const;
    LazyDataFrame head(int64_t n) const;
    LazyDataFrame group_by(const std::vector<std::string>& keys) const;
    LazyDataFrame aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_specs) const;
    LazyDataFrame aggregate(
        const std::vector<std::pair<std::string, Expr>>& agg_specs) const;
    LazyDataFrame join(const LazyDataFrame& other,
                       const std::vector<std::string>& on,
                       const std::string& how = "inner") const;

    EagerDataFrame collect() const;
    void explain(const std::string& path) const;
    void plan_path(const std::string& path) const { explain(path); }
    void sink_csv(const std::string& path) const;
    void sink_parquet(const std::string& path) const;

    std::shared_ptr<PlanNode> root() const { return root_; }

private:
    std::shared_ptr<PlanNode> root_;
    std::vector<std::string> pending_keys_;
};

} // namespace dataframelib
