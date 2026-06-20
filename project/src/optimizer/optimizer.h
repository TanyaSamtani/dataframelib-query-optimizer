#pragma once

#include <memory>

#include "../lazy/lazy_dataframe.h"

namespace dataframelib {

class QueryOptimizer {
public:
    static std::shared_ptr<PlanNode> optimize(
        std::shared_ptr<PlanNode> root);

private:
    static std::shared_ptr<PlanNode> constant_folding(
        std::shared_ptr<PlanNode> node);

    static std::shared_ptr<PlanNode> expression_simplification(
        std::shared_ptr<PlanNode> node);

    static std::shared_ptr<PlanNode> predicate_pushdown(
        std::shared_ptr<PlanNode> node);

    static std::shared_ptr<PlanNode> projection_pushdown(
        std::shared_ptr<PlanNode> node,
        const PlanNode* plan_root = nullptr);

    static std::shared_ptr<PlanNode> limit_pushdown(
        std::shared_ptr<PlanNode> node);

    static Expr fold_expr(const Expr& expr);
    static Expr simplify_expr(const Expr& expr);

    static bool is_literal(const Expr& expr);
    static double eval_literal(const Expr& expr);
};

} // namespace dataframelib
