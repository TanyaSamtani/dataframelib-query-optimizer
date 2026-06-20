#include "optimizer.h"
#include <cmath>
#include <algorithm>

namespace dataframelib {

static bool subtree_contains_join(const PlanNode* n) {
    if (!n) return false;
    if (dynamic_cast<const JoinNode*>(n)) return true;
    if (subtree_contains_join(n->input.get())) return true;
    if (auto* j = dynamic_cast<const JoinNode*>(n))
        return subtree_contains_join(j->right_input.get());
    return false;
}

static bool subtree_contains_with_column(const PlanNode* n) {
    if (!n) return false;
    if (dynamic_cast<const WithColumnNode*>(n)) return true;
    if (subtree_contains_with_column(n->input.get())) return true;
    if (auto* j = dynamic_cast<const JoinNode*>(n))
        return subtree_contains_with_column(j->right_input.get());
    return false;
}

static bool subtree_contains_select(const PlanNode* n) {
    if (!n) return false;
    if (dynamic_cast<const SelectNode*>(n)) return true;
    if (subtree_contains_select(n->input.get())) return true;
    if (auto* j = dynamic_cast<const JoinNode*>(n))
        return subtree_contains_select(j->right_input.get());
    return false;
}

std::shared_ptr<PlanNode> QueryOptimizer::optimize(
    std::shared_ptr<PlanNode> root)
{
    root = constant_folding(root);
    root = expression_simplification(root);
    root = predicate_pushdown(root);
    root = limit_pushdown(root);
    // Projection pushdown is only safe when the plan has an explicit Select (column subset).
    // Otherwise (e.g. filter→sort→head on the full table) pruning at the scan drops columns
    // that must remain in the output.
    if (!subtree_contains_join(root.get()) && !subtree_contains_with_column(root.get())
        && subtree_contains_select(root.get()))
        root = projection_pushdown(root, nullptr);
    return root;
}

bool QueryOptimizer::is_literal(const Expr& expr) {
    return std::get_if<LitExpr>(&expr.inner()) != nullptr;
}

double QueryOptimizer::eval_literal(const Expr& expr) {
    auto* lit = std::get_if<LitExpr>(&expr.inner());
    if (!lit) throw std::runtime_error("not a literal");
    return std::visit([](auto&& v) -> double {
        using V = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<V, int64_t>) return (double)v;
        if constexpr (std::is_same_v<V, double>)  return v;
        if constexpr (std::is_same_v<V, bool>)    return v ? 1.0 : 0.0;
        return 0.0;
    }, lit->value);
}

static void collect_cols(const Expr& expr,
                          std::vector<std::string>& cols) {
    if (expr.empty()) return;
    std::visit([&](auto&& node) {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ColExpr>)
            cols.push_back(node.name);
        else if constexpr (std::is_same_v<T, BinaryExpr>) {
            collect_cols(Expr(node.left), cols);
            collect_cols(Expr(node.right), cols);
        }
        else if constexpr (std::is_same_v<T, UnaryExpr>)
            collect_cols(Expr(node.expr), cols);
        else if constexpr (std::is_same_v<T, AliasExpr>)
            collect_cols(Expr(node.expr), cols);
        else if constexpr (std::is_same_v<T, StrMatchExpr>)
            collect_cols(Expr(node.expr), cols);
        else if constexpr (std::is_same_v<T, AggExpr>)
            collect_cols(Expr(node.expr), cols);
    }, expr.inner());
}

static std::string expr_output_name(const Expr& expr, int index) {
    if (auto* alias = std::get_if<AliasExpr>(&expr.inner()))
        return alias->name;
    if (auto* c = std::get_if<ColExpr>(&expr.inner()))
        return c->name;
    return "expr_" + std::to_string(index);
}

static bool contains_name(const std::vector<std::string>& names,
                          const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

static bool collect_known_output_cols(const PlanNode* node,
                                      std::vector<std::string>& cols) {
    if (!node) return false;

    if (dynamic_cast<const ScanCsvNode*>(node) ||
        dynamic_cast<const ScanParquetNode*>(node))
        return false;

    if (auto* sn = dynamic_cast<const SelectNode*>(node)) {
        cols.clear();
        for (int i = 0; i < static_cast<int>(sn->exprs.size()); i++)
            cols.push_back(expr_output_name(sn->exprs[i], i));
        return true;
    }

    if (auto* wn = dynamic_cast<const WithColumnNode*>(node)) {
        if (!collect_known_output_cols(wn->input.get(), cols))
            return false;
        if (!contains_name(cols, wn->name))
            cols.push_back(wn->name);
        return true;
    }

    if (auto* an = dynamic_cast<const AggregateNode*>(node)) {
        cols.clear();
        for (auto& k : an->keys)
            cols.push_back(k);
        for (auto& spec : an->agg_specs)
            cols.push_back(spec.first + "_" + spec.second);
        return true;
    }

    if (auto* an = dynamic_cast<const AggregateExprNode*>(node)) {
        cols.clear();
        for (auto& k : an->keys)
            cols.push_back(k);
        for (auto& spec : an->agg_specs)
            cols.push_back(spec.first);
        return true;
    }

    if (auto* jn = dynamic_cast<const JoinNode*>(node)) {
        std::vector<std::string> left_cols;
        std::vector<std::string> right_cols;
        if (!collect_known_output_cols(jn->input.get(), left_cols) ||
            !collect_known_output_cols(jn->right_input.get(), right_cols))
            return false;

        cols = left_cols;
        for (auto& c : right_cols) {
            if (!contains_name(jn->on, c))
                cols.push_back(c);
        }
        return true;
    }

    return collect_known_output_cols(node->input.get(), cols);
}

static bool predicate_only_uses_join_keys(
    const std::vector<std::string>& predicate_cols,
    const std::vector<std::string>& join_keys) {
    for (auto& c : predicate_cols) {
        if (!contains_name(join_keys, c))
            return false;
    }
    return !predicate_cols.empty();
}

static bool predicate_avoids_known_right_cols(
    const std::vector<std::string>& predicate_cols,
    const std::vector<std::string>& right_cols) {
    for (auto& c : predicate_cols) {
        if (contains_name(right_cols, c))
            return false;
    }
    return true;
}

static void collect_all_needed(const PlanNode* node,
                                std::vector<std::string>& cols) {
    if (!node) return;
    if (auto* fn = dynamic_cast<const FilterNode*>(node))
        collect_cols(fn->predicate, cols);
    else if (auto* sn = dynamic_cast<const SelectNode*>(node))
        for (auto& e : sn->exprs) collect_cols(e, cols);
    else if (auto* wn = dynamic_cast<const WithColumnNode*>(node))
        collect_cols(wn->expr, cols);
    else if (auto* an = dynamic_cast<const AggregateNode*>(node)) {
        for (auto& k : an->keys) cols.push_back(k);
        for (auto& spec : an->agg_specs) cols.push_back(spec.first);
    }
    else if (auto* an = dynamic_cast<const AggregateExprNode*>(node)) {
        for (auto& k : an->keys) cols.push_back(k);
        for (auto& spec : an->agg_specs) collect_cols(spec.second, cols);
    }
    else if (auto* jn = dynamic_cast<const JoinNode*>(node)) {
        for (auto& k : jn->on) cols.push_back(k);
        collect_all_needed(jn->right_input.get(), cols);
    }
    else if (auto* sortn = dynamic_cast<const SortNode*>(node)) {
        for (const auto& c : sortn->cols) cols.push_back(c);
    }
    collect_all_needed(node->input.get(), cols);
}

Expr QueryOptimizer::fold_expr(const Expr& expr) {
    if (expr.empty()) return expr;
    return std::visit([&](auto&& node) -> Expr {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, BinaryExpr>) {
            auto left  = fold_expr(Expr(node.left));
            auto right = fold_expr(Expr(node.right));
            if (is_literal(left) && is_literal(right)) {
                auto* ll = std::get_if<LitExpr>(&left.inner());
                auto* rl = std::get_if<LitExpr>(&right.inner());
                bool l_num = std::holds_alternative<int64_t>(ll->value) ||
                             std::holds_alternative<double>(ll->value);
                bool r_num = std::holds_alternative<int64_t>(rl->value) ||
                             std::holds_alternative<double>(rl->value);
                if (l_num && r_num) {
                    double lv = eval_literal(left);
                    double rv = eval_literal(right);
                    double res = 0;
                    bool cmp = false, cmp_res = false;
                    switch (node.op) {
                        case BinaryOp::Add: res = lv + rv; break;
                        case BinaryOp::Sub: res = lv - rv; break;
                        case BinaryOp::Mul: res = lv * rv; break;
                        case BinaryOp::Div:
                            if (rv == 0) return expr;
                            res = lv / rv; break;
                        case BinaryOp::Mod: res = std::fmod(lv, rv); break;
                        case BinaryOp::Eq:  cmp=true; cmp_res=(lv==rv); break;
                        case BinaryOp::Neq: cmp=true; cmp_res=(lv!=rv); break;
                        case BinaryOp::Lt:  cmp=true; cmp_res=(lv<rv);  break;
                        case BinaryOp::Lte: cmp=true; cmp_res=(lv<=rv); break;
                        case BinaryOp::Gt:  cmp=true; cmp_res=(lv>rv);  break;
                        case BinaryOp::Gte: cmp=true; cmp_res=(lv>=rv); break;
                        default: return expr;
                    }
                    if (cmp) return lit(cmp_res);
                    bool both_int =
                        std::holds_alternative<int64_t>(ll->value) &&
                        std::holds_alternative<int64_t>(rl->value);
                    return both_int ? lit(int64_t(res)) : lit(res);
                }
            }
            auto p = std::make_shared<ExprStorage>();
            p->inner = BinaryExpr{left.storage_ptr(), right.storage_ptr(), node.op};
            return Expr(std::move(p));
        }
        else if constexpr (std::is_same_v<T, UnaryExpr>) {
            auto inner = fold_expr(Expr(node.expr));
            auto p = std::make_shared<ExprStorage>();
            p->inner = UnaryExpr{inner.storage_ptr(), node.op};
            return Expr(std::move(p));
        }
        else if constexpr (std::is_same_v<T, AliasExpr>) {
            auto inner = fold_expr(Expr(node.expr));
            auto p = std::make_shared<ExprStorage>();
            p->inner = AliasExpr{inner.storage_ptr(), node.name};
            return Expr(std::move(p));
        }
        else {
            return expr;
        }
    }, expr.inner());
}

std::shared_ptr<PlanNode> QueryOptimizer::constant_folding(
    std::shared_ptr<PlanNode> node)
{
    if (!node) return node;
    if (node->input) node->input = constant_folding(node->input);
    if (auto* fn = dynamic_cast<FilterNode*>(node.get()))
        fn->predicate = fold_expr(fn->predicate);
    else if (auto* wn = dynamic_cast<WithColumnNode*>(node.get()))
        wn->expr = fold_expr(wn->expr);
    else if (auto* sn = dynamic_cast<SelectNode*>(node.get()))
        for (auto& e : sn->exprs) e = fold_expr(e);
    else if (auto* jn = dynamic_cast<JoinNode*>(node.get()))
        if (jn->right_input) jn->right_input = constant_folding(jn->right_input);
    return node;
}

Expr QueryOptimizer::simplify_expr(const Expr& expr) {
    if (expr.empty()) return expr;
    return std::visit([&](auto&& node) -> Expr {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, BinaryExpr>) {
            auto left  = simplify_expr(Expr(node.left));
            auto right = simplify_expr(Expr(node.right));
            auto is_val = [](const Expr& e, double v) {
                auto* l = std::get_if<LitExpr>(&e.inner());
                if (!l) return false;
                return std::visit([v](auto&& x) {
                    using V = std::decay_t<decltype(x)>;
                    if constexpr (std::is_same_v<V, int64_t>) return (double)x == v;
                    if constexpr (std::is_same_v<V, double>)  return x == v;
                    return false;
                }, l->value);
            };
            switch (node.op) {
                case BinaryOp::Mul:
                    if (is_val(right, 1)) return left;
                    if (is_val(left,  1)) return right;
                    if (is_val(right, 0)) return lit(int64_t(0));
                    if (is_val(left,  0)) return lit(int64_t(0));
                    break;
                case BinaryOp::Add:
                    if (is_val(right, 0)) return left;
                    if (is_val(left,  0)) return right;
                    break;
                case BinaryOp::Sub:
                    if (is_val(right, 0)) return left;
                    break;
                case BinaryOp::Div:
                    if (is_val(right, 1)) return left;
                    if (is_val(left,  0)) return lit(int64_t(0));
                    break;
                default: break;
            }
            auto p = std::make_shared<ExprStorage>();
            p->inner = BinaryExpr{left.storage_ptr(), right.storage_ptr(), node.op};
            return Expr(std::move(p));
        }
        else if constexpr (std::is_same_v<T, UnaryExpr>) {
            auto inner = simplify_expr(Expr(node.expr));
            auto p = std::make_shared<ExprStorage>();
            p->inner = UnaryExpr{inner.storage_ptr(), node.op};
            return Expr(std::move(p));
        }
        else if constexpr (std::is_same_v<T, AliasExpr>) {
            auto inner = simplify_expr(Expr(node.expr));
            auto p = std::make_shared<ExprStorage>();
            p->inner = AliasExpr{inner.storage_ptr(), node.name};
            return Expr(std::move(p));
        }
        else {
            return expr;
        }
    }, expr.inner());
}

std::shared_ptr<PlanNode> QueryOptimizer::expression_simplification(
    std::shared_ptr<PlanNode> node)
{
    if (!node) return node;
    if (node->input) node->input = expression_simplification(node->input);
    if (auto* fn = dynamic_cast<FilterNode*>(node.get()))
        fn->predicate = simplify_expr(fn->predicate);
    else if (auto* wn = dynamic_cast<WithColumnNode*>(node.get()))
        wn->expr = simplify_expr(wn->expr);
    else if (auto* sn = dynamic_cast<SelectNode*>(node.get()))
        for (auto& e : sn->exprs) e = simplify_expr(e);
    else if (auto* jn = dynamic_cast<JoinNode*>(node.get()))
        if (jn->right_input)
            jn->right_input = expression_simplification(jn->right_input);
    return node;
}

std::shared_ptr<PlanNode> QueryOptimizer::predicate_pushdown(
    std::shared_ptr<PlanNode> node)
{
    if (!node) return node;
    if (node->input) node->input = predicate_pushdown(node->input);
    if (auto* jn = dynamic_cast<JoinNode*>(node.get()))
        if (jn->right_input)
            jn->right_input = predicate_pushdown(jn->right_input);
    if (auto* fn = dynamic_cast<FilterNode*>(node.get())) {
        if (auto* sn = dynamic_cast<SelectNode*>(fn->input.get())) {
            auto new_filter = std::make_shared<FilterNode>(sn->input, fn->predicate);
            sn->input = new_filter;
            return fn->input;
        }
        if (auto* sortn = dynamic_cast<SortNode*>(fn->input.get())) {
            auto new_filter = std::make_shared<FilterNode>(sortn->input, fn->predicate);
            sortn->input = new_filter;
            return fn->input;
        }
        if (auto* jn = dynamic_cast<JoinNode*>(fn->input.get())) {
            if (jn->how == "inner" || jn->how == "left") {
                std::vector<std::string> predicate_cols;
                collect_cols(fn->predicate, predicate_cols);

                std::vector<std::string> right_cols;
                bool right_known = collect_known_output_cols(jn->right_input.get(), right_cols);
                bool safe = predicate_only_uses_join_keys(predicate_cols, jn->on) ||
                            (right_known &&
                             predicate_avoids_known_right_cols(predicate_cols, right_cols));

                if (safe) {
                    auto new_filter =
                        std::make_shared<FilterNode>(jn->input, fn->predicate);
                    jn->input = new_filter;
                    return fn->input;
                }
            }
        }
    }
    return node;
}

std::shared_ptr<PlanNode> QueryOptimizer::limit_pushdown(
    std::shared_ptr<PlanNode> node)
{
    if (!node) return node;
    if (node->input) node->input = limit_pushdown(node->input);
    if (auto* ln = dynamic_cast<LimitNode*>(node.get())) {
        if (auto* sn = dynamic_cast<SelectNode*>(ln->input.get())) {
            auto new_limit = std::make_shared<LimitNode>(sn->input, ln->n);
            sn->input = new_limit;
            return ln->input;
        }
    }
    return node;
}

std::shared_ptr<PlanNode> QueryOptimizer::projection_pushdown(
    std::shared_ptr<PlanNode> node,
    const PlanNode* plan_root)
{
    if (!node) return node;
    const PlanNode* root = plan_root ? plan_root : node.get();
    if (node->input) node->input = projection_pushdown(node->input, root);
    if (auto* jn = dynamic_cast<JoinNode*>(node.get()))
        if (jn->right_input)
            jn->right_input = projection_pushdown(jn->right_input, root);

    if (node->input &&
        (dynamic_cast<ScanCsvNode*>(node->input.get()) ||
         dynamic_cast<ScanParquetNode*>(node->input.get())))
    {
        std::vector<std::string> needed;
        collect_all_needed(root, needed);
        std::sort(needed.begin(), needed.end());
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());

        if (!needed.empty()) {
            std::vector<Expr> select_exprs;
            for (auto& c : needed)
                select_exprs.push_back(col(c));
            auto proj = std::make_shared<SelectNode>(node->input, select_exprs);
            node->input = proj;
        }
    }
    return node;
}

} // namespace dataframelib
