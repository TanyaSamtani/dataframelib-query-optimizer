#include "lazy_dataframe.h"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "../optimizer/optimizer.h"

namespace dataframelib {

LazyDataFrame::LazyDataFrame(std::shared_ptr<PlanNode> node,
                             std::vector<std::string> pending_keys)
    : root_(std::move(node)), pending_keys_(std::move(pending_keys)) {}

LazyDataFrame LazyDataFrame::scan_csv(const std::string& path) {
    return LazyDataFrame(std::make_shared<ScanCsvNode>(path));
}

LazyDataFrame LazyDataFrame::scan_parquet(const std::string& path) {
    return LazyDataFrame(std::make_shared<ScanParquetNode>(path));
}

LazyDataFrame LazyDataFrame::filter(const Expr& pred) const {
    return LazyDataFrame(std::make_shared<FilterNode>(root_, pred), pending_keys_);
}

LazyDataFrame LazyDataFrame::select(const std::vector<std::string>& col_names) const {
    std::vector<Expr> exprs;
    exprs.reserve(col_names.size());
    for (const auto& c : col_names)
        exprs.push_back(col(c));
    return LazyDataFrame(std::make_shared<SelectNode>(root_, exprs), pending_keys_);
}

LazyDataFrame LazyDataFrame::select(const std::vector<Expr>& exprs) const {
    return LazyDataFrame(std::make_shared<SelectNode>(root_, exprs), pending_keys_);
}

LazyDataFrame LazyDataFrame::with_column(const std::string& name,
                                         const Expr& expr) const {
    return LazyDataFrame(
        std::make_shared<WithColumnNode>(root_, name, expr), pending_keys_);
}

LazyDataFrame LazyDataFrame::sort(const std::vector<std::string>& cols,
                                  bool asc) const {
    return LazyDataFrame(std::make_shared<SortNode>(root_, cols, asc), pending_keys_);
}

LazyDataFrame LazyDataFrame::head(int64_t n) const {
    return LazyDataFrame(std::make_shared<LimitNode>(root_, n), pending_keys_);
}

LazyDataFrame LazyDataFrame::group_by(const std::vector<std::string>& keys) const {
    return LazyDataFrame(root_, keys);
}

LazyDataFrame LazyDataFrame::aggregate(
    const std::vector<std::pair<std::string, std::string>>& agg_specs) const
{
    if (pending_keys_.empty())
        throw std::runtime_error("aggregate without group_by");

    return LazyDataFrame(
        std::make_shared<AggregateNode>(root_, pending_keys_, agg_specs),
        {});
}

LazyDataFrame LazyDataFrame::aggregate(
    const std::vector<std::pair<std::string, Expr>>& agg_specs) const
{
    if (pending_keys_.empty())
        throw std::runtime_error("aggregate without group_by");

    return LazyDataFrame(
        std::make_shared<AggregateExprNode>(root_, pending_keys_, agg_specs),
        {});
}

LazyDataFrame LazyDataFrame::join(const LazyDataFrame& other,
                                  const std::vector<std::string>& on,
                                  const std::string& how) const {
    return LazyDataFrame(
        std::make_shared<JoinNode>(root_, other.root_, on, how), {});
}

EagerDataFrame LazyDataFrame::collect() const {
    if (!root_)
        throw std::runtime_error("collect: empty plan");
    auto optimized = QueryOptimizer::optimize(root_);
    return optimized->execute();
}

void LazyDataFrame::sink_csv(const std::string& path) const {
    collect().write_csv(path);
}

void LazyDataFrame::sink_parquet(const std::string& path) const {
    collect().write_parquet(path);
}

static int emit_dot(std::ostream& out,
                    const PlanNode* node,
                    int& id)
{
    if (!node) return -1;

    int cur = id++;

    out << "  node" << cur
        << " [label=\"" << node->label() << "\"];\n";

    if (node->input) {
        int child = emit_dot(out, node->input.get(), id);
        out << "  node" << child << " -> node" << cur << ";\n";
    }

    if (auto* j = dynamic_cast<const JoinNode*>(node)) {
        if (j->right_input) {
            int r = emit_dot(out, j->right_input.get(), id);
            out << "  node" << r << " -> node" << cur
                << " [style=dashed];\n";
        }
    }

    return cur;
}

void LazyDataFrame::explain(const std::string& path) const {
    if (!root_)
        throw std::runtime_error("explain: empty plan");

    auto optimized = QueryOptimizer::optimize(root_);

    std::ostringstream body;
    body << "digraph plan {\n";
    body << "  rankdir=BT;\n";
    body << "  node [shape=box, style=filled, fillcolor=lightblue];\n";

    int id = 0;
    emit_dot(body, optimized.get(), id);
    body << "}\n";
    std::string dot = body.str();

    const bool want_png = path.size() >= 4 &&
        path.compare(path.size() - 4, 4, ".png") == 0;

    if (want_png) {
        std::string tmp = path + ".dot.tmp";
        {
            std::ofstream out(tmp);
            if (!out)
                throw std::runtime_error("explain: cannot write temp dot");
            out << dot;
        }
        std::string cmd = "dot -Tpng " + tmp + " -o " + path;
        if (std::system(cmd.c_str()) != 0) {
            std::remove(tmp.c_str());
            throw std::runtime_error("graphviz failed");
        }
        std::remove(tmp.c_str());
    }
    else {
        std::ofstream out(path);
        if (!out)
            throw std::runtime_error("explain: cannot write file");
        out << dot;
    }
}

} // namespace dataframelib
