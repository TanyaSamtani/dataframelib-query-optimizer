#include "expression.h"

namespace dataframelib {

static Expr make_expr(std::shared_ptr<ExprStorage> e) {
    return Expr(std::move(e));
}

static Expr make_binary(const Expr& l, BinaryOp op, const Expr& r) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = BinaryExpr{l.storage_ptr(), r.storage_ptr(), op};
    return Expr(std::move(p));
}

static Expr make_unary(const Expr& e, UnaryOp op) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = UnaryExpr{e.storage_ptr(), op};
    return Expr(std::move(p));
}

Expr col(const std::string& name) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = ColExpr{name};
    return Expr(std::move(p));
}

Expr lit(int64_t v) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = LitExpr{v};
    return Expr(std::move(p));
}

Expr lit(double v) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = LitExpr{v};
    return Expr(std::move(p));
}

Expr lit(bool v) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = LitExpr{v};
    return Expr(std::move(p));
}

Expr lit(const std::string& v) {
    auto p = std::make_shared<ExprStorage>();
    p->inner = LitExpr{v};
    return Expr(std::move(p));
}

Expr Expr::alias(const std::string& name) const {
    auto p = std::make_shared<ExprStorage>();
    p->inner = AliasExpr{storage_ptr(), name};
    return Expr(std::move(p));
}

Expr Expr::operator+(const Expr& o) const { return make_binary(*this, BinaryOp::Add, o); }
Expr Expr::operator-(const Expr& o) const { return make_binary(*this, BinaryOp::Sub, o); }
Expr Expr::operator*(const Expr& o) const { return make_binary(*this, BinaryOp::Mul, o); }
Expr Expr::operator/(const Expr& o) const { return make_binary(*this, BinaryOp::Div, o); }
Expr Expr::operator%(const Expr& o) const { return make_binary(*this, BinaryOp::Mod, o); }

Expr Expr::abs() const {
    return make_unary(*this, UnaryOp::Abs);
}

Expr Expr::operator==(const Expr& o) const { return make_binary(*this, BinaryOp::Eq, o); }
Expr Expr::operator!=(const Expr& o) const { return make_binary(*this, BinaryOp::Neq, o); }
Expr Expr::operator<(const Expr& o) const { return make_binary(*this, BinaryOp::Lt, o); }
Expr Expr::operator<=(const Expr& o) const { return make_binary(*this, BinaryOp::Lte, o); }
Expr Expr::operator>(const Expr& o) const { return make_binary(*this, BinaryOp::Gt, o); }
Expr Expr::operator>=(const Expr& o) const { return make_binary(*this, BinaryOp::Gte, o); }

Expr Expr::operator+(int64_t v) const { return *this + lit(v); }
Expr Expr::operator+(double v) const { return *this + lit(v); }
Expr Expr::operator-(int64_t v) const { return *this - lit(v); }
Expr Expr::operator-(double v) const { return *this - lit(v); }
Expr Expr::operator*(int64_t v) const { return *this * lit(v); }
Expr Expr::operator*(double v) const { return *this * lit(v); }
Expr Expr::operator/(int64_t v) const { return *this / lit(v); }
Expr Expr::operator/(double v) const { return *this / lit(v); }
Expr Expr::operator%(int64_t v) const { return *this % lit(v); }

Expr Expr::operator==(int64_t v) const { return *this == lit(v); }
Expr Expr::operator==(double v) const { return *this == lit(v); }
Expr Expr::operator==(const std::string& v) const { return *this == lit(v); }
Expr Expr::operator==(const char* v) const { return *this == lit(std::string(v)); }
Expr Expr::operator!=(const std::string& v) const { return *this != lit(v); }
Expr Expr::operator!=(const char* v) const { return *this != lit(std::string(v)); }
Expr Expr::operator!=(int64_t v) const { return *this != lit(v); }
Expr Expr::operator!=(double v) const { return *this != lit(v); }
Expr Expr::operator<(int64_t v) const { return *this < lit(v); }
Expr Expr::operator<(double v) const { return *this < lit(v); }
Expr Expr::operator<=(int64_t v) const { return *this <= lit(v); }
Expr Expr::operator<=(double v) const { return *this <= lit(v); }
Expr Expr::operator>(int64_t v) const { return *this > lit(v); }
Expr Expr::operator>(double v) const { return *this > lit(v); }
Expr Expr::operator>=(int64_t v) const { return *this >= lit(v); }
Expr Expr::operator>=(double v) const { return *this >= lit(v); }

Expr Expr::operator&(const Expr& o) const {
    return make_binary(*this, BinaryOp::And, o);
}

Expr Expr::operator|(const Expr& o) const {
    return make_binary(*this, BinaryOp::Or, o);
}

Expr Expr::operator~() const {
    return make_unary(*this, UnaryOp::Not);
}

Expr Expr::is_null() const {
    return make_unary(*this, UnaryOp::IsNull);
}

Expr Expr::is_not_null() const {
    return make_unary(*this, UnaryOp::IsNotNull);
}

Expr Expr::length() const {
    return make_unary(*this, UnaryOp::StrLength);
}

Expr Expr::to_lower() const {
    return make_unary(*this, UnaryOp::ToLower);
}

Expr Expr::to_upper() const {
    return make_unary(*this, UnaryOp::ToUpper);
}

Expr Expr::contains(const std::string& p) const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = StrMatchExpr{storage_ptr(), StrMatchOp::Contains, p};
    return Expr(std::move(s));
}

Expr Expr::starts_with(const std::string& p) const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = StrMatchExpr{storage_ptr(), StrMatchOp::StartsWith, p};
    return Expr(std::move(s));
}

Expr Expr::ends_with(const std::string& p) const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = StrMatchExpr{storage_ptr(), StrMatchOp::EndsWith, p};
    return Expr(std::move(s));
}

Expr Expr::sum() const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = AggExpr{storage_ptr(), AggOp::Sum};
    return Expr(std::move(s));
}

Expr Expr::mean() const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = AggExpr{storage_ptr(), AggOp::Mean};
    return Expr(std::move(s));
}

Expr Expr::count() const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = AggExpr{storage_ptr(), AggOp::Count};
    return Expr(std::move(s));
}

Expr Expr::min() const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = AggExpr{storage_ptr(), AggOp::Min};
    return Expr(std::move(s));
}

Expr Expr::max() const {
    auto s = std::make_shared<ExprStorage>();
    s->inner = AggExpr{storage_ptr(), AggOp::Max};
    return Expr(std::move(s));
}

} // namespace dataframelib
