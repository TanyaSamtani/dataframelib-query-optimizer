#pragma once

#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace dataframelib {

struct ExprStorage;

// -------------------- Basic expression types --------------------
struct LitExpr {
    std::variant<int64_t, double, bool, std::string> value;
};

struct ColExpr {
    std::string name;
};

struct AliasExpr {
    std::shared_ptr<ExprStorage> expr;
    std::string name;
};

enum class BinaryOp {
    Add, Sub, Mul, Div, Mod,
    Eq, Neq, Lt, Lte, Gt, Gte,
    And, Or
};

struct BinaryExpr {
    std::shared_ptr<ExprStorage> left;
    std::shared_ptr<ExprStorage> right;
    BinaryOp op;
};

enum class UnaryOp {
    Abs,
    IsNull, IsNotNull,
    Not,
    StrLength, ToLower, ToUpper
};

struct UnaryExpr {
    std::shared_ptr<ExprStorage> expr;
    UnaryOp op;
};

enum class StrMatchOp {
    Contains, StartsWith, EndsWith
};

struct StrMatchExpr {
    std::shared_ptr<ExprStorage> expr;
    StrMatchOp op;
    std::string pattern;
};

enum class AggOp {
    Sum, Mean, Count, Min, Max
};

struct AggExpr {
    std::shared_ptr<ExprStorage> expr;
    AggOp op;
};

struct ExprStorage {
    std::variant<
        LitExpr,
        ColExpr,
        AliasExpr,
        BinaryExpr,
        UnaryExpr,
        StrMatchExpr,
        AggExpr
    > inner;
};

// -------------------- Expr handle (by value) --------------------
class Expr {
public:
    Expr() = default;

    /// Wraps an existing expression tree node (used internally).
    explicit Expr(std::shared_ptr<ExprStorage> impl) : p_(std::move(impl)) {}

    const std::variant<
        LitExpr,
        ColExpr,
        AliasExpr,
        BinaryExpr,
        UnaryExpr,
        StrMatchExpr,
        AggExpr
    >& inner() const { return p_->inner; }

    bool empty() const { return !p_; }

    Expr alias(const std::string& name) const;

    Expr operator+(const Expr& other) const;
    Expr operator-(const Expr& other) const;
    Expr operator*(const Expr& other) const;
    Expr operator/(const Expr& other) const;
    Expr operator%(const Expr& other) const;
    Expr abs() const;

    Expr operator==(const Expr& other) const;
    Expr operator!=(const Expr& other) const;
    Expr operator<(const Expr& other) const;
    Expr operator<=(const Expr& other) const;
    Expr operator>(const Expr& other) const;
    Expr operator>=(const Expr& other) const;

    Expr operator+(int64_t v) const;
    Expr operator+(double v) const;
    Expr operator-(int64_t v) const;
    Expr operator-(double v) const;
    Expr operator*(int64_t v) const;
    Expr operator*(double v) const;
    Expr operator/(int64_t v) const;
    Expr operator/(double v) const;
    Expr operator%(int64_t v) const;

    Expr operator==(int64_t v) const;
    Expr operator==(double v) const;
    Expr operator==(const std::string& v) const;
    Expr operator==(const char* v) const;
    Expr operator!=(int64_t v) const;
    Expr operator!=(double v) const;
    Expr operator!=(const std::string& v) const;
    Expr operator!=(const char* v) const;
    Expr operator<(int64_t v) const;
    Expr operator<(double v) const;
    Expr operator<=(int64_t v) const;
    Expr operator<=(double v) const;
    Expr operator>(int64_t v) const;
    Expr operator>(double v) const;
    Expr operator>=(int64_t v) const;
    Expr operator>=(double v) const;

    Expr operator+(int32_t v) const { return *this + int64_t(v); }
    Expr operator-(int32_t v) const { return *this - int64_t(v); }
    Expr operator*(int32_t v) const { return *this * int64_t(v); }
    Expr operator/(int32_t v) const { return *this / int64_t(v); }
    Expr operator%(int32_t v) const { return *this % int64_t(v); }
    Expr operator==(int32_t v) const { return *this == int64_t(v); }
    Expr operator!=(int32_t v) const { return *this != int64_t(v); }
    Expr operator<(int32_t v) const { return *this < int64_t(v); }
    Expr operator<=(int32_t v) const { return *this <= int64_t(v); }
    Expr operator>(int32_t v) const { return *this > int64_t(v); }
    Expr operator>=(int32_t v) const { return *this >= int64_t(v); }

    Expr operator&(const Expr& other) const;
    Expr operator|(const Expr& other) const;
    Expr operator~() const;

    Expr is_null() const;
    Expr is_not_null() const;

    Expr length() const;
    Expr contains(const std::string& pattern) const;
    Expr starts_with(const std::string& pattern) const;
    Expr ends_with(const std::string& pattern) const;
    Expr to_lower() const;
    Expr to_upper() const;

    Expr sum() const;
    Expr mean() const;
    Expr count() const;
    Expr min() const;
    Expr max() const;

    std::shared_ptr<ExprStorage> storage_ptr() const { return p_; }

private:
    std::shared_ptr<ExprStorage> p_;
};

Expr col(const std::string& name);
Expr lit(int64_t value);
Expr lit(double value);
Expr lit(bool value);
Expr lit(const std::string& value);

} // namespace dataframelib
