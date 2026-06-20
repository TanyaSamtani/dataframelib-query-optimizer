#pragma once

#include <arrow/api.h>
#include <optional>
#include <vector>
#include <stdexcept>

namespace dataframelib {

// ── extract_column ────────────────────────────────────────────────────────────
// flatten a ChunkedArray into vector<optional<T>>
// nulls become std::nullopt
template<typename T, typename ArrayT>
std::vector<std::optional<T>>
extract_column(const arrow::ChunkedArray& col) {
    std::vector<std::optional<T>> out;
    out.reserve(col.length());
    for (int c = 0; c < col.num_chunks(); c++) {
        auto arr = std::static_pointer_cast<ArrayT>(col.chunk(c));
        for (int64_t i = 0; i < arr->length(); i++) {
            if (arr->IsNull(i)) out.push_back(std::nullopt);
            else                out.push_back(arr->Value(i));
        }
    }
    return out;
}

// string specialization (uses GetString instead of Value)
inline std::vector<std::optional<std::string>>
extract_string_column(const arrow::ChunkedArray& col) {
    std::vector<std::optional<std::string>> out;
    out.reserve(col.length());
    for (int c = 0; c < col.num_chunks(); c++) {
        auto arr = std::static_pointer_cast<arrow::StringArray>(col.chunk(c));
        for (int64_t i = 0; i < arr->length(); i++) {
            if (arr->IsNull(i)) out.push_back(std::nullopt);
            else                out.push_back(arr->GetString(i));
        }
    }
    return out;
}

// ── make_chunked ──────────────────────────────────────────────────────────────
inline std::shared_ptr<arrow::ChunkedArray>
make_chunked(std::shared_ptr<arrow::Array> arr) {
    return std::make_shared<arrow::ChunkedArray>(
        arrow::ArrayVector{std::move(arr)});
}

// ── type helpers ──────────────────────────────────────────────────────────────
inline bool is_integer_type(const arrow::DataType& t) {
    return t.id() == arrow::Type::INT32 || t.id() == arrow::Type::INT64;
}
inline bool is_float_type(const arrow::DataType& t) {
    return t.id() == arrow::Type::FLOAT || t.id() == arrow::Type::DOUBLE;
}
inline bool is_numeric_type(const arrow::DataType& t) {
    return is_integer_type(t) || is_float_type(t);
}
inline bool is_string_type(const arrow::DataType& t) {
    return t.id() == arrow::Type::STRING || t.id() == arrow::Type::LARGE_STRING;
}
inline bool is_bool_type(const arrow::DataType& t) {
    return t.id() == arrow::Type::BOOL;
}

// ── lit_to_chunked ────────────────────────────────────────────────────────────
inline std::shared_ptr<arrow::ChunkedArray>
lit_to_chunked(const LitExpr& lit) {
    std::shared_ptr<arrow::Array> arr;
    std::visit([&](auto&& v) {
        using V = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<V, int64_t>) {
            arrow::Int64Builder b; b.Append(v); b.Finish(&arr);
        } else if constexpr (std::is_same_v<V, double>) {
            arrow::DoubleBuilder b; b.Append(v); b.Finish(&arr);
        } else if constexpr (std::is_same_v<V, bool>) {
            arrow::BooleanBuilder b; b.Append(v); b.Finish(&arr);
        } else if constexpr (std::is_same_v<V, std::string>) {
            arrow::StringBuilder b; b.Append(v); b.Finish(&arr);
        }
    }, lit.value);
    return make_chunked(arr);
}

// ── broadcast_scalar ──────────────────────────────────────────────────────────
inline std::shared_ptr<arrow::ChunkedArray>
broadcast_scalar(const arrow::ChunkedArray& scalar, int64_t len) {
    auto chunk = scalar.chunk(0);
    auto type  = scalar.type();
    std::shared_ptr<arrow::Array> out;

    if (is_string_type(*type)) {
        arrow::StringBuilder b;
        auto arr = std::static_pointer_cast<arrow::StringArray>(chunk);
        if (arr->IsNull(0))
            for (int64_t i = 0; i < len; i++) b.AppendNull();
        else {
            auto v = arr->GetString(0);
            for (int64_t i = 0; i < len; i++) b.Append(v);
        }
        b.Finish(&out);
    } else if (is_bool_type(*type)) {
        arrow::BooleanBuilder b;
        auto arr = std::static_pointer_cast<arrow::BooleanArray>(chunk);
        if (arr->IsNull(0))
            for (int64_t i = 0; i < len; i++) b.AppendNull();
        else {
            auto v = arr->Value(0);
            for (int64_t i = 0; i < len; i++) b.Append(v);
        }
        b.Finish(&out);
    } else if (type->id() == arrow::Type::INT32) {
        arrow::Int32Builder b;
        auto arr = std::static_pointer_cast<arrow::Int32Array>(chunk);
        if (arr->IsNull(0))
            for (int64_t i = 0; i < len; i++) b.AppendNull();
        else {
            auto v = arr->Value(0);
            for (int64_t i = 0; i < len; i++) b.Append(v);
        }
        b.Finish(&out);
    } else if (type->id() == arrow::Type::INT64) {
        arrow::Int64Builder b;
        auto arr = std::static_pointer_cast<arrow::Int64Array>(chunk);
        if (arr->IsNull(0))
            for (int64_t i = 0; i < len; i++) b.AppendNull();
        else {
            auto v = arr->Value(0);
            for (int64_t i = 0; i < len; i++) b.Append(v);
        }
        b.Finish(&out);
    } else if (type->id() == arrow::Type::FLOAT) {
        arrow::FloatBuilder b;
        auto arr = std::static_pointer_cast<arrow::FloatArray>(chunk);
        if (arr->IsNull(0))
            for (int64_t i = 0; i < len; i++) b.AppendNull();
        else {
            auto v = arr->Value(0);
            for (int64_t i = 0; i < len; i++) b.Append(v);
        }
        b.Finish(&out);
    } else if (type->id() == arrow::Type::DOUBLE) {
        arrow::DoubleBuilder b;
        auto arr = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        if (arr->IsNull(0))
            for (int64_t i = 0; i < len; i++) b.AppendNull();
        else {
            auto v = arr->Value(0);
            for (int64_t i = 0; i < len; i++) b.Append(v);
        }
        b.Finish(&out);
    } else {
        throw std::runtime_error("broadcast_scalar: unsupported type");
    }

    return make_chunked(out);
}

} // namespace dataframelib