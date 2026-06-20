#include "eager_dataframe.h"
#include "eval_helpers.h"

#include <arrow/api.h>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>

namespace dataframelib {

// element-wise binary ops
std::shared_ptr<arrow::ChunkedArray> apply_binary(
    const arrow::ChunkedArray& left,
    const arrow::ChunkedArray& right,
    BinaryOp op)
{
    auto lt = left.type();
    auto rt = right.type();

    // boolean ops
    if (op == BinaryOp::And || op == BinaryOp::Or) {
        if (!is_bool_type(*lt) || !is_bool_type(*rt))
            throw std::runtime_error("AND/OR need boolean inputs");

        auto lv = extract_column<bool, arrow::BooleanArray>(left);
        auto rv = extract_column<bool, arrow::BooleanArray>(right);

        arrow::BooleanBuilder b;
        for (size_t i = 0; i < lv.size(); i++) {
            if (!lv[i] || !rv[i]) b.AppendNull();
            else b.Append(op == BinaryOp::And
                ? (*lv[i] && *rv[i])
                : (*lv[i] || *rv[i]));
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    // string == / !=
    if (is_string_type(*lt)) {
        if (op != BinaryOp::Eq && op != BinaryOp::Neq)
            throw std::runtime_error("string only supports ==, !=");

        auto lv = extract_string_column(left);
        auto rv = extract_string_column(right);

        arrow::BooleanBuilder b;
        for (size_t i = 0; i < lv.size(); i++) {
            if (!lv[i] || !rv[i]) b.AppendNull();
            else {
                bool eq = (*lv[i] == *rv[i]);
                b.Append(op == BinaryOp::Eq ? eq : !eq);
            }
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    // numeric ops
    if (!is_numeric_type(*lt) || !is_numeric_type(*rt))
        throw std::runtime_error("bad types for binary op");

    bool use_float = is_float_type(*lt) || is_float_type(*rt);
    bool use_double = lt->id() == arrow::Type::DOUBLE || rt->id() == arrow::Type::DOUBLE;
    bool is_cmp = (op == BinaryOp::Eq || op == BinaryOp::Neq ||
                   op == BinaryOp::Lt || op == BinaryOp::Lte ||
                   op == BinaryOp::Gt || op == BinaryOp::Gte);

    // flatten to double
    auto to_double = [](const arrow::ChunkedArray& col) {
        std::vector<std::optional<double>> out;
        out.reserve(col.length());

        for (int c = 0; c < col.num_chunks(); c++) {
            auto chunk = col.chunk(c);
            for (int64_t i = 0; i < chunk->length(); i++) {
                if (chunk->IsNull(i)) {
                    out.push_back(std::nullopt);
                    continue;
                }

                switch (chunk->type()->id()) {
                    case arrow::Type::INT32:
                        out.push_back(std::static_pointer_cast<arrow::Int32Array>(chunk)->Value(i));
                        break;
                    case arrow::Type::INT64:
                        out.push_back(std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(i));
                        break;
                    case arrow::Type::FLOAT:
                        out.push_back(std::static_pointer_cast<arrow::FloatArray>(chunk)->Value(i));
                        break;
                    case arrow::Type::DOUBLE:
                        out.push_back(std::static_pointer_cast<arrow::DoubleArray>(chunk)->Value(i));
                        break;
                    default:
                        throw std::runtime_error("unsupported numeric type");
                }
            }
        }
        return out;
    };

    auto lv = to_double(left);
    auto rv = to_double(right);

    // comparisons → bool
    if (is_cmp) {
        arrow::BooleanBuilder b;

        for (size_t i = 0; i < lv.size(); i++) {
            if (!lv[i] || !rv[i]) {
                b.AppendNull();
                continue;
            }

            double l = *lv[i], r = *rv[i];
            bool res = false;

            switch (op) {
                case BinaryOp::Eq:  res = (l == r); break;
                case BinaryOp::Neq: res = (l != r); break;
                case BinaryOp::Lt:  res = (l <  r); break;
                case BinaryOp::Lte: res = (l <= r); break;
                case BinaryOp::Gt:  res = (l >  r); break;
                case BinaryOp::Gte: res = (l >= r); break;
                default: break;
            }

            b.Append(res);
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    // arithmetic
    if (use_float && !use_double) {
        arrow::FloatBuilder b;

        for (size_t i = 0; i < lv.size(); i++) {
            if (!lv[i] || !rv[i]) {
                b.AppendNull();
                continue;
            }

            double l = *lv[i], r = *rv[i];
            double res = 0;

            switch (op) {
                case BinaryOp::Add: res = l + r; break;
                case BinaryOp::Sub: res = l - r; break;
                case BinaryOp::Mul: res = l * r; break;
                case BinaryOp::Div:
                    if (r == 0.0) { b.AppendNull(); continue; }
                    res = l / r; break;
                case BinaryOp::Mod:
                    if (r == 0.0) { b.AppendNull(); continue; }
                    res = std::fmod(l, r); break;
                default: break;
            }

            b.Append(static_cast<float>(res));
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    if (use_float) {
        arrow::DoubleBuilder b;

        for (size_t i = 0; i < lv.size(); i++) {
            if (!lv[i] || !rv[i]) {
                b.AppendNull();
                continue;
            }

            double l = *lv[i], r = *rv[i];
            double res = 0;

            switch (op) {
                case BinaryOp::Add: res = l + r; break;
                case BinaryOp::Sub: res = l - r; break;
                case BinaryOp::Mul: res = l * r; break;
                case BinaryOp::Div:
                    if (r == 0.0) { b.AppendNull(); continue; }
                    res = l / r; break;
                case BinaryOp::Mod:
                    if (r == 0.0) { b.AppendNull(); continue; }
                    res = std::fmod(l, r); break;
                default: break;
            }

            b.Append(res);
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    // integer arithmetic
    auto to_int = [](const arrow::ChunkedArray& col) {
        std::vector<std::optional<int64_t>> out;
        out.reserve(col.length());

        for (int c = 0; c < col.num_chunks(); c++) {
            auto chunk = col.chunk(c);

            for (int64_t i = 0; i < chunk->length(); i++) {
                if (chunk->IsNull(i)) {
                    out.push_back(std::nullopt);
                    continue;
                }

                if (chunk->type()->id() == arrow::Type::INT32)
                    out.push_back(std::static_pointer_cast<arrow::Int32Array>(chunk)->Value(i));
                else
                    out.push_back(std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(i));
            }
        }

        return out;
    };

    auto li = to_int(left);
    auto ri = to_int(right);

    arrow::Int64Builder b;

    for (size_t i = 0; i < li.size(); i++) {
        if (!li[i] || !ri[i]) {
            b.AppendNull();
            continue;
        }

        int64_t l = *li[i], r = *ri[i];
        int64_t res = 0;

        switch (op) {
            case BinaryOp::Add: res = l + r; break;
            case BinaryOp::Sub: res = l - r; break;
            case BinaryOp::Mul: res = l * r; break;
            case BinaryOp::Div:
                if (r == 0) { b.AppendNull(); continue; }
                res = l / r; break;
            case BinaryOp::Mod:
                if (r == 0) { b.AppendNull(); continue; }
                res = l % r; break;
            default: break;
        }

        b.Append(res);
    }

    std::shared_ptr<arrow::Array> arr;
    b.Finish(&arr);
    return make_chunked(arr);
}


// unary ops
std::shared_ptr<arrow::ChunkedArray> apply_unary(
    const arrow::ChunkedArray& col, UnaryOp op)
{
    if (op == UnaryOp::Not) {
        auto vals = extract_column<bool, arrow::BooleanArray>(col);
        arrow::BooleanBuilder b;

        for (auto& v : vals) {
            if (!v) b.AppendNull();
            else    b.Append(!*v);
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    if (op == UnaryOp::IsNull || op == UnaryOp::IsNotNull) {
        arrow::BooleanBuilder b;

        for (int c = 0; c < col.num_chunks(); c++) {
            auto chunk = col.chunk(c);
            for (int64_t i = 0; i < chunk->length(); i++) {
                bool is_null = chunk->IsNull(i);
                b.Append(op == UnaryOp::IsNull ? is_null : !is_null);
            }
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    if (op == UnaryOp::StrLength) {
        auto vals = extract_string_column(col);
        arrow::Int32Builder b;

        for (auto& v : vals) {
            if (!v) b.AppendNull();
            else    b.Append(static_cast<int32_t>(v->size()));
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    if (op == UnaryOp::ToLower || op == UnaryOp::ToUpper) {
        auto vals = extract_string_column(col);
        arrow::StringBuilder b;

        for (auto& v : vals) {
            if (!v) { b.AppendNull(); continue; }

            std::string s = *v;
            std::transform(s.begin(), s.end(), s.begin(),
                           op == UnaryOp::ToLower ? ::tolower : ::toupper);
            b.Append(s);
        }

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    if (op == UnaryOp::Abs) {
        auto type = col.type();
        std::shared_ptr<arrow::Array> arr;

        if (type->id() == arrow::Type::INT32) {
            auto vals = extract_column<int32_t, arrow::Int32Array>(col);
            arrow::Int32Builder b;
            for (auto& v : vals)
                v ? b.Append(std::abs(*v)) : b.AppendNull();
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::INT64) {
            auto vals = extract_column<int64_t, arrow::Int64Array>(col);
            arrow::Int64Builder b;
            for (auto& v : vals)
                v ? b.Append(std::abs(*v)) : b.AppendNull();
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::FLOAT) {
            auto vals = extract_column<float, arrow::FloatArray>(col);
            arrow::FloatBuilder b;
            for (auto& v : vals)
                v ? b.Append(std::abs(*v)) : b.AppendNull();
            b.Finish(&arr);
        }
        else if (type->id() == arrow::Type::DOUBLE) {
            auto vals = extract_column<double, arrow::DoubleArray>(col);
            arrow::DoubleBuilder b;
            for (auto& v : vals)
                v ? b.Append(std::abs(*v)) : b.AppendNull();
            b.Finish(&arr);
        }
        else {
            throw std::runtime_error("abs needs numeric input");
        }

        return make_chunked(arr);
    }

    throw std::runtime_error("unknown unary op");
}


// string match ops
std::shared_ptr<arrow::ChunkedArray> apply_str_match(
    const arrow::ChunkedArray& col,
    StrMatchOp op,
    const std::string& pattern)
{
    if (!is_string_type(*col.type()))
        throw std::runtime_error("string match needs string column");

    auto vals = extract_string_column(col);
    arrow::BooleanBuilder b;

    for (auto& v : vals) {
        if (!v) { b.AppendNull(); continue; }

        bool res = false;

        switch (op) {
            case StrMatchOp::Contains:
                res = v->find(pattern) != std::string::npos; break;
            case StrMatchOp::StartsWith:
                res = v->rfind(pattern, 0) == 0; break;
            case StrMatchOp::EndsWith:
                res = v->size() >= pattern.size() &&
                      v->compare(v->size() - pattern.size(),
                                 pattern.size(), pattern) == 0;
                break;
        }

        b.Append(res);
    }

    std::shared_ptr<arrow::Array> arr;
    b.Finish(&arr);
    return make_chunked(arr);
}


// aggregation on whole column (no grouping)
std::shared_ptr<arrow::ChunkedArray> apply_agg(
    const arrow::ChunkedArray& col, AggOp op)
{
    if (op == AggOp::Count) {
        int64_t cnt = 0;

        for (int c = 0; c < col.num_chunks(); c++) {
            auto chunk = col.chunk(c);
            for (int64_t i = 0; i < chunk->length(); i++)
                if (!chunk->IsNull(i)) cnt++;
        }

        arrow::Int64Builder b;
        b.Append(cnt);

        std::shared_ptr<arrow::Array> arr;
        b.Finish(&arr);
        return make_chunked(arr);
    }

    if (!is_numeric_type(*col.type()))
        throw std::runtime_error("agg needs numeric column");

    std::vector<double> vals;

    for (int c = 0; c < col.num_chunks(); c++) {
        auto chunk = col.chunk(c);

        for (int64_t i = 0; i < chunk->length(); i++) {
            if (chunk->IsNull(i)) continue;

            switch (chunk->type()->id()) {
                case arrow::Type::INT32:
                    vals.push_back(std::static_pointer_cast<arrow::Int32Array>(chunk)->Value(i));
                    break;
                case arrow::Type::INT64:
                    vals.push_back(std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(i));
                    break;
                case arrow::Type::FLOAT:
                    vals.push_back(std::static_pointer_cast<arrow::FloatArray>(chunk)->Value(i));
                    break;
                case arrow::Type::DOUBLE:
                    vals.push_back(std::static_pointer_cast<arrow::DoubleArray>(chunk)->Value(i));
                    break;
                default: break;
            }
        }
    }

    arrow::DoubleBuilder b;

    if (vals.empty()) {
        b.AppendNull();
    } else {
        double res = 0;

        switch (op) {
            case AggOp::Sum:
                res = std::accumulate(vals.begin(), vals.end(), 0.0); break;
            case AggOp::Mean:
                res = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size(); break;
            case AggOp::Min:
                res = *std::min_element(vals.begin(), vals.end()); break;
            case AggOp::Max:
                res = *std::max_element(vals.begin(), vals.end()); break;
            default: break;
        }

        b.Append(res);
    }

    std::shared_ptr<arrow::Array> arr;
    b.Finish(&arr);
    return make_chunked(arr);
}

} // namespace dataframelib