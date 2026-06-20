#pragma once

#include <arrow/api.h>
#include <arrow/status.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef ARROW_THROW_NOT_OK
#define ARROW_THROW_NOT_OK(expr)                                  \
    do {                                                          \
        ::arrow::Status _arrow_throw_st = (expr);                 \
        if (!_arrow_throw_st.ok())                                \
            throw std::runtime_error(_arrow_throw_st.ToString()); \
    } while (0)
#endif

#include "expression/expression.h"
#include "eager/eager_dataframe.h"
#include "lazy/lazy_dataframe.h"
#include "optimizer/optimizer.h"

namespace dataframelib {

EagerDataFrame read_csv(const std::string& path);
EagerDataFrame read_parquet(const std::string& path);
LazyDataFrame scan_csv(const std::string& path);
LazyDataFrame scan_parquet(const std::string& path);
EagerDataFrame from_columns(
    const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& cols);

} // namespace dataframelib
