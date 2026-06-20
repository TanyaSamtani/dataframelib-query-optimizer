#pragma once

#include <string>
#include <memory>
#include <arrow/api.h>
#include <arrow/result.h>

namespace dataframelib {

// basic CSV helpers

arrow::Result<std::shared_ptr<arrow::Table>>
load_csv_table(const std::string& path);

arrow::Status
save_csv_table(const std::shared_ptr<arrow::Table>& table,
               const std::string& path);

arrow::Result<std::shared_ptr<arrow::Table>>
load_parquet_table(const std::string& path);

arrow::Status
save_parquet_table(const std::shared_ptr<arrow::Table>& table,
                   const std::string& path);

} // namespace dataframelib