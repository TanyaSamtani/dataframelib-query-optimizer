#include "eager/eager_dataframe.h"
#include "lazy/lazy_dataframe.h"
#include "expression/expression.h"
#include <arrow/api.h>

namespace dataframelib {

EagerDataFrame read_csv(const std::string& path) {
    return EagerDataFrame::read_csv(path);
}

EagerDataFrame read_parquet(const std::string& path) {
    return EagerDataFrame::read_parquet(path);
}

LazyDataFrame scan_csv(const std::string& path) {
    return LazyDataFrame::scan_csv(path);
}

LazyDataFrame scan_parquet(const std::string& path) {
    return LazyDataFrame::scan_parquet(path);
}

EagerDataFrame from_columns(
    const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>>& cols)
{
    return EagerDataFrame::from_columns(cols);
}

} // namespace dataframelib
