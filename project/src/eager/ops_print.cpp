#include "eager_dataframe.h"

#include <arrow/api.h>
#include <iostream>

namespace dataframelib {

void EagerDataFrame::print() const {
    std::cout << "Rows: " << table_->num_rows()
              << ", Cols: " << table_->num_columns() << "\n";
    std::cout << "Schema: " << table_->schema()->ToString() << "\n";

    // print first 5 rows of each column
    int64_t lim = std::min<int64_t>(5, table_->num_rows());

    for (int c = 0; c < table_->num_columns(); c++) {
        auto col  = table_->column(c);
        auto name = table_->schema()->field(c)->name();

        std::cout << name << ": [";
        int64_t cnt = 0;

        for (int ch = 0; ch < col->num_chunks() && cnt < lim; ch++) {
            auto arr = col->chunk(ch);
            for (int64_t i = 0; i < arr->length() && cnt < lim; i++, cnt++) {
                std::cout << arr->GetScalar(i).ValueOrDie()->ToString();
                if (cnt < lim - 1) std::cout << ", ";
            }
        }
        std::cout << "]\n";
    }
}

} // namespace dataframelib