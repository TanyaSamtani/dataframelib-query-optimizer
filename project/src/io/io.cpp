#include "io.h"

#include <arrow/csv/api.h>
#include <arrow/csv/writer.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <arrow/ipc/api.h>

namespace dataframelib {

// ---------------- CSV ----------------

arrow::Result<std::shared_ptr<arrow::Table>>
load_csv_table(const std::string& path) {
    ARROW_ASSIGN_OR_RAISE(auto file,
        arrow::io::ReadableFile::Open(path));

    auto read_opts    = arrow::csv::ReadOptions::Defaults();
    auto parse_opts   = arrow::csv::ParseOptions::Defaults();
    auto convert_opts = arrow::csv::ConvertOptions::Defaults();

    ARROW_ASSIGN_OR_RAISE(auto reader,
        arrow::csv::TableReader::Make(
            arrow::io::default_io_context(),
            file,
            read_opts,
            parse_opts,
            convert_opts));

    ARROW_ASSIGN_OR_RAISE(auto table, reader->Read());
    return table;
}

arrow::Status
save_csv_table(const std::shared_ptr<arrow::Table>& table,
               const std::string& path) {
    ARROW_ASSIGN_OR_RAISE(auto out,
        arrow::io::FileOutputStream::Open(path));

    auto opts = arrow::csv::WriteOptions::Defaults();

    ARROW_ASSIGN_OR_RAISE(auto writer,
        arrow::csv::MakeCSVWriter(out, table->schema(), opts));

    ARROW_RETURN_NOT_OK(writer->WriteTable(*table));
    ARROW_RETURN_NOT_OK(writer->Close());

    return arrow::Status::OK();
}

// ---------------- Parquet ----------------

arrow::Result<std::shared_ptr<arrow::Table>>
load_parquet_table(const std::string& path) {
    ARROW_ASSIGN_OR_RAISE(auto file,
        arrow::io::ReadableFile::Open(path));

    // OpenFile returns a Result, takes only file + memory pool
    ARROW_ASSIGN_OR_RAISE(auto reader,
        parquet::arrow::OpenFile(file, arrow::default_memory_pool()));

    // ReadTable also returns a Result now
    ARROW_ASSIGN_OR_RAISE(auto table, reader->ReadTable());

    return table;
}

arrow::Status
save_parquet_table(const std::shared_ptr<arrow::Table>& table,
                   const std::string& path) {
    ARROW_ASSIGN_OR_RAISE(auto out,
        arrow::io::FileOutputStream::Open(path));

    // using a reasonable default chunk size
    ARROW_RETURN_NOT_OK(
        parquet::arrow::WriteTable(
            *table,
            arrow::default_memory_pool(),
            out,
            1024 * 1024));

    return arrow::Status::OK();
}

} // namespace dataframelib