cmake_minimum_required(VERSION 3.16)
project(DataFrameLib VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)
find_package(ArrowDataset REQUIRED)

add_library(dataframelib
    src/io/io.cpp
    src/free_functions.cpp
    src/expression/expression.cpp
    src/eager/eager_dataframe.cpp
    src/eager/ops_binary.cpp
    src/eager/ops_basic.cpp
    src/eager/ops_sort.cpp
    src/eager/ops_groupby.cpp
    src/eager/ops_join.cpp
    src/eager/ops_print.cpp
    src/lazy/lazy_dataframe.cpp
    src/optimizer/optimizer.cpp
)

target_include_directories(dataframelib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(dataframelib
    PUBLIC
        Arrow::arrow_shared
        Parquet::parquet_shared
        ArrowDataset::arrow_dataset_shared
)

enable_testing()

foreach(test_name test_eager test_lazy test_expression test_optimizer)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/${test_name}.cpp)
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE dataframelib)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endif()
endforeach()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_optimizer.cpp)
    add_executable(bench_optimizer benchmarks/bench_optimizer.cpp)
    target_link_libraries(bench_optimizer PRIVATE dataframelib)
endif()

target_compile_options(dataframelib PRIVATE -Wall -Wextra -Wpedantic)
