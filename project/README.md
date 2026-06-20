# DataFrameLib

DataFrameLib is a small C++17 dataframe library for tabular data processing. It
uses Apache Arrow for all in-memory storage and CSV/Parquet I/O, and provides
both eager and lazy execution APIs.

## Features

- `EagerDataFrame` for immediate execution on materialised Arrow tables.
- `LazyDataFrame` for deferred execution through a plan tree.
- CSV and Parquet read/write support through Apache Arrow.
- Column expressions with literals, aliases, arithmetic, comparisons, boolean
  operators, null checks, string functions, and aggregations.
- DataFrame operations: `select`, `filter`, `with_column`, `group_by`,
  `aggregate`, `join`, `sort`, `head`, and `collect`.
- Rule-based query optimizer with constant folding, expression simplification,
  and local predicate/projection/limit rewrites.
- Graphviz plan output through `explain(path)` or `plan_path(path)`.

## Build

Install Apache Arrow and Parquet development packages, then build with CMake:

```bash
cmake -S . -B build
cmake --build build
```

If test sources are present in `tests/`, they are registered automatically by
the existing CMake configuration and can be run with:

```bash
ctest --test-dir build
```

## Example Usage

```cpp
#include "dataframelib/dataframelib.h"

using namespace dataframelib;

int main() {
    auto df = read_csv("data/sample.csv");

    auto result = df
        .filter(col("age") > 30)
        .select({col("name"), (col("salary") * 1.1).alias("new_salary")});

    result.write_csv("data/output.csv");
}
```

Lazy execution builds a plan first and executes it only when `collect()` or a
sink is called:

```cpp
auto df = scan_csv("data/sample.csv");

auto result = df
    .filter(col("age") > 30)
    .select({col("dept"), col("salary")})
    .group_by({"dept"})
    .aggregate({{"avg_salary", col("salary").mean()}});

result.plan_path("plan.png");
auto materialised = result.collect();
```

## 4. Public API Reference

### Free Functions

| Function | Description |
|---|---|
| `read_csv(path)` | Load a CSV file into an EagerDataFrame |
| `read_parquet(path)` | Load a Parquet file into an EagerDataFrame |
| `scan_csv(path)` | Create a LazyDataFrame from a CSV file |
| `scan_parquet(path)` | Create a LazyDataFrame from a Parquet file |
| `from_columns(cols)` | Build an EagerDataFrame from a vector of named Arrow arrays |
| `col(name)` | Create a column reference expression |
| `lit(value)` | Create a literal value expression |

### EagerDataFrame

| Method | Description |
|---|---|
| `select(col_names)` | Return a new DataFrame with only the specified columns |
| `select_exprs(exprs)` | Return a new DataFrame from evaluated expressions |
| `filter(predicate)` | Return rows where the boolean predicate is true |
| `with_column(name, expr)` | Add or replace a column computed from an expression |
| `group_by(keys)` | Group rows by key columns, returns grouped DataFrame |
| `aggregate(agg_specs)` | Compute aggregations per group, output col = col_opname |
| `join(other, on, how)` | Join two DataFrames on key columns (inner/left/outer) |
| `sort(cols, asc)` | Sort rows by columns ascending or descending |
| `head(n)` | Return the first n rows |
| `write_csv(path)` | Write DataFrame to a CSV file |
| `write_parquet(path)` | Write DataFrame to a Parquet file |
| `num_rows()` | Return the number of rows |
| `num_columns()` | Return the number of columns |
| `schema()` | Return the Arrow schema |

### LazyDataFrame

| Method | Description |
|---|---|
| `scan_csv(path)` | Create a LazyDataFrame from a CSV scan node |
| `scan_parquet(path)` | Create a LazyDataFrame from a Parquet scan node |
| `select(col_names)` | Add a SelectNode to the plan |
| `filter(predicate)` | Add a FilterNode to the plan |
| `with_column(name, expr)` | Add a WithColumnNode to the plan |
| `group_by(keys)` | Store group keys for the next aggregate call |
| `aggregate(agg_specs)` | Add an AggregateNode to the plan |
| `join(other, on, how)` | Add a JoinNode to the plan |
| `sort(cols, asc)` | Add a SortNode to the plan |
| `head(n)` | Add a LimitNode to the plan |
| `collect()` | Optimize and execute the plan, return EagerDataFrame |
| `explain(path)` | Write the optimized DAG to a file (.png or .dot) |
| `sink_csv(path)` | Execute plan and write result to CSV |
| `sink_parquet(path)` | Execute plan and write result to Parquet |

### Expression System

| Expression | Description |
|---|---|
| `col(name)` | Reference a column by name |
| `lit(value)` | Scalar constant (int64, double, bool, string) |
| `expr.alias(name)` | Rename the result of an expression |
| `a + b, a - b, a * b, a / b, a % b` | Arithmetic operations |
| `a.abs()` | Absolute value |
| `a == b, a != b, a < b, a <= b, a > b, a >= b` | Comparisons |
| `a & b, a \| b, ~a` | Boolean AND, OR, NOT |
| `a.is_null(), a.is_not_null()` | Null checks |
| `a.contains(s), a.starts_with(s), a.ends_with(s)` | String matching |
| `a.to_lower(), a.to_upper(), a.length()` | String operations |
| `a.sum(), a.mean(), a.min(), a.max(), a.count()` | Aggregations |

## Type Rules

Supported column types are `int32`, `int64`, `float32`, `float64`, `string`,
and `boolean`. Null values are represented using Arrow nulls. Element-wise
operations with null operands produce null results, except for `is_null()` and
`is_not_null()`. Aggregations count or aggregate non-null values and return null
for empty numeric groups.

Numeric operations allow numeric columns only. Mixing integer and `float32`
produces `float32`; operations involving `float64` produce `float64`.

## Optimizer

The optimizer is rule-based and runs during lazy `collect()` and sink calls.
It applies expression-level rewrites and safe local plan rewrites before
materialising the result. Predicate pushdown moves filters below projections
and below sorts when safe, so expensive sorting can run on fewer rows. It also
pushes eligible filters into the left input of inner and left joins when the
predicate uses only join keys or columns that are not known to come from the
right side.
Projection pushdown is implemented as an early `SelectNode`; file scans still
load the table through Arrow before that projection runs.
