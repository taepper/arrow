// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied. See the License for the
// specific language governing permissions and limitations
// under the License.

#include <arrow/api.h>
#include <arrow/json/from_string.h>
#include <arrow/result.h>
#include <arrow/type_traits.h>
#include <arrow/util/iterator.h>
#include <arrow/visit_array_inline.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// Transforming Arrow data into dynamic row data
// When building connectors to other data systems, it's common to send data in
// row-based structures. While the row_wise_conversion_example.cc shows how to
// handle this conversion for fixed schemas, this example demonstrates how to
// convert Arrow data into row-based JSON data for a useful subset of nested
// Arrow schemas. See json_to_arrow_converter.cc for the opposite direction.
//
// We use the following helpers and patterns here:
//  * arrow::TableBatchReader and Arrow iterators for converting Arrow tables
//    into row-based JSON data
//  * arrow::VisitArrayInline for implementing a visitor pattern with Arrow to
//    handle different array types
//  * arrow::enable_if_primitive_ctype to create a template method that handles
//    conversion for Arrow types that have corresponding C types (bool, integer,
//    float).

// Append `value` to `out` as a quoted and escaped JSON string.
void AppendJsonString(std::string_view value, std::string* out) {
  out->push_back('"');
  for (unsigned char c : value) {
    switch (c) {
      case '"':
        out->append("\\\"");
        break;
      case '\\':
        out->append("\\\\");
        break;
      case '\n':
        out->append("\\n");
        break;
      case '\r':
        out->append("\\r");
        break;
      case '\t':
        out->append("\\t");
        break;
      default:
        if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          out->append(buffer);
        } else {
          out->push_back(static_cast<char>(c));
        }
    }
  }
  out->push_back('"');
}

// Return a boolean, integer or floating point value as JSON text.
template <typename T>
std::string FormatPrimitive(T value) {
  if constexpr (std::is_same_v<T, bool>) {
    return value ? "true" : "false";
  } else if constexpr (std::is_floating_point_v<T>) {
    if (!std::isfinite(value)) {
      // JSON has no representation for NaN or infinity.
      return "null";
    }
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss.precision(17);
    ss << value;
    return ss.str();
  } else {
    return std::to_string(value);
  }
}

// Join the converted columns into the JSON object of one row.
std::string ObjectToJson(const std::vector<std::shared_ptr<arrow::Field>>& fields,
                         const std::vector<std::vector<std::string>>& columns,
                         int64_t row) {
  std::string json = "{";
  for (size_t i = 0; i < fields.size(); ++i) {
    if (i > 0) {
      json.push_back(',');
    }
    AppendJsonString(fields[i]->name(), &json);
    json.push_back(':');
    json += columns[i][row];
  }
  json.push_back('}');
  return json;
}

/// \brief Visitor that writes the elements of one Arrow array as JSON.
///
/// Implements Visit() methods for each type of Arrow Array. Each one produces the
/// JSON text of every element of the array ("null" for null elements).
class JsonColumnWriter {
 public:
  /// \brief Retrieve the JSON text of each element.
  std::vector<std::string> Values() && { return std::move(values_); }

  // Default implementation
  arrow::Status Visit(const arrow::Array& array) {
    return arrow::Status::NotImplemented("Cannot convert to json for array of type ",
                                         array.type()->ToString());
  }

  // Handles booleans, integers, floats
  template <typename ArrayType, typename DataClass = typename ArrayType::TypeClass>
  arrow::enable_if_primitive_ctype<DataClass, arrow::Status> Visit(
      const ArrayType& array) {
    values_.reserve(array.length());
    for (int64_t i = 0; i < array.length(); ++i) {
      values_.push_back(array.IsNull(i) ? "null" : FormatPrimitive(array.Value(i)));
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::StringArray& array) {
    values_.reserve(array.length());
    for (int64_t i = 0; i < array.length(); ++i) {
      if (array.IsNull(i)) {
        values_.push_back("null");
      } else {
        values_.emplace_back();
        AppendJsonString(array.GetView(i), &values_.back());
      }
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::StructArray& array) {
    const arrow::StructType* type = array.struct_type();

    // Convert each child column recursively.
    std::vector<std::vector<std::string>> columns;
    for (int i = 0; i < type->num_fields(); ++i) {
      JsonColumnWriter child_writer;
      ARROW_RETURN_NOT_OK(arrow::VisitArrayInline(*array.field(i), &child_writer));
      columns.push_back(std::move(child_writer).Values());
    }

    values_.reserve(array.length());
    for (int64_t i = 0; i < array.length(); ++i) {
      values_.push_back(array.IsNull(i) ? "null"
                                        : ObjectToJson(type->fields(), columns, i));
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::ListArray& array) {
    if (array.length() == 0) {
      return arrow::Status::OK();
    }

    // Only convert the part of the child values that this (possibly sliced) array
    // refers to.
    const int64_t begin = array.value_offset(0);
    const int64_t end = array.value_offset(array.length());
    JsonColumnWriter child_writer;
    ARROW_RETURN_NOT_OK(arrow::VisitArrayInline(
        *array.values()->Slice(begin, end - begin), &child_writer));
    std::vector<std::string> child_values = std::move(child_writer).Values();

    values_.reserve(array.length());
    for (int64_t i = 0; i < array.length(); ++i) {
      if (array.IsNull(i)) {
        values_.push_back("null");
        continue;
      }
      std::string json = "[";
      for (int64_t j = array.value_offset(i); j < array.value_offset(i + 1); ++j) {
        if (j > array.value_offset(i)) {
          json.push_back(',');
        }
        json += child_values[j - begin];
      }
      json.push_back(']');
      values_.push_back(std::move(json));
    }
    return arrow::Status::OK();
  }

 private:
  std::vector<std::string> values_;
};  // JsonColumnWriter

// Convert a single batch of Arrow data into JSON rows.
// Rows are held by shared_ptr because Arrow iterators signal end-of-iteration
// with a sentinel value (a null pointer here).
arrow::Result<std::vector<std::shared_ptr<std::string>>> ConvertToVector(
    const std::shared_ptr<arrow::RecordBatch>& batch) {
  // Visit each column of the batch, converting all of its values at once.
  std::vector<std::vector<std::string>> columns;
  for (int i = 0; i < batch->num_columns(); ++i) {
    JsonColumnWriter writer;
    ARROW_RETURN_NOT_OK(arrow::VisitArrayInline(*batch->column(i), &writer));
    columns.push_back(std::move(writer).Values());
  }

  // Then join the columns into one JSON object per row.
  std::vector<std::shared_ptr<std::string>> rows;
  rows.reserve(batch->num_rows());
  for (int64_t i = 0; i < batch->num_rows(); ++i) {
    rows.push_back(std::make_shared<std::string>(
        ObjectToJson(batch->schema()->fields(), columns, i)));
  }
  return rows;
}

class ArrowToJsonConverter {
 public:
  /// Convert an Arrow table into an iterator of JSON rows
  arrow::Iterator<std::shared_ptr<std::string>> ConvertToIterator(
      std::shared_ptr<arrow::Table> table, size_t batch_size) {
    // Use TableBatchReader to divide table into smaller batches. The batches
    // created are zero-copy slices with *at most* `batch_size` rows.
    auto batch_reader = std::make_shared<arrow::TableBatchReader>(std::move(table));
    batch_reader->set_chunksize(batch_size);

    auto read_batch = [](const std::shared_ptr<arrow::RecordBatch>& batch)
        -> arrow::Result<arrow::Iterator<std::shared_ptr<std::string>>> {
      ARROW_ASSIGN_OR_RAISE(auto rows, ConvertToVector(batch));
      return arrow::MakeVectorIterator(std::move(rows));
    };

    auto nested_iter = arrow::MakeMaybeMapIterator(
        read_batch, arrow::MakeIteratorFromReader(std::move(batch_reader)));

    return arrow::MakeFlattenIterator(std::move(nested_iter));
  }
};  // ArrowToJsonConverter

arrow::Status DoRowConversion(int32_t batch_size) {
  // Create a table to convert
  auto metrics_schema = arrow::list(arrow::struct_({
      arrow::field("key", arrow::utf8()),
      arrow::field("value", arrow::int64()),
  }));
  auto schema = arrow::schema(
      {arrow::field("pk", arrow::int64()), arrow::field("date_created", arrow::utf8()),
       arrow::field("data", arrow::struct_({arrow::field("deleted", arrow::boolean()),
                                            arrow::field("metrics", metrics_schema)}))});

  ARROW_ASSIGN_OR_RAISE(
      std::shared_ptr<arrow::Array> rows,
      arrow::json::ArrayFromJSONString(arrow::struct_(schema->fields()), R"([
        {"pk": 1, "date_created": "2020-10-01", "data": {"deleted": true, "metrics": [{"key": "x", "value": 1}]}},
        {"pk": 2, "date_created": "2020-10-03", "data": {"deleted": false, "metrics": []}},
        {"pk": 3, "date_created": "2020-10-05", "data": {"deleted": false, "metrics": [{"key": "x", "value": 33}, {"key": "x", "value": 42}]}}
      ])"));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::RecordBatch> batch,
                        arrow::RecordBatch::FromStructArray(rows));
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table,
                        arrow::Table::FromRecordBatches({batch}));

  // Print table
  std::cout << table->ToString() << std::endl;

  //(Doc section: Convert to Rows)
  // Create converter
  ArrowToJsonConverter to_json_converter;

  // Convert table into JSON (row) iterator
  auto json_iter = to_json_converter.ConvertToIterator(table, batch_size);

  // Print each row
  for (arrow::Result<std::shared_ptr<std::string>> json_result : json_iter) {
    ARROW_ASSIGN_OR_RAISE(auto json, std::move(json_result));
    std::cout << *json << std::endl;
  }
  //(Doc section: Convert to Rows)

  return arrow::Status::OK();
}

int main(int argc, char** argv) {
  int32_t batch_size = argc > 1 ? std::atoi(argv[1]) : 2;

  if (batch_size <= 0) {
    std::cerr << "Error: batch_size must be > 0." << std::endl;
    return EXIT_FAILURE;
  }

  arrow::Status status = DoRowConversion(batch_size);

  if (!status.ok()) {
    std::cerr << "Error occurred: " << status.message() << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
