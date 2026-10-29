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
#include <arrow/result.h>
#include <arrow/table_builder.h>
#include <arrow/visit_type_inline.h>

#include <simdjson.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Transforming dynamic row data into Arrow data
// When building connectors to other data systems, it's common to receive data in
// row-based structures. While the row_wise_conversion_example.cc shows how to
// handle this conversion for fixed schemas, this example demonstrates how to
// convert row-based JSON data into Arrow data for a useful subset of nested
// Arrow schemas. See arrow_to_json_converter.cc for the opposite direction.
//
// We use the following helpers and patterns here:
//  * simdjson's DOM API for parsing JSON rows
//  * arrow::RecordBatchBuilder for constructing Arrow arrays from row data
//  * arrow::VisitTypeInline for implementing a visitor pattern with Arrow to
//    handle different types

// Convert a simdjson result into an arrow::Result, so that errors are reported
// as arrow::Status rather than as exceptions.
template <typename T>
arrow::Result<T> Unwrap(simdjson::simdjson_result<T> result, const char* what) {
  T value{};
  simdjson::error_code error = std::move(result).get(value);
  if (error) {
    return arrow::Status::Invalid(what, ": ", simdjson::error_message(error));
  }
  return value;
}

// Look up a field of a JSON object. Returns std::nullopt if the field is missing.
arrow::Result<std::optional<simdjson::dom::element>> GetField(
    simdjson::dom::object object, std::string_view name) {
  simdjson::dom::element value;
  simdjson::error_code error = object.at_key(name).get(value);
  if (error == simdjson::NO_SUCH_FIELD) {
    return std::nullopt;
  }
  if (error) {
    return arrow::Status::Invalid("Failed to get JSON field '", name,
                                  "': ", simdjson::error_message(error));
  }
  return value;
}

// A JSON value, or std::nullopt if it is missing.
using JsonValue = std::optional<simdjson::dom::element>;

bool IsNull(const JsonValue& value) { return !value.has_value() || value->is_null(); }

/// \brief Visitor that appends a JSON value to an Arrow builder.
///
/// Implements Visit() methods for each Arrow type; each one appends the current
/// value directly to the builder, recursing into the child builders for nested
/// types.
class JsonValueConverter {
 public:
  /// \brief Append `value` to `builder`, according to `type`.
  arrow::Status Convert(const arrow::DataType& type, arrow::ArrayBuilder* builder,
                        const JsonValue& value) {
    if (IsNull(value)) {
      return builder->AppendNull();
    }
    builder_ = builder;
    value_ = *value;
    return arrow::VisitTypeInline(type, this);
  }

  // Default implementation
  arrow::Status Visit(const arrow::DataType& type) {
    return arrow::Status::NotImplemented(
        "Cannot convert json value to Arrow array of type ", type.ToString());
  }

  arrow::Status Visit(const arrow::Int64Type& type) {
    auto* builder = static_cast<arrow::Int64Builder*>(builder_);
    if (value_.is_uint64()) {
      ARROW_ASSIGN_OR_RAISE(auto number,
                            Unwrap(value_.get_uint64(), "Failed to get JSON uint64"));
      if (number > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return arrow::Status::Invalid("JSON uint64 value does not fit in int64");
      }
      return builder->Append(static_cast<int64_t>(number));
    }
    ARROW_ASSIGN_OR_RAISE(auto number,
                          Unwrap(value_.get_int64(), "Failed to get JSON int64"));
    return builder->Append(number);
  }

  arrow::Status Visit(const arrow::DoubleType& type) {
    auto* builder = static_cast<arrow::DoubleBuilder*>(builder_);
    ARROW_ASSIGN_OR_RAISE(auto number,
                          Unwrap(value_.get_double(), "Failed to get JSON double"));
    return builder->Append(number);
  }

  arrow::Status Visit(const arrow::StringType& type) {
    auto* builder = static_cast<arrow::StringBuilder*>(builder_);
    ARROW_ASSIGN_OR_RAISE(auto string,
                          Unwrap(value_.get_string(), "Failed to get JSON string"));
    return builder->Append(string);
  }

  arrow::Status Visit(const arrow::BooleanType& type) {
    auto* builder = static_cast<arrow::BooleanBuilder*>(builder_);
    ARROW_ASSIGN_OR_RAISE(auto boolean,
                          Unwrap(value_.get_bool(), "Failed to get JSON boolean"));
    return builder->Append(boolean);
  }

  arrow::Status Visit(const arrow::StructType& type) {
    auto* builder = static_cast<arrow::StructBuilder*>(builder_);
    ARROW_ASSIGN_OR_RAISE(auto object,
                          Unwrap(value_.get_object(), "Failed to get JSON object"));
    ARROW_RETURN_NOT_OK(builder->Append());

    // Append each field to its child builder. Missing fields become nulls.
    for (int i = 0; i < type.num_fields(); ++i) {
      ARROW_ASSIGN_OR_RAISE(auto child, GetField(object, type.field(i)->name()));
      JsonValueConverter child_converter;
      ARROW_RETURN_NOT_OK(child_converter.Convert(
          *type.field(i)->type(), builder->child_builder(i).get(), child));
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::ListType& type) {
    auto* builder = static_cast<arrow::ListBuilder*>(builder_);
    ARROW_ASSIGN_OR_RAISE(auto array,
                          Unwrap(value_.get_array(), "Failed to get JSON array"));
    // Start a new list, then append its elements to the value builder.
    ARROW_RETURN_NOT_OK(builder->Append());
    for (simdjson::dom::element element : array) {
      JsonValueConverter child_converter;
      ARROW_RETURN_NOT_OK(
          child_converter.Convert(*type.value_type(), builder->value_builder(), element));
    }
    return arrow::Status::OK();
  }

 private:
  arrow::ArrayBuilder* builder_ = nullptr;
  simdjson::dom::element value_;
};  // JsonValueConverter

arrow::Result<std::shared_ptr<arrow::RecordBatch>> ConvertToRecordBatch(
    const std::vector<std::string>& rows, std::shared_ptr<arrow::Schema> schema) {
  // RecordBatchBuilder will create array builders for us for each field in our
  // schema. By passing the number of output rows (`rows.size()`) we can
  // pre-allocate the correct size of arrays, except of course in the case of
  // string, byte, and list arrays, which have dynamic lengths.
  std::unique_ptr<arrow::RecordBatchBuilder> batch_builder;
  ARROW_ASSIGN_OR_RAISE(
      batch_builder,
      arrow::RecordBatchBuilder::Make(schema, arrow::default_memory_pool(), rows.size()));

  // The parser reuses its internal buffers for every row. Each row is appended to
  // the builders before the next one is parsed, so its DOM elements only need to
  // stay valid until then.
  simdjson::dom::parser parser;
  JsonValueConverter converter;
  for (const std::string& row : rows) {
    ARROW_ASSIGN_OR_RAISE(auto element,
                          Unwrap(parser.parse(row), "Failed to parse JSON row"));
    ARROW_ASSIGN_OR_RAISE(auto object,
                          Unwrap(element.get_object(), "Failed to get JSON object"));

    // Append each field of the row to its column builder.
    for (int i = 0; i < batch_builder->num_fields(); ++i) {
      std::shared_ptr<arrow::Field> field = schema->field(i);
      ARROW_ASSIGN_OR_RAISE(auto value, GetField(object, field->name()));
      ARROW_RETURN_NOT_OK(
          converter.Convert(*field->type(), batch_builder->GetField(i), value));
    }
  }

  std::shared_ptr<arrow::RecordBatch> batch;
  ARROW_ASSIGN_OR_RAISE(batch, batch_builder->Flush());

  // Use RecordBatch::ValidateFull() to make sure arrays were correctly constructed.
  ARROW_RETURN_NOT_OK(batch->ValidateFull());
  return batch;
}  // ConvertToRecordBatch

arrow::Status DoRowConversion(int32_t num_rows) {
  //(Doc section: Convert to Arrow)
  // Write JSON records
  std::vector<std::string> json_records = {
      R"({"pk": 1, "date_created": "2020-10-01", "data": {"deleted": true, "metrics": [{"key": "x", "value": 1}]}})",
      R"({"pk": 2, "date_created": "2020-10-03", "data": {"deleted": false, "metrics": []}})",
      R"({"pk": 3, "date_created": "2020-10-05", "data": {"deleted": false, "metrics": [{"key": "x", "value": 33}, {"key": "x", "value": 42}]}})"};

  std::vector<std::string> records;
  records.reserve(num_rows);
  for (int32_t i = 0; i < num_rows; ++i) {
    records.push_back(json_records[i % json_records.size()]);
  }

  for (const auto& json : records) {
    std::cout << json << std::endl;
  }

  auto metrics_schema = arrow::list(arrow::struct_({
      arrow::field("key", arrow::utf8()),
      arrow::field("value", arrow::int64()),
  }));
  auto schema = arrow::schema(
      {arrow::field("pk", arrow::int64()), arrow::field("date_created", arrow::utf8()),
       arrow::field("data", arrow::struct_({arrow::field("deleted", arrow::boolean()),
                                            arrow::field("metrics", metrics_schema)}))});

  // Convert records into a table
  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::RecordBatch> batch,
                        ConvertToRecordBatch(records, schema));

  ARROW_ASSIGN_OR_RAISE(std::shared_ptr<arrow::Table> table,
                        arrow::Table::FromRecordBatches({batch}));

  // Print table
  std::cout << table->ToString() << std::endl;
  ARROW_RETURN_NOT_OK(table->ValidateFull());
  //(Doc section: Convert to Arrow)

  return arrow::Status::OK();
}

int main(int argc, char** argv) {
  int32_t num_rows = argc > 1 ? std::atoi(argv[1]) : 100;

  if (num_rows < 0) {
    std::cerr << "Error: num_rows must be >= 0." << std::endl;
    return EXIT_FAILURE;
  }

  arrow::Status status = DoRowConversion(num_rows);

  if (!status.ok()) {
    std::cerr << "Error occurred: " << status.message() << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
