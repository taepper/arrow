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

// Collect the values of the given fields from each JSON object, one vector per
// field. Missing fields and fields of null objects are returned as std::nullopt.
arrow::Result<std::vector<std::vector<JsonValue>>> GetAllChildValues(
    const std::vector<JsonValue>& objects, const arrow::FieldVector& fields) {
  std::vector<std::vector<JsonValue>> children(fields.size());
  for (auto& values : children) {
    values.reserve(objects.size());
  }

  for (const JsonValue& value : objects) {
    if (IsNull(value)) {
      for (auto& values : children) {
        values.push_back(std::nullopt);
      }
      continue;
    }
    ARROW_ASSIGN_OR_RAISE(auto object,
                          Unwrap(value->get_object(), "Failed to get JSON object"));
    for (size_t i = 0; i < fields.size(); ++i) {
      ARROW_ASSIGN_OR_RAISE(auto child, GetField(object, fields[i]->name()));
      children[i].push_back(child);
    }
  }
  return children;
}  // GetAllChildValues

/// \brief Visitor that appends the JSON values of one column to an Arrow builder.
///
/// Implements Visit() methods for each Arrow type; each one appends one value per row.
class JsonValueConverter {
 public:
  /// \brief Append `values` (one per row) to `builder`, according to `type`.
  arrow::Status Convert(const arrow::DataType& type, arrow::ArrayBuilder* builder,
                        const std::vector<JsonValue>& values) {
    builder_ = builder;
    values_ = &values;
    return arrow::VisitTypeInline(type, this);
  }

  // Default implementation
  arrow::Status Visit(const arrow::DataType& type) {
    return arrow::Status::NotImplemented(
        "Cannot convert json value to Arrow array of type ", type.ToString());
  }

  arrow::Status Visit(const arrow::Int64Type& type) {
    auto* builder = static_cast<arrow::Int64Builder*>(builder_);
    for (const JsonValue& value : *values_) {
      if (IsNull(value)) {
        ARROW_RETURN_NOT_OK(builder->AppendNull());
      } else if (value->is_uint64()) {
        ARROW_ASSIGN_OR_RAISE(auto number,
                              Unwrap(value->get_uint64(), "Failed to get JSON uint64"));
        if (number > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return arrow::Status::Invalid("JSON uint64 value does not fit in int64");
        }
        ARROW_RETURN_NOT_OK(builder->Append(static_cast<int64_t>(number)));
      } else {
        ARROW_ASSIGN_OR_RAISE(auto number,
                              Unwrap(value->get_int64(), "Failed to get JSON int64"));
        ARROW_RETURN_NOT_OK(builder->Append(number));
      }
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::DoubleType& type) {
    auto* builder = static_cast<arrow::DoubleBuilder*>(builder_);
    for (const JsonValue& value : *values_) {
      if (IsNull(value)) {
        ARROW_RETURN_NOT_OK(builder->AppendNull());
      } else {
        ARROW_ASSIGN_OR_RAISE(auto number,
                              Unwrap(value->get_double(), "Failed to get JSON double"));
        ARROW_RETURN_NOT_OK(builder->Append(number));
      }
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::StringType& type) {
    auto* builder = static_cast<arrow::StringBuilder*>(builder_);
    for (const JsonValue& value : *values_) {
      if (IsNull(value)) {
        ARROW_RETURN_NOT_OK(builder->AppendNull());
      } else {
        ARROW_ASSIGN_OR_RAISE(auto string,
                              Unwrap(value->get_string(), "Failed to get JSON string"));
        ARROW_RETURN_NOT_OK(builder->Append(string));
      }
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::BooleanType& type) {
    auto* builder = static_cast<arrow::BooleanBuilder*>(builder_);
    for (const JsonValue& value : *values_) {
      if (IsNull(value)) {
        ARROW_RETURN_NOT_OK(builder->AppendNull());
      } else {
        ARROW_ASSIGN_OR_RAISE(auto boolean,
                              Unwrap(value->get_bool(), "Failed to get JSON boolean"));
        ARROW_RETURN_NOT_OK(builder->Append(boolean));
      }
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::StructType& type) {
    auto* builder = static_cast<arrow::StructBuilder*>(builder_);

    // Collect all child values in one pass over the rows, then convert each
    // child column recursively.
    ARROW_ASSIGN_OR_RAISE(auto children, GetAllChildValues(*values_, type.fields()));
    for (int i = 0; i < type.num_fields(); ++i) {
      JsonValueConverter child_converter;
      ARROW_RETURN_NOT_OK(child_converter.Convert(
          *type.field(i)->type(), builder->child_builder(i).get(), children[i]));
    }

    // Make null bitmap
    for (const JsonValue& value : *values_) {
      ARROW_RETURN_NOT_OK(builder->Append(!IsNull(value)));
    }
    return arrow::Status::OK();
  }

  arrow::Status Visit(const arrow::ListType& type) {
    auto* builder = static_cast<arrow::ListBuilder*>(builder_);

    // Values and offsets need to be interleaved in ListBuilder, so first collect the
    // elements of all the lists and convert them into a temporary array.
    std::vector<JsonValue> child_values;
    std::vector<int64_t> sizes;
    for (const JsonValue& value : *values_) {
      int64_t size = 0;
      if (!IsNull(value)) {
        ARROW_ASSIGN_OR_RAISE(auto array,
                              Unwrap(value->get_array(), "Failed to get JSON array"));
        for (simdjson::dom::element element : array) {
          child_values.push_back(element);
          ++size;
        }
      }
      sizes.push_back(size);
    }

    std::unique_ptr<arrow::ArrayBuilder> tmp_value_builder;
    ARROW_ASSIGN_OR_RAISE(tmp_value_builder,
                          arrow::MakeBuilder(builder->value_builder()->type()));
    JsonValueConverter child_converter;
    ARROW_RETURN_NOT_OK(child_converter.Convert(*type.value_type(),
                                                tmp_value_builder.get(), child_values));

    std::shared_ptr<arrow::Array> values_array;
    ARROW_RETURN_NOT_OK(tmp_value_builder->Finish(&values_array));
    arrow::ArraySpan values_span(*values_array->data());

    arrow::ArrayBuilder* value_builder = builder->value_builder();
    int64_t offset = 0;
    for (size_t i = 0; i < values_->size(); ++i) {
      ARROW_RETURN_NOT_OK(builder->Append(!IsNull((*values_)[i])));
      if (sizes[i] > 0) {
        ARROW_RETURN_NOT_OK(
            value_builder->AppendArraySlice(values_span, offset, sizes[i]));
        offset += sizes[i];
      }
    }
    return arrow::Status::OK();
  }

 private:
  arrow::ArrayBuilder* builder_ = nullptr;
  const std::vector<JsonValue>* values_ = nullptr;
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

  // Parse each row into its own document, so that all DOM elements remain valid while
  // the converter visits the rows once per column. The documents must not move
  // after parsing, so the vector is sized once and never grown.
  simdjson::dom::parser parser;
  std::vector<simdjson::dom::document> documents(rows.size());

  std::vector<JsonValue> row_values;
  row_values.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    ARROW_ASSIGN_OR_RAISE(auto row,
                          Unwrap(parser.parse_into_document(documents[i], rows[i]),
                                 "Failed to parse JSON row"));
    row_values.emplace_back(row);
  }

  // Collect the values of all fields in one pass over the rows.
  ARROW_ASSIGN_OR_RAISE(auto children, GetAllChildValues(row_values, schema->fields()));

  // Inner converter will take the values of each field and be responsible for
  // appending them to the provided array builder.
  JsonValueConverter converter;
  for (int i = 0; i < batch_builder->num_fields(); ++i) {
    std::shared_ptr<arrow::Field> field = schema->field(i);
    ARROW_RETURN_NOT_OK(
        converter.Convert(*field->type(), batch_builder->GetField(i), children[i]));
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
