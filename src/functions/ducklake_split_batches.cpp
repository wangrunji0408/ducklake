#include "functions/ducklake_table_functions.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/common/exception.hpp"
#include <algorithm>

namespace duckdb {

struct SplitBatchesBindData : public TableFunctionData {
	// Store information about input table structure
	vector<LogicalType> input_table_types;
	vector<string> input_table_names;
	
	// Target batch size parameter
	uint64_t target_batch_size;
};

struct SplitBatchesGlobalState : public GlobalTableFunctionState {
	SplitBatchesGlobalState() : partition_id_counter(0), current_batch_size(0) {}
	uint64_t partition_id_counter;
	uint64_t current_batch_size;  // Accumulated rows in current partition
	
	// Buffer for accumulating rows across files
	vector<vector<Value>> current_partition_rows;
};

static unique_ptr<FunctionData> SplitBatchesBind(ClientContext &context, TableFunctionBindInput &input,
                                                 vector<LogicalType> &return_types, vector<string> &names) {
	// Get batch_size from named parameters
	auto batch_size_entry = input.named_parameters.find("batch_size");
	if (batch_size_entry == input.named_parameters.end()) {
		throw BinderException("split_batches requires named parameter: batch_size");
	}
	
	// Validate batch_size parameter
	auto batch_size_value = batch_size_entry->second;
	if (batch_size_value.type() != LogicalType::UBIGINT) {
		throw BinderException("batch_size parameter must be UBIGINT");
	}
	uint64_t batch_size = batch_size_value.GetValue<uint64_t>();
	if (batch_size == 0) {
		throw BinderException("batch_size must be greater than 0");
	}
	
	// Validate input table structure
	if (input.input_table_types.size() != 3) {
		throw BinderException("split_batches expects input table with 3 columns: (path, row_id_start, row_id_end)");
	}
	
	// Validate column types
	if (input.input_table_types[0] != LogicalType::VARCHAR) {
		throw BinderException("First column 'path' must be VARCHAR");
	}
	if (input.input_table_types[1] != LogicalType::UBIGINT) {
		throw BinderException("Second column 'row_id_start' must be UBIGINT");
	}
	if (input.input_table_types[2] != LogicalType::UBIGINT) {
		throw BinderException("Third column 'row_id_end' must be UBIGINT");
	}
	
	// Output signature: path, row_id_start, row_id_end, partition_id
	return_types = {LogicalType::VARCHAR, LogicalType::UBIGINT, LogicalType::UBIGINT, LogicalType::UBIGINT};
	names = {"path", "row_id_start", "row_id_end", "partition_id"};

	auto result = make_uniq<SplitBatchesBindData>();
	result->input_table_types = input.input_table_types;
	result->input_table_names = input.input_table_names;
	result->target_batch_size = batch_size;
	
	return std::move(result);
}

static unique_ptr<GlobalTableFunctionState> SplitBatchesInit(ClientContext &context, TableFunctionInitInput &input) {
	return make_uniq<SplitBatchesGlobalState>();
}

// Helper function to output a complete partition
static idx_t OutputPartition(SplitBatchesGlobalState &global_state, DataChunk &output, idx_t &output_count) {
	for (auto &row : global_state.current_partition_rows) {
		if (output_count < STANDARD_VECTOR_SIZE) {
			for (idx_t c = 0; c < row.size(); c++) {
				output.SetValue(c, output_count, row[c]);
			}
			output_count++;
		}
	}
	
	// Clear the current partition and start a new one
	global_state.current_partition_rows.clear();
	global_state.current_batch_size = 0;
	global_state.partition_id_counter++;
	
	return output_count;
}

// Cross-file merging in_out_function implementation
static OperatorResultType SplitBatchesInOutFunction(ExecutionContext &context, TableFunctionInput &data_p, 
                                                     DataChunk &input, DataChunk &output) {
	auto &bind_data = data_p.bind_data->Cast<SplitBatchesBindData>();
	auto &global_state = data_p.global_state->Cast<SplitBatchesGlobalState>();
	
	idx_t output_count = 0;
	uint64_t target_batch_size = bind_data.target_batch_size;
	
	// Process each input row
	for (idx_t row_idx = 0; row_idx < input.size() && output_count < STANDARD_VECTOR_SIZE; row_idx++) {
		string path = input.GetValue(0, row_idx).GetValue<string>();
		uint64_t row_start = input.GetValue(1, row_idx).GetValue<uint64_t>();
		uint64_t row_end = input.GetValue(2, row_idx).GetValue<uint64_t>();
		
		if (row_start >= row_end) {
			continue; // Skip empty ranges
		}
		
		uint64_t rows_in_file = row_end - row_start;
		uint64_t current_start = row_start;
		
		// Process this file's rows, potentially across multiple partitions
		while (current_start < row_end && output_count < STANDARD_VECTOR_SIZE) {
			uint64_t remaining_in_partition = target_batch_size - global_state.current_batch_size;
			uint64_t remaining_in_file = row_end - current_start;
			
			// Take the minimum of remaining space in partition and remaining rows in file
			uint64_t rows_to_take = std::min(remaining_in_partition, remaining_in_file);
			uint64_t current_end = current_start + rows_to_take;
			
			// Add this segment to current partition
			vector<Value> segment = {
				Value(path),
				Value::UBIGINT(current_start),
				Value::UBIGINT(current_end),
				Value::UBIGINT(global_state.partition_id_counter)
			};
			global_state.current_partition_rows.push_back(segment);
			global_state.current_batch_size += rows_to_take;
			
			current_start = current_end;
			
			// If partition is full, output it
			if (global_state.current_batch_size >= target_batch_size) {
				OutputPartition(global_state, output, output_count);
				
				// If output buffer is full, break
				if (output_count >= STANDARD_VECTOR_SIZE) {
					break;
				}
			}
		}
	}
	
	output.SetCardinality(output_count);
	
	// Always return NEED_MORE_INPUT to continue processing
	return OperatorResultType::NEED_MORE_INPUT;
}

// Finalize function to output any remaining partial partition
static OperatorFinalizeResultType SplitBatchesFinalize(ExecutionContext &context, TableFunctionInput &data_p,
                                                       DataChunk &output) {
	auto &global_state = data_p.global_state->Cast<SplitBatchesGlobalState>();
	
	idx_t output_count = 0;
	
	// Output any remaining partial partition
	if (!global_state.current_partition_rows.empty()) {
		OutputPartition(global_state, output, output_count);
	}
	
	output.SetCardinality(output_count);
	
	if (output_count > 0) {
		return OperatorFinalizeResultType::HAVE_MORE_OUTPUT;
	} else {
		return OperatorFinalizeResultType::FINISHED;
	}
}

DuckLakeSplitBatchesFunction::DuckLakeSplitBatchesFunction()
    : TableFunction("split_batches", {LogicalType::TABLE}, nullptr, SplitBatchesBind, 
                   SplitBatchesInit) {
	in_out_function = SplitBatchesInOutFunction;
	in_out_function_final = SplitBatchesFinalize;
	
	// Add named parameter for batch_size
	named_parameters["batch_size"] = LogicalType::UBIGINT;
}

} // namespace duckdb