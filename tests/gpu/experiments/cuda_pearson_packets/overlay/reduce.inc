            // Use native default-stream ordering for the one shared maximum.
            // Report order is the caller's and the family is never shortened.
            for (uint32_t k = 0; status == GAFIME_STATUS_OK && k < active; ++k) {
                status = cuda_status(matrix->kernels->selected_metric_max(
                    scores.get() + k * total_rows, total_rows, matrix->metric_ids, 1,
                    matrix->significance_metric_max, matrix->launch_policy, nullptr));
                if (status == GAFIME_STATUS_OK) {
                    status = cuda_status(matrix->kernels->accumulate_exceedances(
                        matrix->significance_metric_max, matrix->metric_ids, 1,
                        matrix->significance_observed_values, significance->row_count,
                        matrix->significance_exceedance_counts, matrix->launch_policy, nullptr));
                }
            }
