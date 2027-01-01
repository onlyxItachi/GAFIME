            if (fuse101) {
                if (status == GAFIME_STATUS_OK) {
                    status = cuda_status(packet101::launch(
                        scores.get(), static_cast<uint32_t>(total_rows), active,
                        static_cast<const double*>(matrix->significance_observed_values),
                        static_cast<uint32_t>(significance->row_count),
                        matrix->significance_exceedance_counts));
                }
            } else {
@ORDINARY_REDUCTION@
            }
