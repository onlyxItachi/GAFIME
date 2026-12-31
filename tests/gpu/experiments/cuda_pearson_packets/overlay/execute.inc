    uint32_t completed_packets = 0, last_active = 0;
@SELECT@    if (packet.bytes) {
        // Allocation failure is reported before mutation. Both temporaries
        // remain live through the last synchronization, including on errors.
        if (matrix->covariance_modes.size() != base->chunk_count ||
            std::any_of(matrix->covariance_modes.begin(), matrix->covariance_modes.end(),
                        [](uint8_t mode) { return mode != 0; })) return GAFIME_STATUS_DEVICE_ERROR;
        PrecisionCudaTransientBuffer<Storage> bank;
        PrecisionCudaTransientBuffer<double> scores;
        status = bank.allocate(packet.targets);
        if (status != GAFIME_STATUS_OK) return status;
        status = scores.allocate(packet.scores);
        if (status != GAFIME_STATUS_OK) return status;

        auto* staging = static_cast<Storage*>(matrix->permutation_target_host);
        const auto& original = precision_target_host<Storage>(matrix);
        const uint64_t draws = base->permutations.permutation_count;
        begin_precision_target_mutation(matrix);
        for (uint64_t first = 0; first < draws; first += packet99::width) {
            const auto active = static_cast<uint32_t>(
                std::min<uint64_t>(packet99::width, draws - first));
            for (uint32_t k = 0; k < active; ++k) {
                const uint64_t seed = mix_permutation_seed(
                    base->permutations.seed, first + k, matrix->legacy_abi10);
                gafime_gpu_abi::shuffle_permutation_target(
                    staging + k * matrix->rows, original.data(), matrix->rows, seed);
            }
            status = cuda_status(cudaMemcpy(
                bank.get(), staging, static_cast<size_t>(active * matrix->rows) * sizeof(Storage),
                cudaMemcpyHostToDevice));
            if (status == GAFIME_STATUS_OK) {
                status = cuda_status(packet99::launch(
                    matrix->profile, matrix->features, bank.get(), matrix->feature_stats,
                    matrix->target_stats, matrix->combo_indices, matrix->rows, active,
                    static_cast<uint32_t>(total_rows), scores.get()));
            }
@POST@
            status = finish_eager_batch(status);
            if (status != GAFIME_STATUS_OK) break;
            ++completed_packets;
            last_active = active;
        }
    } else {
@ORIGINAL_DRAW_LOOP@
    }
    if (packet99_trace()) {
        std::fprintf(stderr, "packet99,%u,%u,%" PRIu64 ",%" PRIu64 ",%u,%" PRIu64
                     ",%u,%u,%" PRIu64 ",%d\n",
                     packet99::width, static_cast<unsigned>(matrix->profile), matrix->rows,
                     total_rows, base->permutations.permutation_count, significance->row_count,
                     completed_packets, last_active, packet.bytes, status);
@TRACE@    }
