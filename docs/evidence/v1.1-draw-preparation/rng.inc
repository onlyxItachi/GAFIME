uint64_t splitmix64_next(uint64_t* state) {
    uint64_t value = (*state += 0x9E3779B97F4A7C15ull);
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

uint64_t bounded_random(uint64_t* state, uint64_t bound) {
    return bound <= 1 ? 0 : splitmix64_next(state) % bound;
}

uint64_t mix_permutation_seed(
    uint64_t base_seed,
    uint64_t permutation_index,
    bool legacy_abi10
) {
    if (legacy_abi10) {
        // Frozen ABI 1.0 performs one SplitMix step before the Fisher-Yates
        // draws.  Keep that exact sequence in the thin adapter even though
        // ABI 1.1 established a different route-owned seed mixer.
        uint64_t state = base_seed ^
            0xA5A5A5A5ull * 0x9E3779B97F4A7C15ull ^
            permutation_index * 0xD1B54A32D192ED03ull;
        return splitmix64_next(&state);
    }
    return base_seed ^ permutation_index * 0xD1B54A32D192ED03ull ^
        0xA5A5A5A59E3779B9ull;
}
