#pragma once

#include <cstdint>
#include <type_traits>

namespace gafime_mi96 {

enum class JointLayout { Linear, Xor, Mix };

// Each 96-word row is three aligned groups. Only the low five bits
// change, so the same x applies on both sides of the permutation.
template <JointLayout layout>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t joint_offset(uint32_t logical_cell, uint32_t x_bin) {
    const uint32_t u = x_bin & 31u;
    if constexpr (layout == JointLayout::Mix) {
        // Both m(u) and u ^ m(u) permute 0..31. Unlike a plain XOR,
        // this spreads a diagonal and a constant y across distinct banks
        // in the 32-bank word model. y = m(u) is an adverse pattern.
        return logical_cell ^ (((u << 1u) & 31u) ^ ((u >> 4u) * 5u));
    }
    if constexpr (layout == JointLayout::Xor) {
        return logical_cell ^ u;
    }
    return logical_cell;
}

template <JointLayout layout, uint32_t bins, class Storage, class Sum, class Result>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t typed_joint_offset(uint32_t logical_cell, uint32_t x_bin) {
    if constexpr (bins == 96u && std::is_same_v<Storage, float> &&
                  std::is_same_v<Sum, double> && std::is_same_v<Result, double>) {
        return joint_offset<layout>(logical_cell, x_bin);
    }
    return logical_cell;
}

#if defined(GAFIME_LOCAL_MI96_LAYOUT)
static_assert(GAFIME_LOCAL_MI96_LAYOUT == 1 || GAFIME_LOCAL_MI96_LAYOUT == 2);
inline constexpr JointLayout local_layout =
    GAFIME_LOCAL_MI96_LAYOUT == 1 ? JointLayout::Xor : JointLayout::Mix;
#endif

}  // namespace gafime_mi96
