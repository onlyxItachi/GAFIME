//! Shared integer schedule for values and their complete-population orders.

#[inline]
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn for_each_swap(rows: usize, seed: u64, mut apply: impl FnMut(usize, usize)) {
    let mut state = seed;
    for index in (1..rows).rev() {
        let other = (splitmix64(&mut state) % (index as u64 + 1)) as usize;
        apply(index, other);
    }
}
