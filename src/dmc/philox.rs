//! Philox4x32-10 on the CPU: the oracle the GPU kernel's generator is tested
//! against.
//!
//! Salmon, Moraes, Dror & Shaw, "Parallel random numbers: as easy as 1, 2,
//! 3", SC'11, doi:10.1145/2063384.2063405, §4.3, p. 7: the Philox S-box is
//! "L′ = B_k(R) = mullo(R, M), R′ = F_k(R) ⊕ L = mulhi(R, M) ⊕ k ⊕ L"; for
//! 4×W "the permutation consists of swapping the R inputs between the two
//! S-boxes"; the multipliers for Philox-4x32 are "0xCD9E8D57 and
//! 0xD2511F53", and "the N/2 keys are updated for each round according to the
//! Weyl sequence defined in Eqn 6" (p. 6: "round key_i = round key_(i−1) +
//! constant", from 0x9E3779B97F4A7C15 and 0xBB67AE8584CAA73B, whose upper 32
//! bits we use). Random123's test vectors fix the word order. Ten rounds, as
//! Random123's default, leave three beyond the seven the paper found
//! Crush-resistant.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;
const ROUNDS: usize = 10;

/// Four random words from `counter` under `key`; a pure function, so any
/// (counter, key) can be drawn in any order.
pub(super) fn philox4x32(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut x, mut k) = (counter, key);
    for _ in 0..ROUNDS {
        x = round(x, k);
        k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
    }
    x
}

fn round([x0, x1, x2, x3]: [u32; 4], [k0, k1]: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mul(M0, x0);
    let (hi1, lo1) = mul(M1, x2);
    [hi1 ^ x1 ^ k0, lo1, hi0 ^ x3 ^ k1, lo0]
}

/// A Philox word as a uniform in (0, 1): the top 23 bits plus a half, so the
/// value is exact in f32 and never 0 or 1, where Box–Muller needs the open
/// interval.
pub(super) fn uniform(x: u32) -> f64 {
    (f64::from(x >> 9) + 0.5) / f64::from(1u32 << 23)
}

/// Four N(0, 1) deviates from one Philox output: two Box–Muller pairs. Box &
/// Muller, Ann. Math. Stat. 29, 610 (1958), Eq. (1), p. 610: for U₁, U₂
/// uniform on (0, 1), "X₁ = (−2 logₑ U₁)^½ cos 2πU₂, X₂ = (−2 logₑ U₁)^½
/// sin 2πU₂" are "independent random variables from the same normal
/// distribution with mean zero, and unit variance" (p. 611).
pub(super) fn gaussian4(x: [u32; 4]) -> [f64; 4] {
    let pair = |a: u32, b: u32| {
        let r = (-2.0 * uniform(a).ln()).sqrt();
        let theta = std::f64::consts::TAU * uniform(b);
        [r * theta.cos(), r * theta.sin()]
    };
    let ([g0, g1], [g2, g3]) = (pair(x[0], x[1]), pair(x[2], x[3]));
    [g0, g1, g2, g3]
}

/// (mulhi, mullo) of a 32×32-bit product.
fn mul(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random123's `tests/kat_vectors` (the paper's test vectors, p. 10):
    /// counter, key, expected output for Philox4x32 with 10 rounds.
    #[test]
    fn matches_random123_known_answers() {
        let cases: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
            (
                [0; 4],
                [0; 2],
                [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
            ),
            (
                [u32::MAX; 4],
                [u32::MAX; 2],
                [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
            ),
            (
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0],
                [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
            ),
        ];
        for (counter, key, expected) in cases {
            assert_eq!(philox4x32(counter, key), expected, "counter {counter:08x?}");
        }
    }
}
