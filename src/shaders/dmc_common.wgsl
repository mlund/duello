// Dynamic MC helpers shared by the sweep kernel and its tests.

// Philox4x32-10: Salmon et al., SC'11, §4.3 (see dmc/philox.rs for the quote).
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

/// (mulhi, mullo) of a 32×32-bit product. WGSL has no 64-bit integers, so
/// the high word is assembled from 16-bit partial products.
fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let mid = ((a0 * b0) >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let hi = a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(hi, a * b);
}

fn philox_round(x: vec4<u32>, k: vec2<u32>) -> vec4<u32> {
    let p0 = mulhilo(PHILOX_M0, x.x);
    let p1 = mulhilo(PHILOX_M1, x.z);
    return vec4<u32>(p1.x ^ x.y ^ k.x, p1.y, p0.x ^ x.w ^ k.y, p0.y);
}

/// Four random words from (counter, key); pure, so draws don't depend on
/// dispatch chunking or thread order.
fn philox4x32(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
    var x = counter;
    var k = key;
    for (var r = 0u; r < 10u; r++) {
        x = philox_round(x, k);
        k += vec2<u32>(PHILOX_W0, PHILOX_W1);
    }
    return x;
}

const TAU: f32 = 6.283185307179586;

/// A Philox word as a uniform in (0, 1): top 23 bits plus a half, exact in
/// f32 and never 0 or 1 (Box–Muller takes the log of it).
fn open_unit(x: u32) -> f32 {
    return (f32(x >> 9u) + 0.5) * (1.0 / 8388608.0);
}

/// Two N(0, 1) deviates from two words (Box & Muller 1958, Eq. 1; see
/// dmc/philox.rs for the quote).
fn box_muller(a: u32, b: u32) -> vec2<f32> {
    let r = sqrt(-2.0 * log(open_unit(a)));
    let t = TAU * open_unit(b);
    return vec2<f32>(r * cos(t), r * sin(t));
}

/// Four N(0, 1) deviates from one Philox output.
fn gaussian4(x: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(box_muller(x.x, x.y), box_muller(x.z, x.w));
}

/// A position folded into [0, L) and how many box lengths it moved.
struct Wrapped {
    position: vec3<f32>,
    shift: vec3<i32>,
}

/// Fold `x` into [0, L). Computed together, so position and image count
/// can't disagree. f32 rounding can land exactly on L (e.g. −1e-7 + 100) or
/// just below 0; both are pulled back inside without changing the image.
fn wrap(x: vec3<f32>, box_length: f32) -> Wrapped {
    var n = floor(x / box_length);
    var w = x - box_length * n;
    let negative = w < vec3<f32>(0.0);
    w = select(w, w + box_length, negative);
    n = select(n, n - 1.0, negative);
    let below_l = bitcast<f32>(bitcast<u32>(box_length) - 1u);
    w = select(w, vec3<f32>(below_l), w >= vec3<f32>(box_length));
    return Wrapped(w, vec3<i32>(n));
}

/// exp(ω)·q: turn `q` by the lab-frame rotation vector ω. Renormalised so
/// many small turns don't drift off the unit sphere.
fn rotate(q: vec4<f32>, omega: vec3<f32>) -> vec4<f32> {
    let theta = length(omega);
    // sin(θ/2)/θ, by its series where the quotient would lose precision.
    let s = select(sin(0.5 * theta) / theta, 0.5 - theta * theta / 48.0, theta < 1e-4);
    // icotable's Hamilton product, so both share one quaternion convention.
    return normalize(icotable_qmul(vec4<f32>(s * omega, cos(0.5 * theta)), q));
}

/// −ln U for U uniform on (0, 1], as an Exp(1) threshold for Metropolis. One
/// word gives U to 2⁻²³; when its top bits are all zero (U < 2⁻²³) the next
/// word refines U within that bucket, adding 23 ln 2 each time, so moves up
/// to ≈ 80 kT stay possible instead of stopping at 16.6 kT.
fn exponential(first: u32, more: vec4<u32>) -> f32 {
    let words = array<u32, 5>(first, more.x, more.y, more.z, more.w);
    var e = 0.0;
    for (var k = 0u; k < 4u; k++) {
        if (words[k] >> 9u) != 0u { return e - log(open_unit(words[k])); }
        e += 23.0 * 0.6931471805599453;
    }
    return e - log(open_unit(words[4]));
}
