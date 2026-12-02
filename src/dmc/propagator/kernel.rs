//! WGSL source of the dynamic MC kernel, assembled from its parts.

use super::budget::{COUNTER_WORDS, WORKGROUP_SIZE};
use crate::backend::gpu_context::Binding;
use std::fmt::Write;

/// Random numbers, moves and wrapping, shared with the tests' probes.
fn common() -> &'static str {
    include_str!("../../shaders/dmc_common.wgsl")
}

/// Uniform parameters, matching [`Params`] field for field.
const PARAMS: &str = "
struct Params {
    box_length: f32,
    beta: f32,
    translation_sigma: f32,
    rotation_sigma: f32,
    n_bodies: u32,
    sweep_start: u32,
    moves: u32,
    seed_lo: u32,
    seed_hi: u32,
    chunk_words: u32,
    sweep_start_hi: u32,
    body_start: u32,
    pad1: u32, pad2: u32, pad3: u32, pad4: u32,
}
";

/// The kernel's uniforms; 64 bytes, as `budget` counts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Params {
    pub box_length: f32,
    pub beta: f32,
    pub translation_sigma: f32,
    pub rotation_sigma: f32,
    pub n_bodies: u32,
    pub sweep_start: u32,
    /// Moves this dispatch makes, from body `body_start` of sweep
    /// `sweep_start`; the audit reads them as rows.
    pub moves: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub chunk_words: u32,
    pub sweep_start_hi: u32,
    pub body_start: u32,
    pub pad: [u32; 4],
}

/// Where trial moves come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Philox draws: production.
    Sampling,
    /// Moves read from a script and each move's outcome traced, so tests can
    /// replay it on the CPU through the same kernel code.
    #[cfg(test)]
    Scripted,
}

const SAMPLING: &str = "
fn trial_move(sweep: vec2<u32>, i: u32, copy: u32) -> Move { return random_move(sweep, i, copy); }
fn record(sweep: vec2<u32>, i: u32, du: f32, f: u32, ok: bool) {}
";

#[cfg(test)]
const SCRIPTED: &str = "
fn trial_move(sweep: vec2<u32>, i: u32, copy: u32) -> Move {
    let at = 2u * (sweep.x * params.n_bodies + i);
    return Move(script[at].xyz, script[at + 1u].xyz, -log(script[at].w));
}
fn record(sweep: vec2<u32>, i: u32, du: f32, f: u32, ok: bool) {
    let at = 4u * (sweep.x * params.n_bodies + i);
    trace[at] = bitcast<u32>(du);
    trace[at + 1u] = f;
    trace[at + 2u] = select(0u, 1u, ok);
}
";

/// One binding: its WGSL name and type, and how it is bound.
struct Slot {
    name: String,
    ty: &'static str,
    kind: Binding,
}

/// Every binding in order: the table's words and energy chunks, the state a
/// frame reads back, the uniforms, then a scripted run's script and trace.
/// Both the WGSL declarations and the pipeline layout come from this list.
fn slots(chunks: u32, pair_cache: bool, mode: Mode) -> Vec<Slot> {
    let slot = |name: String, ty, kind| Slot { name, ty, kind };
    let mut s = vec![slot("words".into(), "array<u32>", Binding::Read)];
    s.extend((0..chunks).map(|c| slot(format!("energies_{c}"), "array<u32>", Binding::Read)));
    s.extend([
        slot("poses".into(), "array<vec4<f32>>", Binding::ReadWrite),
        slot("images".into(), "array<i32>", Binding::ReadWrite),
        slot("counters".into(), "array<u32>", Binding::ReadWrite),
    ]);
    if pair_cache {
        s.push(slot("pair_cache".into(), "array<f32>", Binding::ReadWrite));
    }
    s.push(slot("params".into(), "Params", Binding::Uniform));
    match mode {
        Mode::Sampling => {}
        #[cfg(test)]
        Mode::Scripted => s.extend([
            slot("script".into(), "array<vec4<f32>>", Binding::Read),
            slot("trace".into(), "array<u32>", Binding::ReadWrite),
        ]),
    }
    s
}

/// Where moves come from, and what a scripted run traces.
fn mode_functions(mode: Mode) -> &'static str {
    match mode {
        Mode::Sampling => SAMPLING,
        #[cfg(test)]
        Mode::Scripted => SCRIPTED,
    }
}

/// Which entry point a pipeline runs; both share bindings and functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Entry {
    /// Sweeps of trial moves.
    Sweep,
    /// Counts each copy's overlapping pairs into its `AUDIT_SLOT` counter.
    Audit,
}

/// Counter word, after the three 64-bit tallies, that the audit writes.
pub(super) const AUDIT_SLOT: usize = 6;
/// First counter word of the accepted squared steps: translation as a
/// 64-bit count here, rotation in the two words after.
pub(super) const STEP_SLOT: usize = 8;
/// Fixed-point units per σ² in the step tallies: exact sums of 64 bits,
/// where f32 would stop adding small steps to a long run's total.
pub(super) const STEP_SCALE: f64 = 65_536.0;

/// The kernel for a table whose energies span `chunks` bindings, reading
/// current pair energies from the cache when `pair_cache`.
pub(super) fn source(chunks: u32, pair_cache: bool, mode: Mode, entry: Entry) -> String {
    let mut out = format!(
        "const PAIR_CACHE: bool = {pair_cache};\n\
         const LANES: u32 = {WORKGROUP_SIZE}u;\nconst AUDIT_SLOT: u32 = {AUDIT_SLOT}u;\n\
         const COUNTER_WORDS: u32 = {COUNTER_WORDS}u;\nconst STEP_SLOT: u32 = {STEP_SLOT}u;\n\
         const STEP_SCALE: f32 = {STEP_SCALE:?};\n{PARAMS}"
    );
    if !pair_cache {
        // Never touched (PAIR_CACHE guards every use), but must resolve;
        // private, so it costs no binding.
        out += "var<private> pair_cache: array<f32, 1>;\n";
    }
    for (i, slot) in slots(chunks, pair_cache, mode).iter().enumerate() {
        let space = match slot.kind {
            Binding::Read => "var<storage, read>",
            Binding::ReadWrite => "var<storage, read_write>",
            Binding::Uniform => "var<uniform>",
        };
        let _ = writeln!(
            out,
            "@group(0) @binding({i}) {space} {}: {};",
            slot.name, slot.ty
        );
    }
    out += mode_functions(mode);
    out += "fn icotable_word(i: u32) -> u32 { return words[i]; }\n";
    out += &energy_accessor(chunks);
    out += &icotable::gpu::wgsl();
    out += common();
    out += include_str!("../../shaders/dmc.wgsl");
    out + match entry {
        Entry::Sweep => include_str!("../../shaders/dmc_sweep.wgsl"),
        Entry::Audit => include_str!("../../shaders/dmc_audit.wgsl"),
    }
}

/// Chunks are separate bindings, since one can't exceed the binding limit.
fn energy_accessor(chunks: u32) -> String {
    let last = chunks.saturating_sub(1);
    let mut out = String::from(
        "fn icotable_energy_word(i: u32) -> u32 {\n    let c = i / params.chunk_words;\n    let o = i - c * params.chunk_words;\n",
    );
    for c in 0..last {
        let _ = writeln!(out, "    if c == {c}u {{ return energies_{c}[o]; }}");
    }
    let _ = writeln!(out, "    return energies_{last}[o];\n}}");
    out
}

/// Binding kinds in the order `source` declares them.
pub(super) fn bindings(chunks: u32, pair_cache: bool, mode: Mode) -> Vec<Binding> {
    slots(chunks, pair_cache, mode)
        .into_iter()
        .map(|s| s.kind)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::gpu_context::{Batch, GpuContext};
    use crate::dmc::philox::philox4x32;
    use crate::dmc::propagator::tests::gpu;

    /// Runs `main` (WGSL over `input: array<u32>` and `out: array<u32>`,
    /// workgroups of 64) for `n` items, with the common DMC functions in
    /// scope; returns `width` words per item.
    pub(super) fn probe(
        gpu: &GpuContext,
        main: &str,
        input: &[u32],
        n: usize,
        width: usize,
    ) -> Vec<u32> {
        let source = format!(
            "@group(0) @binding(0) var<storage, read> input: array<u32>;
             @group(0) @binding(1) var<storage, read_write> out: array<u32>;
             fn icotable_word(i: u32) -> u32 {{ return 0u; }}
             fn icotable_energy_word(i: u32) -> u32 {{ return 0u; }}
             {}{}\n{main}",
            icotable::gpu::wgsl(),
            common()
        );
        let (pipeline, layout) =
            gpu.pipeline("dmc-probe", &source, &[Binding::Read, Binding::ReadWrite]);
        let input = gpu.storage("input", bytemuck::cast_slice(input));
        let output = gpu.output("out", n * width);
        let group = gpu.bind_group(&layout, &[&input, &output]);
        let workgroups = [(n as u32).div_ceil(64), 1];
        let out = gpu.dispatch_read(
            &pipeline,
            [Batch {
                group,
                workgroups,
                output,
            }],
        );
        bytemuck::cast_slice(&out).to_vec()
    }

    const PHILOX_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 4u * i >= arrayLength(&out) { return; }
            let at = 6u * i;
            let counter = vec4<u32>(input[at], input[at + 1u], input[at + 2u], input[at + 3u]);
            let x = philox4x32(counter, vec2<u32>(input[at + 4u], input[at + 5u]));
            for (var k = 0u; k < 4u; k++) { out[4u * i + k] = x[k]; }
        }
    ";

    /// WGSL has no 64-bit multiply, so its mulhi is emulated; any slip shows
    /// as a mismatch with the CPU oracle, itself checked against Random123.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn gpu_philox_matches_the_cpu() {
        use rand::{Rng, SeedableRng};
        let Some(gpu) = gpu() else { return };
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut cases: Vec<([u32; 4], [u32; 2])> =
            vec![([0; 4], [0; 2]), ([u32::MAX; 4], [u32::MAX; 2])];
        cases.extend((0..4096).map(|_| (rng.gen(), rng.gen())));
        let input: Vec<u32> = cases
            .iter()
            .flat_map(|(c, k)| c.iter().chain(k).copied())
            .collect();
        let out = probe(&gpu, PHILOX_MAIN, &input, cases.len(), 4);
        for ((counter, key), got) in cases.iter().zip(out.chunks(4)) {
            assert_eq!(
                got,
                philox4x32(*counter, *key),
                "counter {counter:08x?} key {key:08x?}"
            );
        }
    }

    const GAUSSIAN_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 4u * i >= arrayLength(&out) { return; }
            let g = gaussian4(philox4x32(vec4<u32>(i, 0u, 0u, 0u), vec2<u32>(input[0], input[1])));
            for (var k = 0u; k < 4u; k++) { out[4u * i + k] = bitcast<u32>(g[k]); }
        }
    ";

    /// The GPU's deviates follow the CPU oracle's to f32 rounding, and have
    /// N(0, 1) moments: over n = 2¹⁸ draws the mean's 3σ is 3/√n ≈ 0.0059 and
    /// the variance's 3·√(2/n) ≈ 0.0083.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn gpu_gaussians_match_the_cpu_and_are_standard_normal() {
        use crate::dmc::philox::gaussian4;
        let Some(gpu) = gpu() else { return };
        let key = [12345u32, 678];
        let n = 1usize << 16;
        let out = probe(&gpu, GAUSSIAN_MAIN, &key, n, 4);
        let got: Vec<f64> = out.iter().map(|&w| f64::from(f32::from_bits(w))).collect();
        for (i, chunk) in got.chunks(4).enumerate() {
            let expected = gaussian4(philox4x32([i as u32, 0, 0, 0], key));
            for (g, e) in chunk.iter().zip(expected) {
                assert!(
                    (g - e).abs() < 1e-5 * (1.0 + e.abs()),
                    "draw {i}: {g} vs {e}"
                );
            }
        }
        let count = got.len() as f64;
        let mean = got.iter().sum::<f64>() / count;
        let var = got.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / count;
        assert!(mean.abs() < 3.0 / count.sqrt(), "mean {mean}");
        assert!(
            (var - 1.0).abs() < 3.0 * (2.0 / count).sqrt(),
            "variance {var}"
        );
    }

    const WRAP_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 2u * i >= arrayLength(&out) { return; }
            let w = wrap(vec3<f32>(bitcast<f32>(input[2u * i]), 0.0, 0.0), bitcast<f32>(input[2u * i + 1u]));
            out[2u * i] = bitcast<u32>(w.position.x);
            out[2u * i + 1u] = bitcast<u32>(w.shift.x);
        }
    ";

    /// Wrapped position and image shift come out together, so they can't
    /// disagree. By hand, L = 100: −1e-7 rounds to 100 in f32, which must
    /// stay below L (99.99999237, the next f32 down) with the image
    /// decremented; L itself is 0 one image up.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn wrap_keeps_positions_in_the_box_and_counts_images() {
        let Some(gpu) = gpu() else { return };
        let below_l = f32::from_bits(100f32.to_bits() - 1);
        let cases: [(f32, f32, i32); 5] = [
            (-1e-7, below_l, -1),
            (100.0, 0.0, 1),
            (-30.0, 70.0, -1),
            (250.0, 50.0, 2),
            (42.0, 42.0, 0),
        ];
        let input: Vec<u32> = cases
            .iter()
            .flat_map(|c| [c.0.to_bits(), 100f32.to_bits()])
            .collect();
        let out = probe(&gpu, WRAP_MAIN, &input, cases.len(), 2);
        for ((x, position, shift), got) in cases.iter().zip(out.chunks(2)) {
            let got = (f32::from_bits(got[0]), got[1] as i32);
            assert_eq!(got, (*position, *shift), "x = {x}");
        }
    }

    const ROTATE_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 4u * i >= arrayLength(&out) { return; }
            let f = bitcast<vec4<f32>>(vec4<u32>(input[7u * i], input[7u * i + 1u], input[7u * i + 2u], input[7u * i + 3u]));
            let omega = bitcast<vec3<f32>>(vec3<u32>(input[7u * i + 4u], input[7u * i + 5u], input[7u * i + 6u]));
            let q = rotate(f, omega);
            for (var k = 0u; k < 4u; k++) { out[4u * i + k] = bitcast<u32>(q[k]); }
        }
    ";

    /// exp(ω)·q, with ω a lab-frame rotation vector, equals nalgebra's
    /// from_scaled_axis(ω)·q, including ω = 0 and tiny ω where sin(θ/2)/θ
    /// must not divide by zero; the result stays unit.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn rotation_vector_turns_the_quaternion() {
        use crate::{UnitQuaternion, Vector3};
        use rand::{Rng, SeedableRng};
        let Some(gpu) = gpu() else { return };
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let mut vec = |scale: f64| Vector3::from_fn(|_, _| rng.gen_range(-scale..scale));
        let mut cases: Vec<(UnitQuaternion, Vector3)> = vec![
            (UnitQuaternion::identity(), Vector3::zeros()),
            (
                UnitQuaternion::from_scaled_axis(vec(2.0)),
                Vector3::new(1e-9, 0.0, 0.0),
            ),
        ];
        for _ in 0..500 {
            cases.push((UnitQuaternion::from_scaled_axis(vec(3.0)), vec(0.5)));
        }
        let input: Vec<u32> = cases
            .iter()
            .flat_map(|(q, w)| {
                let q = q.quaternion();
                [q.i, q.j, q.k, q.w, w.x, w.y, w.z].map(|x| (x as f32).to_bits())
            })
            .collect();
        let out = probe(&gpu, ROTATE_MAIN, &input, cases.len(), 4);
        for ((q, w), got) in cases.iter().zip(out.chunks(4)) {
            let e = (UnitQuaternion::from_scaled_axis(*w) * q).into_inner();
            let got = got
                .iter()
                .map(|&b| f64::from(f32::from_bits(b)))
                .collect::<Vec<_>>();
            for (g, e) in got.iter().zip([e.i, e.j, e.k, e.w]) {
                assert!((g - e).abs() < 2e-6, "ω {w:?}: {got:?} vs {e}");
            }
            let norm = got.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "norm {norm}");
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use crate::dmc::propagator::budget::OTHER_STORAGE_BINDINGS;

    /// `budget` counts the bindings `source` declares.
    #[test]
    fn budget_counts_the_declared_storage_bindings() {
        for chunks in 1..4 {
            for cache in [false, true] {
                let storage = bindings(chunks, cache, Mode::Sampling)
                    .iter()
                    .filter(|b| !matches!(b, Binding::Uniform))
                    .count();
                let expected = OTHER_STORAGE_BINDINGS + chunks + u32::from(cache);
                assert_eq!(storage as u32, expected);
            }
        }
    }
}

#[cfg(test)]
mod acceptance_tests {
    use super::tests::probe;
    use crate::dmc::propagator::tests::gpu;

    const EXP_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if i >= arrayLength(&out) { return; }
            let at = 5u * i;
            let e = exponential(input[at], vec4<u32>(input[at + 1u], input[at + 2u], input[at + 3u], input[at + 4u]));
            out[i] = bitcast<u32>(e);
        }
    ";

    /// Metropolis accepts when E > ΔU with E = −ln U exponential, so no
    /// uphill move is impossible: when U's top 23 bits are all zero
    /// (probability 2⁻²³) the next word refines it, adding 23 ln 2 each time,
    /// up to five words (≈ 80 kT). Otherwise E = −ln((m + ½)·2⁻²³), m = x/2⁹.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn exponential_threshold_reaches_far_uphill() {
        let Some(gpu) = gpu() else { return };
        let ln2 = std::f64::consts::LN_2;
        let half = 1u32 << 31; // m = 2²², U = (2²² + ½)/2²³ ≈ ½
        let cases: [([u32; 5], f64); 4] = [
            (
                [half, 0, 0, 0, 0],
                -((f64::from(half >> 9) + 0.5) / 8388608.0).ln(),
            ),
            (
                [0, half, 0, 0, 0],
                23.0 * ln2 - ((f64::from(half >> 9) + 0.5) / 8388608.0).ln(),
            ),
            (
                [0, 0, 0, half, 0],
                69.0 * ln2 - ((f64::from(half >> 9) + 0.5) / 8388608.0).ln(),
            ),
            ([0; 5], 92.0 * ln2 - (0.5f64 / 8388608.0).ln()),
        ];
        let input: Vec<u32> = cases.iter().flat_map(|c| c.0).collect();
        let out = probe(&gpu, EXP_MAIN, &input, cases.len(), 1);
        for ((words, expected), got) in cases.iter().zip(out) {
            let got = f64::from(f32::from_bits(got));
            assert!(
                (got - expected).abs() < 1e-4 * expected.max(1.0),
                "{words:x?}: {got} vs {expected}"
            );
        }
    }
}
