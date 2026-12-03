//! What the dynamic MC pipeline would allocate on the GPU, checked against
//! the adapter's limits before anything is allocated.

use crate::dmc::DynamicsError;
use icotable::gpu::Precision;

// Dispatches stay within GPU watchdogs (about 2 s on Windows, a few in
// browsers) on GPUs several times slower than the one timed. On an Apple
// M4 (10 cores, lysozyme table, dmc_benchmark) a move costs about
// 45 µs + 0.1 µs per body, mostly barriers, until about 48 copies fill the
// GPU; past that, all copies together run some 1.1e8 (N = 200) to 1.8e8
// (N = 400) pair lookups per second. Under the bounds below a dispatch
// took at most about 0.1 s there.

/// Moves of one copy per dispatch: the per-move barriers set its time
/// when bodies are few.
pub(super) const MAX_MOVES_PER_COPY: u64 = 1 << 10;
/// Moves of all copies together per dispatch: their barriers cost time even
/// when bodies are too few to bound the pairs.
pub(super) const MAX_MOVES_PER_DISPATCH: u64 = 1 << 16;
/// Pair evaluations one copy may make per dispatch, for many bodies.
pub(super) const MAX_PAIRS_PER_COPY: u64 = 1 << 20;
/// Pair evaluations of all copies together per dispatch: copies run side by
/// side, but a GPU holds only so many workgroups at once.
pub(super) const MAX_PAIRS_PER_DISPATCH: u64 = 1 << 23;

/// `sweeps` × `n_bodies` moves as dispatches of (first move, moves), each
/// within the bounds above; a dispatch may stop mid-sweep. Draws are
/// indexed by (sweep, body), so the split doesn't change the trajectory.
/// `budget` has refused runs where one move per copy breaks a bound.
pub(super) fn dispatch_plan(
    sweeps: u32,
    n_bodies: usize,
    copies: usize,
) -> impl Iterator<Item = (u64, u32)> {
    let n = n_bodies.max(1) as u64;
    split(u64::from(sweeps) * n, moves_per_dispatch(n_bodies, copies))
}

/// Moves of every copy one dispatch may hold under the bounds above.
pub(super) fn moves_per_dispatch(n_bodies: usize, copies: usize) -> u64 {
    let n = n_bodies.max(1) as u64;
    let copies = copies.max(1) as u64;
    (MAX_PAIRS_PER_COPY / n)
        .min(MAX_PAIRS_PER_DISPATCH / (n * copies))
        .min(MAX_MOVES_PER_COPY)
        .min(MAX_MOVES_PER_DISPATCH / copies)
}

/// `total` moves in dispatches of `per` (at least one).
pub(super) fn split(total: u64, per: u64) -> impl Iterator<Item = (u64, u32)> {
    let per = per.clamp(1, u64::from(u32::MAX));
    (0..total.div_ceil(per)).map(move |k| {
        let first = k * per;
        (first, (total - first).min(per) as u32)
    })
}

/// Frames whose readback may be in flight at once; each holds a staging copy.
pub(in crate::dmc) const MAX_PENDING_READBACKS: usize = 2;
/// The kernel's uniform parameters.
pub(super) const PARAMS_BYTES: u64 = std::mem::size_of::<super::kernel::Params>() as u64;
/// Threads per copy's workgroup.
pub(super) const WORKGROUP_SIZE: u32 = 128;
/// Per-lane partial sums and flags, plus six trial variables (dmc.wgsl's
/// workgroup variables). vec3 aligns to 16 bytes, and a backend may pad
/// each scalar too, so each trial variable counts as 16.
const WORKGROUP_STORAGE_BYTES: u32 = 2 * WORKGROUP_SIZE * 4 + 6 * 16;
/// Bindings besides the energy chunks and the optional pair cache: words,
/// poses, images, counters.
pub(super) const OTHER_STORAGE_BINDINGS: u32 = 4;
/// Per body: position and quaternion as two vec4<f32>.
pub(super) const POSE_BYTES: usize = 32;
/// Per body: three i32 image counts.
pub(super) const IMAGE_BYTES: usize = 12;
/// Per copy: accepted, attempted and old-pose overlaps as 64-bit counts
/// (two u32 each; 200 bodies overflow 32 bits in 2·10⁷ sweeps), the audit
/// word, padding, then the accepted squared steps (translation, rotation)
/// as 64-bit fixed point.
pub(super) const COUNTER_WORDS: usize = 12;
const COUNTER_BYTES: u64 = 4 * COUNTER_WORDS as u64;

/// A table's size in u32 words, as `GpuTable` packs it at f32.
#[derive(Clone, Copy, Debug)]
pub(super) struct TableSize {
    pub words: u64,
    pub energies_f32: u64,
}

/// Where everything goes; every byte count is what gets allocated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Layout {
    pub precision: Precision,
    /// Energy buffers, each one binding.
    pub energy_chunks: u32,
    /// u32 words per energy chunk (the last may be shorter).
    pub chunk_words: u64,
    pub storage_bindings: u32,
    pub table_bytes: u64,
    pub poses_bytes: u64,
    pub images_bytes: u64,
    pub counters_bytes: u64,
    /// Current pair energies, or 0 when the cache doesn't fit one binding
    /// and moves look both poses up.
    pub pair_cache_bytes: u64,
    pub staging_bytes: u64,
    pub total_bytes: u64,
}

/// The pipeline for `n_bodies` × `copies` with `table`, in f16 when asked or
/// when f32 can't fit; otherwise which limit it breaks. The pair cache is
/// only a speedup, so it takes what the table leaves: added when allowed, a
/// binding is spare and it fits one, never at the table's expense.
pub(super) fn budget(
    table: TableSize,
    n_bodies: usize,
    copies: usize,
    limits: &wgpu::Limits,
    half: bool,
    pair_cache: bool,
) -> Result<Layout, DynamicsError> {
    check_dispatch(n_bodies, copies, limits)?;
    let binding = binding_limit(limits);
    fits("table", 4 * table.words, binding)?;
    let state = (n_bodies * copies) as u64;
    let poses_bytes = fits("poses", POSE_BYTES as u64 * state, binding)?;
    let images_bytes = fits("images", IMAGE_BYTES as u64 * state, binding)?;
    let counters_bytes = fits("counters", COUNTER_BYTES * copies as u64, binding)?;
    let readback = poses_bytes + images_bytes + counters_bytes;
    fits("readback", readback, limits.max_buffer_size)?;
    let chunk_words = binding / 4;
    let (precision, energy_chunks) = energy_layout(table, chunk_words, limits, half)?;
    let storage_bindings = OTHER_STORAGE_BINDINGS + energy_chunks;
    let cache = pair_cache_bytes(n_bodies, copies);
    let spare = storage_bindings < limits.max_storage_buffers_per_shader_stage;
    let pair_cache_bytes = if pair_cache && spare && cache <= binding {
        cache
    } else {
        0
    };
    let energy_words = match precision {
        Precision::F32 => table.energies_f32,
        Precision::F16 => table.energies_f32.div_ceil(2),
    };
    let table_bytes = 4 * (table.words + energy_words);
    let staging_bytes = MAX_PENDING_READBACKS as u64 * readback;
    Ok(Layout {
        precision,
        energy_chunks,
        chunk_words,
        storage_bindings: storage_bindings + u32::from(pair_cache_bytes > 0),
        table_bytes,
        poses_bytes,
        images_bytes,
        counters_bytes,
        pair_cache_bytes,
        staging_bytes,
        total_bytes: table_bytes + readback + pair_cache_bytes + staging_bytes + PARAMS_BYTES,
    })
}

/// f32 if its chunks fit the binding count (and f16 wasn't asked for), else f16.
fn energy_layout(
    table: TableSize,
    chunk_words: u64,
    limits: &wgpu::Limits,
    half: bool,
) -> Result<(Precision, u32), DynamicsError> {
    let allowed = limits.max_storage_buffers_per_shader_stage;
    let chunks = |words: u64| words.div_ceil(chunk_words).max(1) as u32;
    let f32_chunks = chunks(table.energies_f32);
    if !half && OTHER_STORAGE_BINDINGS + f32_chunks <= allowed {
        return Ok((Precision::F32, f32_chunks));
    }
    let f16_chunks = chunks(table.energies_f32.div_ceil(2));
    let needed = OTHER_STORAGE_BINDINGS + f16_chunks;
    if needed <= allowed {
        Ok((Precision::F16, f16_chunks))
    } else {
        Err(over("storage bindings", needed.into(), allowed.into()))
    }
}

fn check_dispatch(
    n_bodies: usize,
    copies: usize,
    limits: &wgpu::Limits,
) -> Result<(), DynamicsError> {
    let allowed = u64::from(limits.max_compute_workgroups_per_dimension);
    fits("copies", copies as u64, allowed)?;
    fits(
        "one move in every copy",
        copies as u64,
        MAX_MOVES_PER_DISPATCH,
    )?;
    let move_pairs = n_bodies as u64;
    fits("pairs of one move", move_pairs, MAX_PAIRS_PER_COPY)?;
    let all = move_pairs * copies as u64;
    fits(
        "pairs of one move in every copy",
        all,
        MAX_PAIRS_PER_DISPATCH,
    )?;
    let allowed = u64::from(limits.max_compute_workgroup_storage_size);
    fits("workgroup memory", WORKGROUP_STORAGE_BYTES.into(), allowed)?;
    Ok(())
}

/// Per copy, an f32 per ordered pair plus a staging row (dmc.wgsl).
pub(super) fn pair_cache_bytes(n_bodies: usize, copies: usize) -> u64 {
    let n = n_bodies as u64;
    4 * n * (n + 1) * copies as u64
}

/// Largest single binding, whole u32 words.
fn binding_limit(limits: &wgpu::Limits) -> u64 {
    let binding = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    binding / 4 * 4
}

fn fits(what: &str, needed: u64, allowed: u64) -> Result<u64, DynamicsError> {
    if needed <= allowed {
        Ok(needed)
    } else {
        Err(over(what, needed, allowed))
    }
}

fn over(what: &str, needed: u64, allowed: u64) -> DynamicsError {
    DynamicsError::Budget {
        needed,
        allowed,
        what: what.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icotable::gpu::Precision;

    const MIB: u64 = 1 << 20;

    fn webgpu_defaults() -> wgpu::Limits {
        wgpu::Limits::default()
    }

    fn one_gib() -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 30,
            max_buffer_size: 1 << 30,
            ..wgpu::Limits::default()
        }
    }

    /// 1000 table words and 50 M f32 energies (200 MB): two 128 MiB chunks
    /// under WebGPU's defaults, one under 1 GiB; bindings are words + chunks
    /// + poses + images + counters + pair cache.
    #[test]
    fn energies_split_into_binding_sized_chunks() {
        let table = TableSize {
            words: 1000,
            energies_f32: 50_000_000,
        };
        let layout = budget(table, 200, 24, &webgpu_defaults(), false, true).unwrap();
        assert_eq!(layout.precision, Precision::F32);
        assert_eq!(layout.energy_chunks, 2); // ⌈200e6 / 134_217_728⌉
        assert_eq!(layout.storage_bindings, 7);
        assert_eq!(layout.poses_bytes, 32 * 200 * 24);
        assert_eq!(layout.images_bytes, 12 * 200 * 24);
        assert_eq!(layout.counters_bytes, 48 * 24);
        assert_eq!(layout.table_bytes, 4 * 1000 + 200_000_000);
        let readback = layout.poses_bytes + layout.images_bytes + layout.counters_bytes;
        assert_eq!(
            layout.staging_bytes,
            MAX_PENDING_READBACKS as u64 * readback
        );
        assert_eq!(layout.pair_cache_bytes, 4 * 200 * 201 * 24);
        let total = layout.table_bytes
            + readback
            + layout.pair_cache_bytes
            + layout.staging_bytes
            + PARAMS_BYTES;
        assert_eq!(layout.total_bytes, total);
        let roomy = budget(table, 200, 24, &one_gib(), false, true).unwrap();
        assert_eq!((roomy.precision, roomy.energy_chunks), (Precision::F32, 1));
    }

    /// The cache is N² per copy: left out when not asked for or when it
    /// outgrows one binding, so the run still fits; never counted when out.
    #[test]
    fn pair_cache_left_out_when_off_or_oversize() {
        let table = TableSize {
            words: 1000,
            energies_f32: 1000,
        };
        let on = budget(table, 200, 24, &webgpu_defaults(), false, true).unwrap();
        let off = budget(table, 200, 24, &webgpu_defaults(), false, false).unwrap();
        assert_eq!(on.pair_cache_bytes, pair_cache_bytes(200, 24));
        assert_eq!(off.pair_cache_bytes, 0);
        assert_eq!(on.total_bytes - off.total_bytes, on.pair_cache_bytes);
        // 4 · 2000 · 2001 · 10 B = 160 MB > 128 MiB: poses fit, the cache doesn't.
        let big = budget(table, 2000, 10, &webgpu_defaults(), false, true).unwrap();
        assert_eq!(big.pair_cache_bytes, 0);
        let edge = webgpu_defaults().max_storage_buffer_binding_size;
        let n = 100;
        let copies = (edge / pair_cache_bytes(n, 1)) as usize;
        let fits = budget(table, n, copies, &webgpu_defaults(), false, true).unwrap();
        assert_eq!(fits.pair_cache_bytes, pair_cache_bytes(n, copies));
        let over = budget(table, n, copies + 1, &webgpu_defaults(), false, true).unwrap();
        assert_eq!(over.pair_cache_bytes, 0);
    }

    /// The cache never costs the table a binding: with exactly enough for
    /// the f32 chunks, the table stays f32 and the cache is left out; one
    /// more binding and it comes back.
    #[test]
    fn pair_cache_takes_only_a_spare_binding() {
        let table = TableSize {
            words: 1000,
            energies_f32: 50_000_000,
        };
        let tight = wgpu::Limits {
            max_storage_buffers_per_shader_stage: OTHER_STORAGE_BINDINGS + 2,
            ..webgpu_defaults()
        };
        let layout = budget(table, 200, 24, &tight, false, true).unwrap();
        assert_eq!(
            (layout.precision, layout.energy_chunks),
            (Precision::F32, 2)
        );
        assert_eq!(layout.pair_cache_bytes, 0);
        assert_eq!(layout.storage_bindings, OTHER_STORAGE_BINDINGS + 2);
        let roomier = wgpu::Limits {
            max_storage_buffers_per_shader_stage: OTHER_STORAGE_BINDINGS + 3,
            ..webgpu_defaults()
        };
        let layout = budget(table, 200, 24, &roomier, false, true).unwrap();
        assert_eq!(layout.precision, Precision::F32);
        assert_eq!(layout.pair_cache_bytes, pair_cache_bytes(200, 24));
        assert_eq!(layout.storage_bindings, OTHER_STORAGE_BINDINGS + 3);
    }

    /// Every move once, in order, and no dispatch makes one copy evaluate
    /// more than `MAX_PAIRS_PER_COPY` pairs or all copies together more than
    /// `MAX_PAIRS_PER_DISPATCH`, nor more than `MAX_MOVES_PER_COPY` moves
    /// per copy or `MAX_MOVES_PER_DISPATCH` in all: 4000 bodies split a
    /// sweep, many copies shorten the dispatch, and few bodies or 65 535
    /// one-body copies still get short dispatches.
    #[test]
    fn dispatches_bound_the_work_per_copy_and_in_all() {
        let cases = [
            (1000, 64, 1),
            (7, 4000, 1),
            (3, 4000, 200),
            (50, 300, 5000),
            (1, 1, 1),
            (0, 10, 3),
            (400, 50, 1),
            (3, 1, 65_535),
        ];
        for (sweeps, n, copies) in cases {
            let plan: Vec<(u64, u32)> = dispatch_plan(sweeps, n, copies).collect();
            let mut next = 0;
            for &(first, moves) in &plan {
                assert_eq!(first, next, "{plan:?}");
                let pairs = u64::from(moves) * n as u64;
                assert!(moves >= 1 && pairs <= MAX_PAIRS_PER_COPY, "{plan:?}");
                assert!(pairs * copies as u64 <= MAX_PAIRS_PER_DISPATCH, "{plan:?}");
                assert!(u64::from(moves) <= MAX_MOVES_PER_COPY, "{plan:?}");
                let all = u64::from(moves) * copies as u64;
                assert!(all <= MAX_MOVES_PER_DISPATCH, "{plan:?}");
                next += u64::from(moves);
            }
            assert_eq!(next, u64::from(sweeps) * n as u64);
        }
        assert!(
            dispatch_plan(7, 4000, 1).count() > 7,
            "a sweep of 4000 is split"
        );
    }

    /// When one move in every copy already exceeds a dispatch's work, no
    /// plan can bound it: refuse the run.
    #[test]
    fn copies_too_many_for_one_move_per_dispatch_are_refused() {
        let table = TableSize {
            words: 1000,
            energies_f32: 1000,
        };
        let n = 4000;
        let copies = (MAX_PAIRS_PER_DISPATCH / n as u64 + 1) as usize;
        // Room for every pose, so only the work bound can refuse.
        let roomy = wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 34,
            max_buffer_size: 1 << 34,
            ..wgpu::Limits::default()
        };
        let err = budget(table, n, copies, &roomy, false, true).err();
        assert!(
            matches!(&err, Some(DynamicsError::Budget { what, .. }) if what.contains("move")),
            "{err:?}"
        );
        assert!(budget(table, n, copies - 1, &roomy, false, true).is_ok());
    }

    /// 200 MB of f32 energies halve to 100 MB in f16: one chunk.
    #[test]
    fn half_precision_on_request() {
        let table = TableSize {
            words: 1000,
            energies_f32: 50_000_000,
        };
        let layout = budget(table, 200, 24, &webgpu_defaults(), true, true).unwrap();
        assert_eq!(
            (layout.precision, layout.energy_chunks),
            (Precision::F16, 1)
        );
        assert_eq!(layout.table_bytes, 4 * 1000 + 100_000_000);
    }

    /// 1.2 GB of f32 energies need 9 chunks, 5 in f16: 9 bindings at best,
    /// one over WebGPU's 8.
    #[test]
    fn too_many_chunks_is_a_binding_budget_error() {
        let table = TableSize {
            words: 1000,
            energies_f32: 300_000_000,
        };
        let err = budget(table, 200, 24, &webgpu_defaults(), false, true).unwrap_err();
        assert!(
            matches!(&err, DynamicsError::Budget { what, .. } if what == "storage bindings"),
            "{err:?}"
        );
    }

    /// A large table falls back to f16 when f32 can't fit.
    #[test]
    fn falls_back_to_half_precision() {
        // 150 M words: 600 MB f32 (5 chunks, 9 bindings), 300 MB f16 (3, 7).
        let table = TableSize {
            words: 1000,
            energies_f32: 150_000_000,
        };
        let layout = budget(table, 200, 24, &webgpu_defaults(), false, true).unwrap();
        assert_eq!(
            (layout.precision, layout.energy_chunks),
            (Precision::F16, 3)
        );
    }

    /// 100 000 bodies × 64 copies × 32 B = 204.8 MB of poses in one binding.
    #[test]
    fn poses_over_one_binding() {
        let table = TableSize {
            words: 1000,
            energies_f32: 1000,
        };
        let err = budget(table, 100_000, 64, &webgpu_defaults(), false, true).unwrap_err();
        assert!(
            matches!(&err, DynamicsError::Budget { what, .. } if what == "poses"),
            "{err:?}"
        );
    }

    /// The word array (records, locators) can't be split.
    #[test]
    fn oversize_table_words() {
        let table = TableSize {
            words: 150 * MIB / 4 * 4,
            energies_f32: 1000,
        };
        let err = budget(table, 200, 24, &webgpu_defaults(), false, true).unwrap_err();
        assert!(
            matches!(&err, DynamicsError::Budget { what, .. } if what == "table"),
            "{err:?}"
        );
    }

    /// More copies than one dispatch dimension allows.
    #[test]
    fn too_many_copies() {
        let table = TableSize {
            words: 1000,
            energies_f32: 1000,
        };
        let err = budget(table, 2, 70_000, &webgpu_defaults(), false, true).unwrap_err();
        assert!(
            matches!(&err, DynamicsError::Budget { what, .. } if what == "copies"),
            "{err:?}"
        );
    }

    /// Past one move per copy per dispatch, even an adapter allowing more
    /// workgroups is refused.
    #[test]
    fn copies_beyond_one_move_each_are_refused() {
        let table = TableSize {
            words: 1000,
            energies_f32: 1000,
        };
        let wide = wgpu::Limits {
            max_compute_workgroups_per_dimension: u32::MAX,
            ..one_gib()
        };
        let copies = MAX_MOVES_PER_DISPATCH as usize;
        assert!(budget(table, 1, copies, &wide, false, true).is_ok());
        let err = budget(table, 1, copies + 1, &wide, false, true).unwrap_err();
        assert!(
            matches!(&err, DynamicsError::Budget { what, .. } if what.contains("move")),
            "{err:?}"
        );
    }

    /// The message names the limit, its unit and a remedy that can help.
    #[test]
    fn budget_errors_say_what_to_change() {
        let err = |what: &str, needed, allowed| {
            DynamicsError::Budget {
                needed,
                allowed,
                what: what.into(),
            }
            .to_string()
        };
        assert_eq!(
            err("poses", 2048, 1024),
            "poses: this run needs 2048 bytes, the GPU allows 1024 bytes; use fewer copies or bodies"
        );
        assert!(err("storage bindings", 9, 8).ends_with("allows 8; rescan with fewer subdivisions"));
        assert!(err("workgroup memory", 2, 1).ends_with("this GPU can't run dynamics"));
    }
}
