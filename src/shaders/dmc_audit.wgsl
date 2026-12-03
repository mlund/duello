// Entry point that counts overlapping pairs in each copy's current state,
// with the same `pair` the sweeps use: a start must have none, judged on the
// f32 poses and packed table the GPU actually runs. It also fills the
// sweeps' pair cache, since it evaluates every pair once anyway.

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let copy = group.x;
    let base = copy * params.n_bodies;
    var found = 0u;
    // Rows split across dispatches like a sweep's moves (budget.rs).
    for (var i = params.body_start; i < params.body_start + params.moves; i++) {
        let pi = position_of(base + i);
        let qi = orientation_of(base + i);
        for (var j = i + 1u + lane; j < params.n_bodies; j += LANES) {
            let p = ordered_pair(i, pi, qi, j, position_of(base + j), orientation_of(base + j));
            found += p.repulsive;
            // The sweeps read current energies from here (dmc.wgsl).
            if PAIR_CACHE {
                let n = params.n_bodies;
                pair_cache[cache_base(copy) + i * n + j] = cached(p);
                pair_cache[cache_base(copy) + j * n + i] = cached(p);
            }
        }
    }
    flags[lane] = found;
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride >>= 1u) {
        if lane < stride { flags[lane] += flags[lane + stride]; }
        workgroupBarrier();
    }
    if lane == 0u { counters[COUNTER_WORDS * copy + AUDIT_SLOT] += flags[0]; }
}
