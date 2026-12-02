// Entry point that counts overlapping pairs in each copy's current state,
// with the same `pair` the sweeps use: a start must have none, judged on the
// f32 poses and packed table the GPU actually runs.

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
            let p = pair(pi, qi, position_of(base + j), orientation_of(base + j));
            found += p.repulsive;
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
