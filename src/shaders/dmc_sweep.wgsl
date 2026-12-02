// Entry point of the sweeps (see dmc.wgsl).

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let copy = group.x;
    let base = copy * params.n_bodies;
    // A dispatch may start and end mid-sweep (budget.rs).
    for (var k = 0u; k < params.moves; k++) {
        let m = params.body_start + k;
        let sweep = sweep_of(m / params.n_bodies);
        let i = m % params.n_bodies;
        if lane == 0u { propose(sweep, i, copy, base + i); }
        workgroupBarrier();
        let mine = lane_sum(lane, i, copy);
        partial[lane] = mine.du;
        flags[lane] = mine.flags;
        workgroupBarrier();
        // The last step is lane 0's alone, so it needs no barrier.
        for (var stride = LANES / 2u; stride > 1u; stride >>= 1u) {
            if lane < stride {
                partial[lane] += partial[lane + stride];
                flags[lane] |= flags[lane + stride];
            }
            workgroupBarrier();
        }
        if lane == 0u {
            partial[0] += partial[1];
            flags[0] |= flags[1];
            accepted = decide(sweep, i, copy);
            if accepted == 1u { commit(copy, base + i); }
        }
        // Every lane rewrites the cache entries it staged; without the
        // cache, lane 0 alone needs the verdict.
        if PAIR_CACHE {
            if workgroupUniformLoad(&accepted) == 1u { store_row(lane, i, copy); }
        }
        // Also an execution barrier: the next body sees this commit.
        storageBarrier();
    }
}
