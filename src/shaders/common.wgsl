// Pose struct and quaternion helpers shared by the compute kernels.
// Quaternion format: (x, y, z, w) where w is scalar.

// B bead b lands at q_b·b + separation.xyz; built on the host by icotable's
// Twist, so no shader knows a pose convention.
struct PoseParams {
    r: f32,
    // Scalars: a vec3 would align to 16 and shift q_b.
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    q_b: vec4<f32>,
    separation: vec4<f32>,
}

// Rotate vector by quaternion: q * v * q^-1
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = vec3<f32>(q.x, q.y, q.z);
    let uv = cross(qv, v);
    let uuv = cross(qv, uv);
    return v + 2.0 * (q.w * uv + uuv);
}

struct RigidTransform {
    q: vec4<f32>,
    c: vec3<f32>,
}
