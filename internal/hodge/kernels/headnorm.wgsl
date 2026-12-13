// Per-head RMSNorm on q or k, in place. One workgroup is one head of one token.
// x is [token][head][HD]. The same HD-long weight applies to every head.
// GEMMA multiplies by 1+w. Hodge leaves GEMMA at 0 and multiplies by w.
// A layer with no q_norm or k_norm does not dispatch this. An all-ones gain
// is still a norm: there is no unit-weight skip.

override HD: u32;
override HEADS: u32;
override EPS: f32 = 1e-5;
override GEMMA: u32 = 0u;

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;

var<workgroup> red: array<f32, 256>;

fn sum256(x: f32, tid: u32) -> f32 {
  red[tid] = x;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      red[tid] += red[tid + s];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) tid: u32) {
  let base = (wg.y * HEADS + wg.x) * HD;
  var ss = 0.0;
  for (var i = tid; i < HD; i += 256u) {
    let v = x[base + i];
    ss += v * v;
  }
  let inv = inverseSqrt(sum256(ss, tid) / f32(HD) + EPS);
  for (var i = tid; i < HD; i += 256u) {
    var g = w[i];
    if (GEMMA == 1u) {
      g = 1.0 + g;
    }
    x[base + i] = x[base + i] * inv * g;
  }
}
