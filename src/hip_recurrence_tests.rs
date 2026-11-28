use super::*;

struct Buffer {
    ptr: *mut c_void,
    len: usize,
}
impl Buffer {
    fn new(values: &[f32]) -> Self {
        let ptr = unsafe { abyss_hip_malloc(values.len() * 4) };
        assert!(!ptr.is_null());
        let buffer = Self {
            ptr,
            len: values.len(),
        };
        buffer.upload(values);
        buffer
    }
    fn upload(&self, values: &[f32]) {
        assert_eq!(self.len, values.len());
        assert_eq!(
            unsafe { abyss_hip_memcpy_h2d(self.ptr, values.as_ptr().cast(), values.len() * 4) },
            0
        );
    }
    fn read(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.len];
        assert_eq!(
            unsafe { abyss_hip_memcpy_d2h(out.as_mut_ptr().cast(), self.ptr, self.len * 4) },
            0
        );
        out
    }
    fn f32(&self) -> *mut f32 {
        self.ptr.cast()
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { abyss_hip_free(self.ptr) };
    }
}

#[test]
fn recurrent_heads_norm_and_state_match_reference() {
    if unsafe { abyss_hip_device_count() } <= 0 {
        return;
    }
    const D: usize = 128;
    const H: usize = 48;
    const K: usize = 16;
    const M: usize = 3;
    let qkv: Vec<f32> = (0..M * 10240)
        .map(|i| ((i as f32 * 0.013).sin() + 0.1) * if i % 10240 < 4096 { 1e-4 } else { 0.3 })
        .collect();
    let z: Vec<f32> = (0..M * H * D)
        .map(|i| (i as f32 * 0.017).cos() * 0.7)
        .collect();
    let alpha: Vec<f32> = (0..M * H).map(|i| (i as f32 * 0.09).sin()).collect();
    let beta: Vec<f32> = (0..M * H).map(|i| (i as f32 * 0.07).cos()).collect();
    let dt = vec![0.2; H];
    let a = vec![-0.7; H];
    let norm: Vec<f32> = (0..D).map(|i| 0.8 + i as f32 * 0.002).collect();
    let initial: Vec<f32> = (0..H * D * D)
        .map(|i| (i as f32 * 0.0031).sin() * 0.01)
        .collect();
    for branched in [false, true] {
        let slots = if branched { 3 } else { 1 };
        let initial = initial.repeat(slots);
        let mut state = initial.clone();
        let mut expected = vec![0.0; M * H * D];
        let eps = 1e-6f32;
        for m in 0..M {
            let base = if branched { m * H * D * D } else { 0 };
            if branched && m > 0 {
                let parent = state[..H * D * D].to_vec();
                state[base..base + H * D * D].copy_from_slice(&parent);
            }
            for h in 0..H {
                let khead = h % K;
                let q = &qkv[m * 10240 + khead * D..m * 10240 + (khead + 1) * D];
                let k = &qkv[m * 10240 + K * D + khead * D..m * 10240 + K * D + (khead + 1) * D];
                let qscale = 1.0
                    / q.iter().map(|x| x * x).sum::<f32>().max(eps * eps).sqrt()
                    / (D as f32).sqrt();
                let kscale = 1.0 / k.iter().map(|x| x * x).sum::<f32>().max(eps * eps).sqrt();
                let decay = (a[h] * (1.0 + (alpha[m * H + h] + dt[h]).exp()).ln()).exp();
                let b = 1.0 / (1.0 + (-beta[m * H + h]).exp());
                let mut o = vec![0.0; D];
                for col in 0..D {
                    let mut sk = 0.0;
                    for row in 0..D {
                        let i = base + h * D * D + row * D + col;
                        state[i] *= decay;
                        sk += state[i] * k[row] * kscale;
                    }
                    let delta = b * (qkv[m * 10240 + 2 * K * D + h * D + col] - sk);
                    for row in 0..D {
                        let i = base + h * D * D + row * D + col;
                        state[i] += k[row] * kscale * delta;
                        o[col] += state[i] * q[row] * qscale;
                    }
                }
                let scale = 1.0 / (o.iter().map(|x| x * x).sum::<f32>() / D as f32 + eps).sqrt();
                for col in 0..D {
                    let i = m * H * D + h * D + col;
                    expected[i] = o[col] * scale * norm[col] * z[i] / (1.0 + (-z[i]).exp());
                }
            }
        }
        let qkv = Buffer::new(&qkv);
        let z = Buffer::new(&z);
        let alpha = Buffer::new(&alpha);
        let beta = Buffer::new(&beta);
        let dt = Buffer::new(&dt);
        let a = Buffer::new(&a);
        let norm = Buffer::new(&norm);
        let gpu_state = Buffer::new(&initial);
        let output = Buffer::new(&vec![0.0; expected.len()]);
        let parents = Buffer::new(&[f32::from_bits(0); 3]);
        let output_slots = Buffer::new(&[f32::from_bits(0), f32::from_bits(1), f32::from_bits(2)]);
        for repeat in 0..20 {
            gpu_state.upload(&initial);
            unsafe {
                abyss_launch_gated_deltanet_tree_step(
                    qkv.f32(),
                    z.f32(),
                    alpha.f32(),
                    beta.f32(),
                    dt.f32(),
                    a.f32(),
                    norm.f32(),
                    gpu_state.f32(),
                    if branched {
                        parents.ptr.cast()
                    } else {
                        std::ptr::null()
                    },
                    if branched {
                        output_slots.ptr.cast()
                    } else {
                        std::ptr::null()
                    },
                    output.f32(),
                    M as i32,
                    eps,
                );
            }
            assert_eq!(unsafe { abyss_hip_synchronize() }, 0);
            for (label, actual, want) in [
                ("output", output.read(), &expected),
                ("state", gpu_state.read(), &state),
            ] {
                let worst = actual
                    .iter()
                    .zip(want)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                assert!(
                    actual.iter().all(|x| x.is_finite()) && worst < 2e-4,
                    "{label} branched={branched} repeat={repeat} max_abs={worst}"
                );
            }
        }
    }
}
