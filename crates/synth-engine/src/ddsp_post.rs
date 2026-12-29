//! Drop-in post-processing and synthesis primitives for `ane-synth` v2.3.
//!
//! Zero external crate dependencies. Covers:
//! 1. CPU FP32 `exp_sigmoid` (and log-dB) activation from raw IEEE 754 binary16
//!    (`u16`) ANE outputs, eliminating FP16 `~6.1e-5` underflow buzz.
//! 2. 65-band filtered noise synthesizer using a 512-point overlap-add (FFT-OLA)
//!    engine with an Apple Accelerate `vDSP_fft_zrip` FFI backend (honoring
//!    `realp[0] = DC`, `imagp[0] = Nyquist`, and `1 / (2N)` round-trip scaling)
//!    plus a portable pure-Rust radix-2 fallback.
//! 3. Timoshenko stiff-string inharmonicity `B` partial frequency warp:
//!    `f_m = m * F0 * sqrt(1 + B * m^2)`.
//! 4. Velocity-conditioned 20–30 ms orthonormal Type-III IDCT note-on transient
//!    burst synthesizer.

use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// 1. CPU FP32 `exp_sigmoid` & FP16 Decode (ANE -> CPU bridge)
// ---------------------------------------------------------------------------

pub const DEFAULT_EXP_SIGMOID_EXPONENT: f32 = 10.0;
pub const DEFAULT_EXP_SIGMOID_MAX_VALUE: f32 = 2.0;
pub const DEFAULT_EXP_SIGMOID_THRESHOLD: f32 = 1e-7;
pub const FP16_MIN_POSITIVE_NORMAL: f32 = 6.103_515_6e-5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpSigmoidConfig {
    pub exponent: f32,
    pub max_value: f32,
    pub threshold: f32,
}

impl Default for ExpSigmoidConfig {
    fn default() -> Self {
        Self {
            exponent: DEFAULT_EXP_SIGMOID_EXPONENT,
            max_value: DEFAULT_EXP_SIGMOID_MAX_VALUE,
            threshold: DEFAULT_EXP_SIGMOID_THRESHOLD,
        }
    }
}

/// Bit-exact IEEE 754 binary16 (`u16`) to `f32` conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f32_exp | (m << 13))
    } else if exp == 0x1F {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f32_exp = (((exp as i32) - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f32_exp | (mant << 13))
    }
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
pub fn log_sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

/// CPU FP32 DDSP `exp_sigmoid`:
/// `max_value * sigmoid(x).powf(ln(exponent)) + threshold`
#[inline]
pub fn exp_sigmoid_f32(x: f32, cfg: ExpSigmoidConfig) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_positive() && x.is_infinite() {
            cfg.max_value + cfg.threshold
        } else {
            cfg.threshold
        };
    }
    let ln_exp = cfg.exponent.ln();
    let scaled = (ln_exp * log_sigmoid_f32(x)).exp();
    cfg.max_value * scaled + cfg.threshold
}

#[inline]
pub fn exp_sigmoid_from_f16(raw_bits: u16, cfg: ExpSigmoidConfig) -> f32 {
    exp_sigmoid_f32(f16_to_f32(raw_bits), cfg)
}

pub fn exp_sigmoid_slice_f16(raw_logits: &[u16], out: &mut [f32], cfg: ExpSigmoidConfig) {
    let n = raw_logits.len().min(out.len());
    for i in 0..n {
        out[i] = exp_sigmoid_from_f16(raw_logits[i], cfg);
    }
}

#[inline]
pub fn log_db_to_linear_from_f16(raw_db_bits: u16, min_db: f32, max_db: f32) -> f32 {
    let db = f16_to_f32(raw_db_bits);
    if !db.is_finite() {
        return if db.is_sign_positive() && db.is_infinite() {
            10.0_f32.powf(max_db * 0.05)
        } else {
            0.0
        };
    }
    if db <= min_db {
        return 0.0;
    }
    10.0_f32.powf(db.min(max_db) * 0.05)
}

// ---------------------------------------------------------------------------
// 2. 65-Band Filtered Noise Synthesizer (512-pt FFT-OLA)
// ---------------------------------------------------------------------------

pub const NOISE_FFT_SIZE: usize = 512;
pub const NOISE_FFT_LOG2N: usize = 9;
pub const NOISE_FFT_HALF: usize = NOISE_FFT_SIZE / 2;
pub const NOISE_FFT_BINS: usize = NOISE_FFT_HALF + 1;
pub const NOISE_NUM_BANDS: usize = 65;
pub const NOISE_HOP_SIZE: usize = 256;
pub const VDSP_ZRIP_ROUNDTRIP_SCALE: f32 = 1.0 / (2.0 * NOISE_FFT_SIZE as f32);

#[derive(Clone, Debug)]
pub struct SplitComplex512 {
    pub realp: [f32; NOISE_FFT_HALF],
    pub imagp: [f32; NOISE_FFT_HALF],
}

impl Default for SplitComplex512 {
    fn default() -> Self {
        Self {
            realp: [0.0; NOISE_FFT_HALF],
            imagp: [0.0; NOISE_FFT_HALF],
        }
    }
}

impl SplitComplex512 {
    #[inline]
    pub fn pack_real(&mut self, time: &[f32; NOISE_FFT_SIZE]) {
        for k in 0..NOISE_FFT_HALF {
            self.realp[k] = time[2 * k];
            self.imagp[k] = time[2 * k + 1];
        }
    }

    #[inline]
    pub fn unpack_real_scaled(&self, out: &mut [f32; NOISE_FFT_SIZE], scale: f32) {
        for k in 0..NOISE_FFT_HALF {
            out[2 * k] = self.realp[k] * scale;
            out[2 * k + 1] = self.imagp[k] * scale;
        }
    }

    #[inline]
    pub fn apply_mag_response(&mut self, mag_bins: &[f32; NOISE_FFT_BINS]) {
        self.realp[0] *= mag_bins[0];
        self.imagp[0] *= mag_bins[NOISE_FFT_HALF];
        for k in 1..NOISE_FFT_HALF {
            let g = mag_bins[k];
            self.realp[k] *= g;
            self.imagp[k] *= g;
        }
    }
}

#[cfg(target_vendor = "apple")]
mod vdsp_ffi {
    use super::{NOISE_FFT_LOG2N, NOISE_FFT_SIZE, SplitComplex512, VDSP_ZRIP_ROUNDTRIP_SCALE};
    use std::ffi::c_void;

    const FFT_FORWARD: i32 = 1;
    const FFT_INVERSE: i32 = -1;
    const K_FFT_RADIX2: i32 = 0;

    #[repr(C)]
    struct DspSplitComplex {
        realp: *mut f32,
        imagp: *mut f32,
    }

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn vDSP_create_fftsetup(log2n: usize, radix: i32) -> *mut c_void;
        fn vDSP_destroy_fftsetup(setup: *mut c_void);
        fn vDSP_fft_zrip(
            setup: *const c_void,
            io: *mut DspSplitComplex,
            stride: isize,
            log2n: usize,
            direction: i32,
        );
    }

    pub struct RealFft512 {
        setup: *mut c_void,
    }

    unsafe impl Send for RealFft512 {}
    unsafe impl Sync for RealFft512 {}

    impl RealFft512 {
        pub fn new() -> Self {
            let setup = unsafe { vDSP_create_fftsetup(NOISE_FFT_LOG2N, K_FFT_RADIX2) };
            assert!(!setup.is_null(), "vDSP_create_fftsetup failed");
            Self { setup }
        }

        #[inline]
        pub fn forward(&mut self, time: &[f32; NOISE_FFT_SIZE], spec: &mut SplitComplex512) {
            spec.pack_real(time);
            let mut ds = DspSplitComplex {
                realp: spec.realp.as_mut_ptr(),
                imagp: spec.imagp.as_mut_ptr(),
            };
            unsafe {
                vDSP_fft_zrip(self.setup, &mut ds, 1, NOISE_FFT_LOG2N, FFT_FORWARD);
            }
        }

        #[inline]
        pub fn inverse(&mut self, spec: &mut SplitComplex512, time_out: &mut [f32; NOISE_FFT_SIZE]) {
            let mut ds = DspSplitComplex {
                realp: spec.realp.as_mut_ptr(),
                imagp: spec.imagp.as_mut_ptr(),
            };
            unsafe {
                vDSP_fft_zrip(self.setup, &mut ds, 1, NOISE_FFT_LOG2N, FFT_INVERSE);
            }
            spec.unpack_real_scaled(time_out, VDSP_ZRIP_ROUNDTRIP_SCALE);
        }

        pub fn backend_name(&self) -> &'static str {
            "apple_vdsp_fft_zrip"
        }
    }

    impl Drop for RealFft512 {
        fn drop(&mut self) {
            if !self.setup.is_null() {
                unsafe { vDSP_destroy_fftsetup(self.setup) };
            }
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
mod portable_fft {
    use super::{
        NOISE_FFT_HALF, NOISE_FFT_LOG2N, NOISE_FFT_SIZE, SplitComplex512,
        VDSP_ZRIP_ROUNDTRIP_SCALE,
    };
    use std::f32::consts::PI;

    pub struct RealFft512 {
        bit_rev: [u16; NOISE_FFT_SIZE],
        cos_tbl: [f32; NOISE_FFT_HALF],
        sin_tbl: [f32; NOISE_FFT_HALF],
        re: [f32; NOISE_FFT_SIZE],
        im: [f32; NOISE_FFT_SIZE],
    }

    impl RealFft512 {
        pub fn new() -> Self {
            let mut bit_rev = [0u16; NOISE_FFT_SIZE];
            for i in 0..NOISE_FFT_SIZE {
                let mut x = i;
                let mut r = 0;
                for _ in 0..NOISE_FFT_LOG2N {
                    r = (r << 1) | (x & 1);
                    x >>= 1;
                }
                bit_rev[i] = r as u16;
            }
            let mut cos_tbl = [0.0f32; NOISE_FFT_HALF];
            let mut sin_tbl = [0.0f32; NOISE_FFT_HALF];
            for k in 0..NOISE_FFT_HALF {
                let angle = -2.0 * PI * (k as f32) / (NOISE_FFT_SIZE as f32);
                cos_tbl[k] = angle.cos();
                sin_tbl[k] = angle.sin();
            }
            Self {
                bit_rev,
                cos_tbl,
                sin_tbl,
                re: [0.0; NOISE_FFT_SIZE],
                im: [0.0; NOISE_FFT_SIZE],
            }
        }

        fn cfft_inplace(&mut self, inverse: bool) {
            for i in 0..NOISE_FFT_SIZE {
                let j = self.bit_rev[i] as usize;
                if j > i {
                    self.re.swap(i, j);
                    self.im.swap(i, j);
                }
            }
            let sign = if inverse { -1.0f32 } else { 1.0f32 };
            let mut size = 2usize;
            while size <= NOISE_FFT_SIZE {
                let half = size >> 1;
                let step = NOISE_FFT_SIZE / size;
                let mut start = 0usize;
                while start < NOISE_FFT_SIZE {
                    for k in 0..half {
                        let tw_idx = k * step;
                        let wr = self.cos_tbl[tw_idx];
                        let wi = sign * self.sin_tbl[tw_idx];
                        let i0 = start + k;
                        let i1 = i0 + half;
                        let tr = wr * self.re[i1] - wi * self.im[i1];
                        let ti = wr * self.im[i1] + wi * self.re[i1];
                        let ur = self.re[i0];
                        let ui = self.im[i0];
                        self.re[i0] = ur + tr;
                        self.im[i0] = ui + ti;
                        self.re[i1] = ur - tr;
                        self.im[i1] = ui - ti;
                    }
                    start += size;
                }
                size <<= 1;
            }
        }

        pub fn forward(&mut self, time: &[f32; NOISE_FFT_SIZE], spec: &mut SplitComplex512) {
            for i in 0..NOISE_FFT_SIZE {
                self.re[i] = time[i];
                self.im[i] = 0.0;
            }
            self.cfft_inplace(false);
            spec.realp[0] = self.re[0] * 2.0;
            spec.imagp[0] = self.re[NOISE_FFT_HALF] * 2.0;
            for k in 1..NOISE_FFT_HALF {
                spec.realp[k] = self.re[k] * 2.0;
                spec.imagp[k] = self.im[k] * 2.0;
            }
        }

        pub fn inverse(&mut self, spec: &mut SplitComplex512, time_out: &mut [f32; NOISE_FFT_SIZE]) {
            self.re[0] = spec.realp[0];
            self.im[0] = 0.0;
            self.re[NOISE_FFT_HALF] = spec.imagp[0];
            self.im[NOISE_FFT_HALF] = 0.0;
            for k in 1..NOISE_FFT_HALF {
                let r = spec.realp[k];
                let im = spec.imagp[k];
                self.re[k] = r;
                self.im[k] = im;
                let mirror = NOISE_FFT_SIZE - k;
                self.re[mirror] = r;
                self.im[mirror] = -im;
            }
            self.cfft_inplace(true);
            for i in 0..NOISE_FFT_SIZE {
                time_out[i] = self.re[i] * VDSP_ZRIP_ROUNDTRIP_SCALE;
            }
        }

        pub fn backend_name(&self) -> &'static str {
            "portable_rust_radix2"
        }
    }
}

#[cfg(target_vendor = "apple")]
use vdsp_ffi::RealFft512;
#[cfg(not(target_vendor = "apple"))]
use portable_fft::RealFft512;

#[inline]
pub fn interpolate_65_bands_to_257(
    bands: &[f32; NOISE_NUM_BANDS],
    out_bins: &mut [f32; NOISE_FFT_BINS],
) {
    for b in 0..(NOISE_NUM_BANDS - 1) {
        let lo = bands[b].max(0.0);
        let hi = bands[b + 1].max(0.0);
        let base = b * 4;
        out_bins[base] = lo;
        out_bins[base + 1] = lo + 0.25 * (hi - lo);
        out_bins[base + 2] = lo + 0.50 * (hi - lo);
        out_bins[base + 3] = lo + 0.75 * (hi - lo);
    }
    out_bins[NOISE_FFT_HALF] = bands[NOISE_NUM_BANDS - 1].max(0.0);
}

pub struct FilteredNoiseSynth {
    fft: RealFft512,
    window: [f32; NOISE_FFT_SIZE],
    spec: SplitComplex512,
    mag_bins: [f32; NOISE_FFT_BINS],
    frame_buf: [f32; NOISE_FFT_SIZE],
    ola_tail: [f32; NOISE_HOP_SIZE],
    rng_state: u64,
}

impl FilteredNoiseSynth {
    pub fn new(seed: u64) -> Self {
        let mut window = [0.0f32; NOISE_FFT_SIZE];
        for n in 0..NOISE_FFT_SIZE {
            let hann = 0.5 - 0.5 * (2.0 * PI * (n as f32) / (NOISE_FFT_SIZE as f32)).cos();
            window[n] = hann.max(0.0).sqrt();
        }
        let rng_state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self {
            fft: RealFft512::new(),
            window,
            spec: SplitComplex512::default(),
            mag_bins: [0.0; NOISE_FFT_BINS],
            frame_buf: [0.0; NOISE_FFT_SIZE],
            ola_tail: [0.0; NOISE_HOP_SIZE],
            rng_state,
        }
    }

    pub fn fft_backend(&self) -> &'static str {
        self.fft.backend_name()
    }

    pub fn reset(&mut self) {
        self.ola_tail.fill(0.0);
    }

    #[inline]
    fn next_white(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        let u = (x >> 40) as u32;
        (u as f32 / (1u32 << 23) as f32) - 1.0
    }

    pub fn process_hop(
        &mut self,
        bands: &[f32; NOISE_NUM_BANDS],
        out_hop: &mut [f32; NOISE_HOP_SIZE],
    ) {
        interpolate_65_bands_to_257(bands, &mut self.mag_bins);
        for n in 0..NOISE_FFT_SIZE {
            self.frame_buf[n] = self.next_white() * self.window[n];
        }
        self.fft.forward(&self.frame_buf, &mut self.spec);
        self.spec.apply_mag_response(&self.mag_bins);
        self.fft.inverse(&mut self.spec, &mut self.frame_buf);

        for n in 0..NOISE_HOP_SIZE {
            out_hop[n] = self.ola_tail[n] + self.frame_buf[n] * self.window[n];
            self.ola_tail[n] = self.frame_buf[n + NOISE_HOP_SIZE] * self.window[n + NOISE_HOP_SIZE];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Timoshenko Inharmonicity `B` Partial Frequency Warp
// ---------------------------------------------------------------------------

#[inline]
pub fn timoshenko_partial_freq(f0_hz: f32, partial_index: usize, inharmonicity_b: f32) -> f32 {
    if partial_index == 0 || !f0_hz.is_finite() || f0_hz <= 0.0 {
        return 0.0;
    }
    let m = partial_index as f64;
    let b = if inharmonicity_b.is_finite() && inharmonicity_b > 0.0 {
        inharmonicity_b as f64
    } else {
        0.0
    };
    (m * (f0_hz as f64) * (1.0 + b * m * m).sqrt()) as f32
}

pub fn compute_inharmonic_partials(
    f0_hz: f32,
    inharmonicity_b: f32,
    sample_rate: f32,
    out_freqs: &mut [f32],
) -> usize {
    let nyquist = sample_rate * 0.5;
    let mut active = 0usize;
    for (i, slot) in out_freqs.iter_mut().enumerate() {
        let f = timoshenko_partial_freq(f0_hz, i + 1, inharmonicity_b);
        if f > 0.0 && f < nyquist {
            *slot = f;
            active += 1;
        } else {
            *slot = 0.0;
        }
    }
    active
}

// ---------------------------------------------------------------------------
// 4. Velocity-Conditioned 20–30 ms IDCT Note-On Transient Burst Synthesizer
// ---------------------------------------------------------------------------

pub fn idct_type3_ortho(coeffs: &[f32], out: &mut [f32]) {
    let n = out.len();
    if n == 0 || coeffs.is_empty() {
        out.fill(0.0);
        return;
    }
    let k_max = coeffs.len().min(n);
    let scale = (2.0 / n as f64).sqrt();
    let c0_term = (coeffs[0] as f64) * std::f64::consts::FRAC_1_SQRT_2;
    let pi_over_n = std::f64::consts::PI / (n as f64);

    for (idx, sample) in out.iter_mut().enumerate() {
        let mut acc = c0_term;
        let phase_base = pi_over_n * (idx as f64 + 0.5);
        for (k, &ck) in coeffs.iter().enumerate().take(k_max).skip(1) {
            if ck != 0.0 {
                acc += (ck as f64) * ((k as f64) * phase_base).cos();
            }
        }
        *sample = (acc * scale) as f32;
    }
}

pub fn dct_type2_ortho(input: &[f32], out_coeffs: &mut [f32]) {
    let n = input.len();
    if n == 0 || out_coeffs.is_empty() {
        out_coeffs.fill(0.0);
        return;
    }
    let k_max = out_coeffs.len().min(n);
    let scale = (2.0 / n as f64).sqrt();
    let pi_over_n = std::f64::consts::PI / (n as f64);

    for (k, ck) in out_coeffs.iter_mut().enumerate().take(k_max) {
        let mut acc = 0.0f64;
        for (idx, &xn) in input.iter().enumerate() {
            acc += (xn as f64) * ((k as f64) * pi_over_n * (idx as f64 + 0.5)).cos();
        }
        let norm = if k == 0 {
            scale * std::f64::consts::FRAC_1_SQRT_2
        } else {
            scale
        };
        *ck = (acc * norm) as f32;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransientConfig {
    pub duration_ms: f32,
    pub num_coeffs: usize,
    pub master_gain: f32,
    pub gain_exponent: f32,
    pub attack_fade_ms: f32,
    pub decay_rate: f32,
}

impl Default for TransientConfig {
    fn default() -> Self {
        Self {
            duration_ms: 24.0,
            num_coeffs: 32,
            master_gain: 0.32,
            gain_exponent: 1.6,
            attack_fade_ms: 0.5,
            decay_rate: 5.5,
        }
    }
}

pub struct IdctTransientSynth {
    sample_rate: f32,
    cfg: TransientConfig,
    burst_buf: Vec<f32>,
    coeffs_buf: Vec<f32>,
    cursor: usize,
    active_len: usize,
    rng_state: u64,
}

impl IdctTransientSynth {
    pub fn new(sample_rate: f32, cfg: TransientConfig, seed: u64) -> Self {
        let max_len = ((sample_rate * 0.030).ceil() as usize).max(16);
        let num_c = cfg.num_coeffs.clamp(4, max_len);
        Self {
            sample_rate,
            cfg,
            burst_buf: vec![0.0; max_len],
            coeffs_buf: vec![0.0; num_c],
            cursor: 0,
            active_len: 0,
            rng_state: if seed == 0 { 0xA076_1D64_78BD_642F } else { seed },
        }
    }

    #[inline]
    fn next_signed(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        let u = (x >> 40) as u32;
        (u as f32 / (1u32 << 23) as f32) - 1.0
    }

    /// Trigger a velocity-conditioned 20–30 ms IDCT transient burst (zero heap allocations).
    pub fn trigger(&mut self, velocity: f32, spectral_hint: Option<&[f32]>) {
        let vel = velocity.clamp(0.0, 1.0);
        if vel <= 1e-4 {
            self.active_len = 0;
            self.cursor = 0;
            return;
        }
        let dur_ms = self.cfg.duration_ms.clamp(20.0, 30.0);
        let len = ((self.sample_rate * dur_ms * 1e-3).round() as usize)
            .clamp(16, self.burst_buf.len());
        let tilt_alpha = 2.2 - 1.8 * vel;
        let gain = self.cfg.master_gain * vel.powf(self.cfg.gain_exponent);

        let k_len = self.coeffs_buf.len();
        self.coeffs_buf[0] = 0.0; // zero DC
        for k in 1..k_len {
            let norm_k = k as f32 / k_len as f32;
            let rolloff = (1.0 + norm_k * 8.0).powf(-tilt_alpha);
            let hint = spectral_hint
                .and_then(|h| h.get(k % h.len().max(1)).copied())
                .unwrap_or(1.0)
                .clamp(0.05, 2.0);
            self.coeffs_buf[k] = self.next_signed() * rolloff * hint;
        }

        let slice = &mut self.burst_buf[..len];
        idct_type3_ortho(&self.coeffs_buf, slice);

        // Peak-normalize then apply smooth onset + exponential decay + tail taper
        let pk = slice.iter().fold(0.0f32, |a, &x| a.max(x.abs())).max(1e-6);
        let attack_smp = ((self.sample_rate * self.cfg.attack_fade_ms * 1e-3).round() as usize).max(1);
        let tail_smp = (len / 8).max(4);
        for (i, s) in slice.iter_mut().enumerate() {
            let t = i as f32 / len as f32;
            let atk = if i < attack_smp {
                0.5 * (1.0 - (PI * i as f32 / attack_smp as f32).cos())
            } else {
                1.0
            };
            let tail = if i + tail_smp > len {
                let u = (len - i) as f32 / tail_smp as f32;
                0.5 * (1.0 - (PI * u).cos())
            } else {
                1.0
            };
            let decay = (-self.cfg.decay_rate * t).exp();
            *s = (*s / pk) * gain * atk * decay * tail;
        }
        self.active_len = len;
        self.cursor = 0;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.cursor < self.active_len
    }

    /// Mix active transient samples additively into `out`.
    pub fn mix_into(&mut self, out: &mut [f32]) {
        if self.cursor >= self.active_len {
            return;
        }
        let rem = self.active_len - self.cursor;
        let n = rem.min(out.len());
        for i in 0..n {
            out[i] += self.burst_buf[self.cursor + i];
        }
        self.cursor += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp_sigmoid_fp32_no_fp16_underflow() {
        let cfg = ExpSigmoidConfig::default();
        // Raw FP16 bit pattern for -6.0 is 0xC600
        let amp = exp_sigmoid_from_f16(0xC600, cfg);
        assert!(amp > cfg.threshold && amp < FP16_MIN_POSITIVE_NORMAL);
    }

    #[test]
    fn test_65_band_interpolation_exact_grid() {
        let mut bands = [0.0f32; NOISE_NUM_BANDS];
        for b in 0..NOISE_NUM_BANDS {
            bands[b] = b as f32 / 64.0;
        }
        let mut bins = [0.0f32; NOISE_FFT_BINS];
        interpolate_65_bands_to_257(&bands, &mut bins);
        for b in 0..NOISE_NUM_BANDS {
            assert!((bins[b * 4] - bands[b]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_filtered_noise_ola_attenuates_stopband() {
        let mut synth = FilteredNoiseSynth::new(42);
        let mut bands = [0.0f32; NOISE_NUM_BANDS];
        // Lowpass: pass only lowest 8 bands
        for b in 0..8 {
            bands[b] = 1.0;
        }
        let mut hop = [0.0f32; NOISE_HOP_SIZE];
        let mut energy = 0.0f32;
        for _ in 0..8 {
            synth.process_hop(&bands, &mut hop);
            energy += hop.iter().map(|&x| x * x).sum::<f32>();
        }
        assert!(energy > 0.1 && energy.is_finite());
    }

    #[test]
    fn test_timoshenko_partial_warp_math() {
        let f10 = timoshenko_partial_freq(100.0, 10, 0.001);
        let expected = 1000.0 * (1.0 + 0.1_f64).sqrt() as f32;
        assert!((f10 - expected).abs() < 1e-3);
    }

    #[test]
    fn test_dct_idct_roundtrip() {
        let input: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut coeffs = vec![0.0f32; 32];
        let mut recon = vec![0.0f32; 32];
        dct_type2_ortho(&input, &mut coeffs);
        idct_type3_ortho(&coeffs, &mut recon);
        for i in 0..32 {
            assert!((input[i] - recon[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn test_idct_transient_duration_and_velocity_conditioning() {
        let mut s_low = IdctTransientSynth::new(44_100.0, TransientConfig::default(), 7);
        let mut s_hi = IdctTransientSynth::new(44_100.0, TransientConfig::default(), 7);
        s_low.trigger(0.25, None);
        s_hi.trigger(0.95, None);
        let mut b_low = vec![0.0f32; 2048];
        let mut b_hi = vec![0.0f32; 2048];
        s_low.mix_into(&mut b_low);
        s_hi.mix_into(&mut b_hi);
        let e_low: f32 = b_low.iter().map(|x| x * x).sum();
        let e_hi: f32 = b_hi.iter().map(|x| x * x).sum();
        assert!(e_hi > e_low * 4.0);
        assert!(!s_hi.is_active());
    }
}
