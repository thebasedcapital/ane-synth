//! ane-bridge v2.0: Safe, zero-copy Rust wrapper over Apple Neural Engine private APIs.

#[cfg(target_os = "macos")]
use std::ffi::{CStr, c_char};
use std::ffi::c_void;

#[derive(Debug, Clone)]
pub struct AneDeviceInfo {
    pub num_cores: u32,
    pub direct_eval_available: bool,
    pub architecture: String,
}

#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    pub num_slots: usize,
    pub qos: u32,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self { num_slots: 2, qos: 21 }
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct AneDeviceInfoC {
    num_cores: u32,
    direct_eval_available: bool,
    architecture: [c_char; 64],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn ane_bridge_init();
    fn ane_bridge_available() -> bool;
    fn ane_bridge_has_direct_eval() -> bool;
    fn ane_bridge_device_info(out: *mut AneDeviceInfoC);
    fn ane_bridge_compile_ex(
        mil_data: *const c_void, mil_len: usize,
        weight_data: *const c_void, weight_len: usize,
        n_inputs: i32, input_sizes: *const usize,
        n_outputs: i32, output_sizes: *const usize,
        n_slots: i32, qos: u32,
    ) -> *mut c_void;
    fn ane_bridge_num_procedures(kernel: *mut c_void) -> i32;
    fn ane_bridge_num_slots(kernel: *mut c_void) -> i32;
    fn ane_bridge_lock_input(kernel: *mut c_void, slot: i32, idx: i32) -> *mut c_void;
    fn ane_bridge_unlock_input(kernel: *mut c_void, slot: i32, idx: i32);
    fn ane_bridge_lock_output(kernel: *mut c_void, slot: i32, idx: i32) -> *const c_void;
    fn ane_bridge_unlock_output(kernel: *mut c_void, slot: i32, idx: i32);
    fn ane_bridge_write_input_slot(kernel: *mut c_void, slot: i32, idx: i32, data: *const c_void, bytes: usize);
    fn ane_bridge_read_output_slot(kernel: *mut c_void, slot: i32, idx: i32, data: *mut c_void, bytes: usize);
    fn ane_bridge_eval_slot_proc(kernel: *mut c_void, slot: i32, proc_idx: i32) -> bool;
    fn ane_bridge_eval_daemon(kernel: *mut c_void, slot: i32, proc_idx: i32) -> bool;
    fn ane_bridge_reload_weights(kernel: *mut c_void, weight_data: *const c_void, weight_len: usize) -> bool;
    fn ane_bridge_free(kernel: *mut c_void);
}

pub struct AneKernel {
    #[allow(dead_code)]
    ptr: *mut c_void,
    input_sizes: Vec<usize>,
    output_sizes: Vec<usize>,
    num_procs: usize,
    num_slots: usize,
}

unsafe impl Send for AneKernel {}

impl AneKernel {
    pub fn available() -> bool {
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_init(); ane_bridge_available() }
        #[cfg(not(target_os = "macos"))]
        { false }
    }

    pub fn has_direct_eval() -> bool {
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_init(); ane_bridge_has_direct_eval() }
        #[cfg(not(target_os = "macos"))]
        { false }
    }

    pub fn device_info() -> AneDeviceInfo {
        #[cfg(target_os = "macos")]
        unsafe {
            let mut raw = AneDeviceInfoC { num_cores: 0, direct_eval_available: false, architecture: [0; 64] };
            ane_bridge_device_info(&mut raw);
            let arch = CStr::from_ptr(raw.architecture.as_ptr()).to_string_lossy().into_owned();
            AneDeviceInfo { num_cores: raw.num_cores, direct_eval_available: raw.direct_eval_available, architecture: arch }
        }
        #[cfg(not(target_os = "macos"))]
        { AneDeviceInfo { num_cores: 0, direct_eval_available: false, architecture: "non-macos".to_string() } }
    }

    pub fn compile(mil_text: &[u8], weights: Option<&[u8]>, input_sizes: &[usize], output_sizes: &[usize]) -> Option<Self> {
        Self::compile_with_options(mil_text, weights, input_sizes, output_sizes, CompileOptions::default())
    }

    pub fn compile_with_options(
        mil_text: &[u8], weights: Option<&[u8]>,
        input_sizes: &[usize], output_sizes: &[usize],
        opts: CompileOptions,
    ) -> Option<Self> {
        #[cfg(target_os = "macos")]
        unsafe {
            ane_bridge_init();
            let (w_ptr, w_len) = match weights {
                Some(w) => (w.as_ptr() as *const c_void, w.len()),
                None => (std::ptr::null(), 0),
            };
            let ptr = ane_bridge_compile_ex(
                mil_text.as_ptr() as *const c_void, mil_text.len(),
                w_ptr, w_len,
                input_sizes.len() as i32, input_sizes.as_ptr(),
                output_sizes.len() as i32, output_sizes.as_ptr(),
                opts.num_slots as i32, opts.qos,
            );
            if ptr.is_null() { None } else {
                let num_procs = ane_bridge_num_procedures(ptr).max(1) as usize;
                let num_slots = ane_bridge_num_slots(ptr).max(1) as usize;
                Some(AneKernel { ptr, input_sizes: input_sizes.to_vec(), output_sizes: output_sizes.to_vec(), num_procs, num_slots })
            }
        }
        #[cfg(not(target_os = "macos"))]
        { let _ = (mil_text, weights, input_sizes, output_sizes, opts); None }
    }

    pub fn num_procedures(&self) -> usize { self.num_procs }
    pub fn num_slots(&self) -> usize { self.num_slots }

    pub fn with_input_f16_mut<F, R>(&self, slot: usize, idx: usize, elem_count: usize, f: F) -> R
    where F: FnOnce(&mut [half::f16]) -> R {
        assert!(slot < self.num_slots && idx < self.input_sizes.len() && elem_count * 2 <= self.input_sizes[idx]);
        #[cfg(target_os = "macos")]
        unsafe {
            let base = ane_bridge_lock_input(self.ptr, slot as i32, idx as i32);
            assert!(!base.is_null());
            let slice = std::slice::from_raw_parts_mut(base as *mut half::f16, elem_count);
            let res = f(slice);
            ane_bridge_unlock_input(self.ptr, slot as i32, idx as i32);
            res
        }
        #[cfg(not(target_os = "macos"))]
        { let mut dummy = vec![half::f16::ZERO; elem_count]; f(&mut dummy) }
    }

    pub fn with_output_f16<F, R>(&self, slot: usize, idx: usize, elem_count: usize, f: F) -> R
    where F: FnOnce(&[half::f16]) -> R {
        assert!(slot < self.num_slots && idx < self.output_sizes.len() && elem_count * 2 <= self.output_sizes[idx]);
        #[cfg(target_os = "macos")]
        unsafe {
            let base = ane_bridge_lock_output(self.ptr, slot as i32, idx as i32);
            assert!(!base.is_null());
            let slice = std::slice::from_raw_parts(base as *const half::f16, elem_count);
            let res = f(slice);
            ane_bridge_unlock_output(self.ptr, slot as i32, idx as i32);
            res
        }
        #[cfg(not(target_os = "macos"))]
        { let dummy = vec![half::f16::ZERO; elem_count]; f(&dummy) }
    }

    pub fn write_input_slot(&self, slot: usize, idx: usize, data: &[u8]) {
        assert!(slot < self.num_slots && idx < self.input_sizes.len() && data.len() <= self.input_sizes[idx]);
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_write_input_slot(self.ptr, slot as i32, idx as i32, data.as_ptr() as *const c_void, data.len()); }
        #[cfg(not(target_os = "macos"))]
        let _ = data;
    }

    pub fn write_input_f16(&self, idx: usize, data: &[half::f16]) {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        self.write_input_slot(0, idx, bytes);
    }

    pub fn read_output_slot(&self, slot: usize, idx: usize, buf: &mut [u8]) {
        assert!(slot < self.num_slots && idx < self.output_sizes.len() && buf.len() <= self.output_sizes[idx]);
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_read_output_slot(self.ptr, slot as i32, idx as i32, buf.as_mut_ptr() as *mut c_void, buf.len()); }
        #[cfg(not(target_os = "macos"))]
        let _ = buf;
    }

    pub fn read_output_f16(&self, idx: usize, buf: &mut [half::f16]) {
        let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 2) };
        self.read_output_slot(0, idx, bytes);
    }

    pub fn eval(&self) -> bool { self.eval_slot_proc(0, 0) }

    pub fn eval_slot_proc(&self, slot: usize, proc_idx: usize) -> bool {
        assert!(slot < self.num_slots && proc_idx < self.num_procs);
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_eval_slot_proc(self.ptr, slot as i32, proc_idx as i32) }
        #[cfg(not(target_os = "macos"))]
        false
    }

    pub fn eval_daemon(&self, slot: usize, proc_idx: usize) -> bool {
        assert!(slot < self.num_slots && proc_idx < self.num_procs);
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_eval_daemon(self.ptr, slot as i32, proc_idx as i32) }
        #[cfg(not(target_os = "macos"))]
        false
    }

    pub fn reload_weights(&self, weight_blob: &[u8]) -> bool {
        #[cfg(target_os = "macos")]
        unsafe { ane_bridge_reload_weights(self.ptr, weight_blob.as_ptr() as *const c_void, weight_blob.len()) }
        #[cfg(not(target_os = "macos"))]
        { let _ = weight_blob; false }
    }

    pub fn input_sizes(&self) -> &[usize] { &self.input_sizes }
    pub fn output_sizes(&self) -> &[usize] { &self.output_sizes }
}

impl Drop for AneKernel {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe { if !self.ptr.is_null() { ane_bridge_free(self.ptr); } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_device_info_does_not_panic() {
        let info = AneKernel::device_info();
        assert!(!info.architecture.is_empty());
    }
}
