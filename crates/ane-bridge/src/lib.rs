//! ane-bridge: Safe Rust wrapper over Apple Neural Engine private APIs.
//!
//! Provides compile → load → eval pipeline for MIL programs on ANE hardware.

use std::ffi::c_void;

// FFI declarations matching bridge.m
unsafe extern "C" {
    fn ane_bridge_init();
    fn ane_bridge_available() -> bool;
    fn ane_bridge_compile(
        mil_data: *const c_void,
        mil_len: usize,
        weight_data: *const c_void,
        weight_len: usize,
        n_inputs: i32,
        input_sizes: *const usize,
        n_outputs: i32,
        output_sizes: *const usize,
    ) -> *mut c_void;
    fn ane_bridge_write_input(kernel: *mut c_void, idx: i32, data: *const c_void, bytes: usize);
    fn ane_bridge_read_output(kernel: *mut c_void, idx: i32, data: *mut c_void, bytes: usize);
    fn ane_bridge_eval(kernel: *mut c_void) -> bool;
    fn ane_bridge_free(kernel: *mut c_void);
}

/// A compiled ANE kernel ready for evaluation.
pub struct AneKernel {
    ptr: *mut c_void,
    input_sizes: Vec<usize>,
    output_sizes: Vec<usize>,
}

// ANE kernels are thread-safe for eval (IOSurface + objc_msgSend are thread-safe)
unsafe impl Send for AneKernel {}

impl AneKernel {
    /// Check if ANE hardware is available.
    pub fn available() -> bool {
        unsafe {
            ane_bridge_init();
            ane_bridge_available()
        }
    }

    /// Compile a MIL program with optional weights into an ANE kernel.
    ///
    /// - `mil_text`: MIL program text (UTF-8 bytes)
    /// - `weights`: Optional weight blob (header + FP16 data)
    /// - `input_sizes`: Byte sizes of each input IOSurface
    /// - `output_sizes`: Byte sizes of each output IOSurface
    pub fn compile(
        mil_text: &[u8],
        weights: Option<&[u8]>,
        input_sizes: &[usize],
        output_sizes: &[usize],
    ) -> Option<Self> {
        unsafe {
            ane_bridge_init();

            let (w_ptr, w_len) = match weights {
                Some(w) => (w.as_ptr() as *const c_void, w.len()),
                None => (std::ptr::null(), 0),
            };

            let ptr = ane_bridge_compile(
                mil_text.as_ptr() as *const c_void,
                mil_text.len(),
                w_ptr,
                w_len,
                input_sizes.len() as i32,
                input_sizes.as_ptr(),
                output_sizes.len() as i32,
                output_sizes.as_ptr(),
            );

            if ptr.is_null() {
                None
            } else {
                Some(AneKernel {
                    ptr,
                    input_sizes: input_sizes.to_vec(),
                    output_sizes: output_sizes.to_vec(),
                })
            }
        }
    }

    /// Write data to an input IOSurface.
    pub fn write_input(&self, idx: usize, data: &[u8]) {
        assert!(idx < self.input_sizes.len());
        assert!(data.len() <= self.input_sizes[idx]);
        unsafe {
            ane_bridge_write_input(self.ptr, idx as i32, data.as_ptr() as *const c_void, data.len());
        }
    }

    /// Write f32 slice to input (auto-converts to bytes).
    pub fn write_input_f32(&self, idx: usize, data: &[f32]) {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.write_input(idx, bytes);
    }

    /// Write f16 slice to input (pure FP16, no conversion).
    pub fn write_input_f16(&self, idx: usize, data: &[half::f16]) {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2)
        };
        self.write_input(idx, bytes);
    }

    /// Read data from an output IOSurface.
    pub fn read_output(&self, idx: usize, buf: &mut [u8]) {
        assert!(idx < self.output_sizes.len());
        assert!(buf.len() <= self.output_sizes[idx]);
        unsafe {
            ane_bridge_read_output(self.ptr, idx as i32, buf.as_mut_ptr() as *mut c_void, buf.len());
        }
    }

    /// Read output as f32 slice.
    pub fn read_output_f32(&self, idx: usize, buf: &mut [f32]) {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 4)
        };
        self.read_output(idx, bytes);
    }

    /// Read output as f16 slice (pure FP16, no conversion).
    pub fn read_output_f16(&self, idx: usize, buf: &mut [half::f16]) {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 2)
        };
        self.read_output(idx, bytes);
    }

    /// Evaluate the kernel (dispatch to ANE hardware).
    pub fn eval(&self) -> bool {
        unsafe { ane_bridge_eval(self.ptr) }
    }

    pub fn input_sizes(&self) -> &[usize] {
        &self.input_sizes
    }

    pub fn output_sizes(&self) -> &[usize] {
        &self.output_sizes
    }
}

impl Drop for AneKernel {
    fn drop(&mut self) {
        unsafe {
            ane_bridge_free(self.ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ane_available() {
        assert!(AneKernel::available(), "ANE should be available on Apple Silicon");
    }
}
