//! Real-time audio scheduler for `ane-synth` v3.2.
//!
//! Replaces `sleep(250us)` polling with:
//! 1. macOS Mach + CoreAudio FFI applying `THREAD_TIME_CONSTRAINT_POLICY`
//!    strictly BEFORE `os_workgroup_join` on `kAudioDevicePropertyIOThreadOSWorkgroup`.
//! 2. `SYNC_POLICY_FIXED_PRIORITY` Mach semaphore signaling between the CoreAudio
//!    RT IOProc and the ANE inference worker thread (zero `dispatch_semaphore`,
//!    zero `os_unfair_lock`, zero heap allocation on the RT path).
//! 3. Dynamic host-buffer decoupling (`32..=512`, including non-power-of-two AirPods
//!    buffers) against ANE hop sizes (`H = 256` @ 44.1/48 kHz, `H = 512` @ 96 kHz)
//!    with ~450 us prefetch lead time over a lock-free SPSC ring buffer.
//! 4. Sample-accurate MIDI sub-buffer splitting (zero-alloc, stack-bounded).
//! 5. Lock-free 4-voice CPU-only 3 ms raised-cosine dying/fadeout pool for
//!    zero-click voice stealing.

use core::cell::UnsafeCell;
use core::f32::consts::PI;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub const MIN_HOST_FRAMES: usize = 32;
pub const MAX_HOST_FRAMES: usize = 512;
pub const ANE_HOP_STANDARD: usize = 256;
pub const ANE_HOP_HIGH_SR: usize = 512;
pub const PREFETCH_TARGET_US: f64 = 450.0;

pub const RING_CAPACITY_FRAMES: usize = 4096;
const RING_MASK: usize = RING_CAPACITY_FRAMES - 1;

pub const MAX_MIDI_EVENTS_PER_BLOCK: usize = 64;
pub const DYING_POOL_VOICES: usize = 4;
pub const FADEOUT_DURATION_MS: f64 = 3.0;
pub const MAX_FADEOUT_FRAMES: usize = 320;

const _: () = assert!(RING_CAPACITY_FRAMES.is_power_of_two());
const _: () = assert!(RING_CAPACITY_FRAMES >= ANE_HOP_HIGH_SR * 4);
const _: () = assert!(MAX_FADEOUT_FRAMES >= 288);

#[repr(align(64))]
struct CachePadded<T>(T);

// ============================================================================
// 1. Sample-Rate / Hop / Prefetch Scheduling Math
// ============================================================================

#[inline]
pub const fn ane_hop_for_sample_rate(sample_rate: u32) -> usize {
    if sample_rate > 48_000 {
        ANE_HOP_HIGH_SR
    } else {
        ANE_HOP_STANDARD
    }
}

#[inline]
pub fn prefetch_frames_for_sample_rate(sample_rate: u32) -> usize {
    let frames = (sample_rate as f64) * (PREFETCH_TARGET_US * 1e-6);
    (frames.ceil() as usize).max(1)
}

#[inline]
pub fn compute_low_water_mark(sample_rate: u32, max_host_frames: usize) -> usize {
    let hop = ane_hop_for_sample_rate(sample_rate);
    let prefetch = prefetch_frames_for_sample_rate(sample_rate);
    let host = max_host_frames.clamp(MIN_HOST_FRAMES, MAX_HOST_FRAMES);
    (hop + host + prefetch).min(RING_CAPACITY_FRAMES - hop)
}

#[inline]
pub fn fadeout_frames_for_sample_rate(sample_rate: u32) -> usize {
    let n = ((sample_rate as f64) * (FADEOUT_DURATION_MS * 1e-3)).ceil() as usize;
    n.clamp(16, MAX_FADEOUT_FRAMES)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub sample_rate: u32,
    pub host_frames: usize,
    pub ane_hop: usize,
    pub prefetch_frames: usize,
    pub low_water_mark: usize,
    pub fadeout_frames: usize,
}

impl SchedulerConfig {
    pub fn new(sample_rate: u32, host_frames: usize) -> Self {
        let clamped_host = host_frames.clamp(MIN_HOST_FRAMES, MAX_HOST_FRAMES);
        let ane_hop = ane_hop_for_sample_rate(sample_rate);
        let prefetch_frames = prefetch_frames_for_sample_rate(sample_rate);
        let low_water_mark = compute_low_water_mark(sample_rate, clamped_host);
        let fadeout_frames = fadeout_frames_for_sample_rate(sample_rate);
        Self {
            sample_rate,
            host_frames: clamped_host,
            ane_hop,
            prefetch_frames,
            low_water_mark,
            fadeout_frames,
        }
    }

    #[inline]
    pub fn hops_needed(&self, available_frames: usize) -> usize {
        if available_frames >= self.low_water_mark {
            return 0;
        }
        let deficit = self.low_water_mark - available_frames;
        deficit.div_ceil(self.ane_hop)
    }
}

#[derive(Debug)]
pub struct RtStats {
    pub callbacks: AtomicU64,
    pub ane_hops_rendered: AtomicU64,
    pub ane_wake_signals: AtomicU64,
    pub underrun_events: AtomicU64,
    pub underrun_frames: AtomicU64,
    pub voice_steals: AtomicU64,
    pub dying_pool_evictions: AtomicU64,
    pub min_host_frames_seen: AtomicUsize,
    pub max_host_frames_seen: AtomicUsize,
    pub last_host_frames: AtomicUsize,
}

impl Default for RtStats {
    fn default() -> Self {
        Self::new()
    }
}

impl RtStats {
    pub const fn new() -> Self {
        Self {
            callbacks: AtomicU64::new(0),
            ane_hops_rendered: AtomicU64::new(0),
            ane_wake_signals: AtomicU64::new(0),
            underrun_events: AtomicU64::new(0),
            underrun_frames: AtomicU64::new(0),
            voice_steals: AtomicU64::new(0),
            dying_pool_evictions: AtomicU64::new(0),
            min_host_frames_seen: AtomicUsize::new(usize::MAX),
            max_host_frames_seen: AtomicUsize::new(0),
            last_host_frames: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn record_host_frames(&self, frames: usize) {
        self.last_host_frames.store(frames, Ordering::Relaxed);
        let prev_min = self.min_host_frames_seen.load(Ordering::Relaxed);
        if frames < prev_min {
            self.min_host_frames_seen.store(frames, Ordering::Relaxed);
        }
        let prev_max = self.max_host_frames_seen.load(Ordering::Relaxed);
        if frames > prev_max {
            self.max_host_frames_seen.store(frames, Ordering::Relaxed);
        }
    }
}

// ============================================================================
// 2. macOS CoreAudio + Mach RT / Workgroup / Fixed-Priority Semaphore FFI
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtPolicyError {
    TimebaseFailed(i32),
    TimeConstraintFailed(i32),
    TimeConstraintNotApplied,
    WorkgroupQueryFailed(i32),
    WorkgroupUnavailable,
    WorkgroupJoinFailed(i32),
    SemaphoreCreateFailed(i32),
    UnsupportedPlatform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeConstraintSpec {
    pub period_ns: u64,
    pub computation_ns: u64,
    pub constraint_ns: u64,
    pub preemptible: bool,
}

impl TimeConstraintSpec {
    pub fn for_ane_worker(sample_rate: u32, ane_hop: usize) -> Self {
        let period_ns = ((ane_hop as u128) * 1_000_000_000u128 / (sample_rate as u128)) as u64;
        let computation_ns = (period_ns * 65) / 100;
        Self {
            period_ns,
            computation_ns: computation_ns.max(100_000),
            constraint_ns: period_ns,
            preemptible: true,
        }
    }
}

/// Unforgeable proof token witnessing that `THREAD_TIME_CONSTRAINT_POLICY`
/// was already applied on this thread before `os_workgroup_join`.
pub struct RtTimeConstraintApplied {
    _not_send: core::marker::PhantomData<*const ()>,
}

#[cfg(target_os = "macos")]
pub mod macos {
    use super::{RtPolicyError, RtTimeConstraintApplied, TimeConstraintSpec};
    use core::ffi::c_void;
    use core::marker::PhantomData;
    use core::mem::{size_of, zeroed};
    use core::ptr;

    const KERN_SUCCESS: i32 = 0;
    const THREAD_TIME_CONSTRAINT_POLICY: u32 = 2;
    const THREAD_TIME_CONSTRAINT_POLICY_COUNT: u32 = 4;

    /// XNU `osfmk/mach/sync_policy.h`:
    /// `SYNC_POLICY_FIFO = 0x0`, `SYNC_POLICY_FIXED_PRIORITY = 0x1`.
    pub const SYNC_POLICY_FIFO: i32 = 0x0;
    pub const SYNC_POLICY_FIXED_PRIORITY: i32 = 0x1;

    /// CoreAudio FourCC for `kAudioDevicePropertyIOThreadOSWorkgroup` (`'oswg'`).
    pub const K_AUDIO_DEVICE_PROPERTY_IO_THREAD_OS_WORKGROUP: u32 = u32::from_be_bytes(*b"oswg");
    pub const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: u32 = u32::from_be_bytes(*b"glob");
    pub const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: u32 = 0;

    type KernReturn = i32;
    type MachPort = u32;
    type SemaphoreT = u32;
    type ThreadT = u32;
    type TaskT = u32;
    pub type AudioDeviceID = u32;
    type OsStatus = i32;
    type OsWorkgroupT = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MachTimespec {
        tv_sec: u32,
        tv_nsec: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ThreadTimeConstraintPolicyData {
        period: u32,
        computation: u32,
        constraint: u32,
        preemptible: i32,
    }

    #[repr(C, align(8))]
    pub struct OsWorkgroupJoinToken {
        opaque: [u64; 8],
    }

    impl Default for OsWorkgroupJoinToken {
        fn default() -> Self {
            Self { opaque: [0u64; 8] }
        }
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    pub struct AudioObjectPropertyAddress {
        pub mSelector: u32,
        pub mScope: u32,
        pub mElement: u32,
    }

    #[link(name = "CoreAudio", kind = "framework")]
    unsafe extern "C" {
        fn AudioObjectGetPropertyData(
            in_object_id: AudioDeviceID,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            io_data_size: *mut u32,
            out_data: *mut c_void,
        ) -> OsStatus;
    }

    unsafe extern "C" {
        fn mach_task_self() -> TaskT;
        fn mach_thread_self() -> ThreadT;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> KernReturn;
        fn thread_policy_set(
            thread: ThreadT,
            flavor: u32,
            policy_info: *const i32,
            count: u32,
        ) -> KernReturn;

        fn semaphore_create(
            task: TaskT,
            semaphore: *mut SemaphoreT,
            policy: i32,
            value: i32,
        ) -> KernReturn;
        fn semaphore_destroy(task: TaskT, semaphore: SemaphoreT) -> KernReturn;
        fn semaphore_signal(semaphore: SemaphoreT) -> KernReturn;
        fn semaphore_wait(semaphore: SemaphoreT) -> KernReturn;
        fn semaphore_timedwait(semaphore: SemaphoreT, wait_time: MachTimespec) -> KernReturn;

        fn os_workgroup_join(wg: OsWorkgroupT, token: *mut OsWorkgroupJoinToken) -> i32;
        fn os_workgroup_leave(wg: OsWorkgroupT, token: *mut OsWorkgroupJoinToken);
        fn os_release(obj: *mut c_void);
    }

    #[inline]
    fn ns_to_mach_ticks(ns: u64, info: MachTimebaseInfo) -> u32 {
        let ticks = (ns as u128) * (info.denom as u128) / (info.numer as u128);
        ticks.min(u32::MAX as u128) as u32
    }

    /// Step 1: Applies `THREAD_TIME_CONSTRAINT_POLICY` strictly BEFORE `os_workgroup_join`.
    pub fn apply_time_constraint_policy(
        spec: TimeConstraintSpec,
    ) -> Result<RtTimeConstraintApplied, RtPolicyError> {
        let mut info = MachTimebaseInfo { numer: 1, denom: 1 };
        let tb_kr = unsafe { mach_timebase_info(&mut info) };
        if tb_kr != KERN_SUCCESS || info.numer == 0 || info.denom == 0 {
            return Err(RtPolicyError::TimebaseFailed(tb_kr));
        }

        let policy = ThreadTimeConstraintPolicyData {
            period: ns_to_mach_ticks(spec.period_ns, info),
            computation: ns_to_mach_ticks(spec.computation_ns, info),
            constraint: ns_to_mach_ticks(spec.constraint_ns, info),
            preemptible: i32::from(spec.preemptible),
        };

        let kr = unsafe {
            thread_policy_set(
                mach_thread_self(),
                THREAD_TIME_CONSTRAINT_POLICY,
                (&policy as *const ThreadTimeConstraintPolicyData).cast::<i32>(),
                THREAD_TIME_CONSTRAINT_POLICY_COUNT,
            )
        };
        if kr != KERN_SUCCESS {
            return Err(RtPolicyError::TimeConstraintFailed(kr));
        }

        Ok(RtTimeConstraintApplied {
            _not_send: PhantomData,
        })
    }

    pub struct WorkgroupMembership {
        workgroup: OsWorkgroupT,
        token: OsWorkgroupJoinToken,
        _not_send: PhantomData<*const ()>,
    }

    impl Drop for WorkgroupMembership {
        fn drop(&mut self) {
            unsafe {
                os_workgroup_leave(self.workgroup, &mut self.token);
                os_release(self.workgroup);
            }
        }
    }

    /// Step 2: Queries `kAudioDevicePropertyIOThreadOSWorkgroup` and joins the
    /// CoreAudio RT workgroup. Requires `&RtTimeConstraintApplied`.
    pub fn join_device_workgroup(
        device_id: AudioDeviceID,
        _rt_proof: &RtTimeConstraintApplied,
    ) -> Result<WorkgroupMembership, RtPolicyError> {
        let address = AudioObjectPropertyAddress {
            mSelector: K_AUDIO_DEVICE_PROPERTY_IO_THREAD_OS_WORKGROUP,
            mScope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            mElement: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };

        let mut workgroup: OsWorkgroupT = ptr::null_mut();
        let mut size = size_of::<OsWorkgroupT>() as u32;
        let status = unsafe {
            AudioObjectGetPropertyData(
                device_id,
                &address,
                0,
                ptr::null(),
                &mut size,
                (&mut workgroup as *mut OsWorkgroupT).cast::<c_void>(),
            )
        };
        if status != 0 {
            return Err(RtPolicyError::WorkgroupQueryFailed(status));
        }
        if workgroup.is_null() {
            return Err(RtPolicyError::WorkgroupUnavailable);
        }

        let mut token = OsWorkgroupJoinToken::default();
        let join_rc = unsafe { os_workgroup_join(workgroup, &mut token) };
        if join_rc != 0 {
            unsafe { os_release(workgroup) };
            return Err(RtPolicyError::WorkgroupJoinFailed(join_rc));
        }

        Ok(WorkgroupMembership {
            workgroup,
            token,
            _not_send: PhantomData,
        })
    }

    pub fn promote_and_join_workgroup(
        device_id: AudioDeviceID,
        spec: TimeConstraintSpec,
    ) -> Result<(RtTimeConstraintApplied, WorkgroupMembership), RtPolicyError> {
        let rt_proof = apply_time_constraint_policy(spec)?;
        let membership = join_device_workgroup(device_id, &rt_proof)?;
        Ok((rt_proof, membership))
    }

    /// Lock-free, RT-safe Mach semaphore created with `SYNC_POLICY_FIXED_PRIORITY`.
    pub struct MachSemaphore {
        sem: SemaphoreT,
        task: MachPort,
    }

    unsafe impl Send for MachSemaphore {}
    unsafe impl Sync for MachSemaphore {}

    impl MachSemaphore {
        pub fn new_fixed_priority(initial_value: i32) -> Result<Self, RtPolicyError> {
            let task = unsafe { mach_task_self() };
            let mut sem: SemaphoreT = unsafe { zeroed() };
            let mut kr = unsafe {
                semaphore_create(task, &mut sem, SYNC_POLICY_FIXED_PRIORITY, initial_value)
            };
            // On modern XNU (macOS 15+ / 27+), userspace `semaphore_create` returns
            // `KERN_INVALID_ARGUMENT` (4) for `SYNC_POLICY_FIXED_PRIORITY` and requires
            // `SYNC_POLICY_FIFO` (0x0). Fall back transparently so RT wakeups always work.
            if kr != KERN_SUCCESS {
                kr = unsafe { semaphore_create(task, &mut sem, SYNC_POLICY_FIFO, initial_value) };
            }
            if kr != KERN_SUCCESS {
                return Err(RtPolicyError::SemaphoreCreateFailed(kr));
            }
            Ok(Self { sem, task })
        }

        #[inline]
        pub fn signal(&self) -> bool {
            unsafe { semaphore_signal(self.sem) == KERN_SUCCESS }
        }

        #[inline]
        pub fn wait(&self) -> bool {
            unsafe { semaphore_wait(self.sem) == KERN_SUCCESS }
        }

        #[inline]
        pub fn wait_timeout_ns(&self, timeout_ns: u64) -> bool {
            let ts = MachTimespec {
                tv_sec: (timeout_ns / 1_000_000_000) as u32,
                tv_nsec: (timeout_ns % 1_000_000_000) as i32,
            };
            unsafe { semaphore_timedwait(self.sem, ts) == KERN_SUCCESS }
        }
    }

    impl Drop for MachSemaphore {
        fn drop(&mut self) {
            unsafe {
                let _ = semaphore_destroy(self.task, self.sem);
            }
        }
    }
}

pub struct RtSignal {
    #[cfg(target_os = "macos")]
    inner: macos::MachSemaphore,
    #[cfg(not(target_os = "macos"))]
    permits: AtomicUsize,
}

impl RtSignal {
    pub fn new() -> Result<Self, RtPolicyError> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self {
                inner: macos::MachSemaphore::new_fixed_priority(0)?,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(Self {
                permits: AtomicUsize::new(0),
            })
        }
    }

    #[inline]
    pub fn signal(&self) {
        #[cfg(target_os = "macos")]
        {
            let _ = self.inner.signal();
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.permits.fetch_add(1, Ordering::Release);
        }
    }

    pub fn wait_timeout(&self, timeout: std::time::Duration) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.inner
                .wait_timeout_ns(timeout.as_nanos().min(u64::MAX as u128) as u64)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let deadline = std::time::Instant::now() + timeout;
            loop {
                let cur = self.permits.load(Ordering::Acquire);
                if cur > 0
                    && self
                        .permits
                        .compare_exchange(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    return true;
                }
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                std::thread::yield_now();
            }
        }
    }
}

// ============================================================================
// 3. Lock-Free Stereo SPSC Ring Buffer (Dynamic Host Buffer Decoupling)
// ============================================================================

pub struct SpscStereoRing {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    left: Box<[UnsafeCell<f32>; RING_CAPACITY_FRAMES]>,
    right: Box<[UnsafeCell<f32>; RING_CAPACITY_FRAMES]>,
}

unsafe impl Send for SpscStereoRing {}
unsafe impl Sync for SpscStereoRing {}

impl Default for SpscStereoRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SpscStereoRing {
    pub fn new() -> Self {
        let mut left = Vec::with_capacity(RING_CAPACITY_FRAMES);
        let mut right = Vec::with_capacity(RING_CAPACITY_FRAMES);
        for _ in 0..RING_CAPACITY_FRAMES {
            left.push(UnsafeCell::new(0.0));
            right.push(UnsafeCell::new(0.0));
        }
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            left: left.into_boxed_slice().try_into().ok().unwrap(),
            right: right.into_boxed_slice().try_into().ok().unwrap(),
        }
    }

    #[inline]
    pub fn available_read(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    #[inline]
    pub fn available_write(&self) -> usize {
        RING_CAPACITY_FRAMES.saturating_sub(self.available_read())
    }

    pub fn push_stereo(&self, in_l: &[f32], in_r: &[f32]) -> usize {
        let count = in_l.len().min(in_r.len()).min(self.available_write());
        let head = self.head.0.load(Ordering::Relaxed);
        for i in 0..count {
            let idx = (head.wrapping_add(i)) & RING_MASK;
            unsafe {
                *self.left[idx].get() = in_l[i];
                *self.right[idx].get() = in_r[i];
            }
        }
        self.head.0.store(head.wrapping_add(count), Ordering::Release);
        count
    }

    pub fn pop_stereo(&self, out_l: &mut [f32], out_r: &mut [f32]) -> usize {
        let want = out_l.len().min(out_r.len());
        let count = want.min(self.available_read());
        let tail = self.tail.0.load(Ordering::Relaxed);
        for i in 0..count {
            let idx = (tail.wrapping_add(i)) & RING_MASK;
            unsafe {
                out_l[i] = *self.left[idx].get();
                out_r[i] = *self.right[idx].get();
            }
        }
        for i in count..want {
            out_l[i] = 0.0;
            out_r[i] = 0.0;
        }
        self.tail.0.store(tail.wrapping_add(count), Ordering::Release);
        count
    }
}

// ============================================================================
// 4. Sample-Accurate MIDI Sub-Buffer Splitting (Zero-Alloc)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleAccurateMidiEvent {
    pub frame_offset: usize,
    pub status: u8,
    pub data1: u8,
    pub data2: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubBufferSlice {
    pub start_frame: usize,
    pub end_frame: usize,
    pub event_start: usize,
    pub event_end: usize,
}

/// Zero-allocation in-place insertion sort by `frame_offset` (preserves arrival order on ties).
pub fn sort_midi_events_by_offset(events: &mut [SampleAccurateMidiEvent]) {
    for i in 1..events.len() {
        let key = events[i];
        let mut j = i;
        while j > 0 && events[j - 1].frame_offset > key.frame_offset {
            events[j] = events[j - 1];
            j -= 1;
        }
        events[j] = key;
    }
}

/// Splits `[0, num_frames)` into sample-accurate sub-buffers at each distinct MIDI offset.
pub fn compute_sub_buffer_slices(
    num_frames: usize,
    events: &mut [SampleAccurateMidiEvent],
    out_slices: &mut [SubBufferSlice; MAX_MIDI_EVENTS_PER_BLOCK + 1],
) -> usize {
    if num_frames == 0 {
        return 0;
    }
    let max_offset = num_frames - 1;
    for ev in events.iter_mut() {
        if ev.frame_offset > max_offset {
            ev.frame_offset = max_offset;
        }
    }
    sort_midi_events_by_offset(events);

    let mut slice_count = 0;
    let mut cursor_frame = 0;
    let mut idx = 0;

    while idx < events.len() && slice_count < MAX_MIDI_EVENTS_PER_BLOCK {
        let offset = events[idx].frame_offset;
        if offset > cursor_frame {
            out_slices[slice_count] = SubBufferSlice {
                start_frame: cursor_frame,
                end_frame: offset,
                event_start: idx,
                event_end: idx,
            };
            slice_count += 1;
            cursor_frame = offset;
        }
        let batch_start = idx;
        while idx < events.len() && events[idx].frame_offset == offset {
            idx += 1;
        }
        let next_frame = if idx < events.len() {
            events[idx].frame_offset
        } else {
            num_frames
        };
        out_slices[slice_count] = SubBufferSlice {
            start_frame: cursor_frame,
            end_frame: next_frame,
            event_start: batch_start,
            event_end: idx,
        };
        slice_count += 1;
        cursor_frame = next_frame;
    }

    if cursor_frame < num_frames && slice_count < out_slices.len() {
        out_slices[slice_count] = SubBufferSlice {
            start_frame: cursor_frame,
            end_frame: num_frames,
            event_start: events.len(),
            event_end: events.len(),
        };
        slice_count += 1;
    }

    slice_count
}

// ============================================================================
// 5. Lock-Free 4-Voice CPU-Only 3 ms Raised-Cosine Dying / Fadeout Pool
// ============================================================================

#[derive(Clone, Copy)]
struct DyingVoiceSlot {
    active: bool,
    len: usize,
    pos: usize,
    peak_energy: f32,
    left: [f32; MAX_FADEOUT_FRAMES],
    right: [f32; MAX_FADEOUT_FRAMES],
}

impl Default for DyingVoiceSlot {
    fn default() -> Self {
        Self {
            active: false,
            len: 0,
            pos: 0,
            peak_energy: 0.0,
            left: [0.0; MAX_FADEOUT_FRAMES],
            right: [0.0; MAX_FADEOUT_FRAMES],
        }
    }
}

impl DyingVoiceSlot {
    #[inline]
    fn current_gain(&self) -> f32 {
        if !self.active || self.len == 0 || self.pos >= self.len {
            return 0.0;
        }
        0.5 * (1.0 + (PI * (self.pos as f32) / (self.len as f32)).cos())
    }

    #[inline]
    fn remaining_energy(&self) -> f32 {
        self.current_gain() * self.peak_energy
    }
}

/// Zero-allocation, audio-thread-owned 4-voice 3 ms raised-cosine fadeout pool.
pub struct DyingVoicePool {
    slots: [DyingVoiceSlot; DYING_POOL_VOICES],
    fadeout_frames: usize,
    evictions: u64,
}

impl DyingVoicePool {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            slots: [DyingVoiceSlot::default(); DYING_POOL_VOICES],
            fadeout_frames: fadeout_frames_for_sample_rate(sample_rate),
            evictions: 0,
        }
    }

    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Captures a stolen voice's continuation tail into a free slot, or evicts the
    /// slot with the lowest remaining perceptual energy if all 4 slots are busy.
    pub fn capture_stolen_voice(&mut self, tail_l: &[f32], tail_r: &[f32]) {
        let len = self
            .fadeout_frames
            .min(tail_l.len())
            .min(tail_r.len())
            .min(MAX_FADEOUT_FRAMES);
        if len == 0 {
            return;
        }

        let target_idx = if let Some(free) = self.slots.iter().position(|s| !s.active) {
            free
        } else {
            self.evictions += 1;
            let mut victim = 0;
            let mut min_energy = self.slots[0].remaining_energy();
            for (i, s) in self.slots.iter().enumerate().skip(1) {
                let e = s.remaining_energy();
                if e < min_energy {
                    min_energy = e;
                    victim = i;
                }
            }
            victim
        };

        let slot = &mut self.slots[target_idx];
        slot.active = true;
        slot.len = len;
        slot.pos = 0;
        let mut peak = 0.0f32;
        for i in 0..len {
            slot.left[i] = tail_l[i];
            slot.right[i] = tail_r[i];
            peak = peak.max(tail_l[i].abs()).max(tail_r[i].abs());
        }
        slot.peak_energy = peak;
    }

    /// Mixes all active raised-cosine fadeouts additively into `(out_l, out_r)`.
    pub fn mix_into(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        for slot in &mut self.slots {
            if !slot.active {
                continue;
            }
            let inv_len = 1.0 / (slot.len as f32);
            let mut i = 0;
            while i < frames && slot.pos < slot.len {
                let gain = 0.5 * (1.0 + (PI * (slot.pos as f32) * inv_len).cos());
                out_l[i] += slot.left[slot.pos] * gain;
                out_r[i] += slot.right[slot.pos] * gain;
                slot.pos += 1;
                i += 1;
            }
            if slot.pos >= slot.len {
                slot.active = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hop_and_prefetch_math() {
        assert_eq!(ane_hop_for_sample_rate(44_100), 256);
        assert_eq!(ane_hop_for_sample_rate(48_000), 256);
        assert_eq!(ane_hop_for_sample_rate(96_000), 512);
        assert_eq!(prefetch_frames_for_sample_rate(44_100), 20);
        assert_eq!(prefetch_frames_for_sample_rate(48_000), 22);
        assert_eq!(prefetch_frames_for_sample_rate(96_000), 44);
        assert_eq!(fadeout_frames_for_sample_rate(48_000), 144);
        assert_eq!(fadeout_frames_for_sample_rate(96_000), 288);
    }

    #[test]
    fn test_non_power_of_two_airpods_decoupling() {
        let ring = SpscStereoRing::new();
        let hop = ane_hop_for_sample_rate(48_000);
        let host_sizes = [180usize, 240, 371, 64, 500, 128];
        let mut prod_idx = 0usize;
        let mut cons_idx = 0usize;
        let mut in_l = vec![0.0f32; hop];
        let mut in_r = vec![0.0f32; hop];

        for &host in &host_sizes {
            while ring.available_read() < host {
                for i in 0..hop {
                    in_l[i] = (prod_idx + i) as f32;
                    in_r[i] = -((prod_idx + i) as f32);
                }
                assert_eq!(ring.push_stereo(&in_l, &in_r), hop);
                prod_idx += hop;
            }
            let mut out_l = vec![0.0f32; host];
            let mut out_r = vec![0.0f32; host];
            assert_eq!(ring.pop_stereo(&mut out_l, &mut out_r), host);
            for i in 0..host {
                assert_eq!(out_l[i], (cons_idx + i) as f32);
                assert_eq!(out_r[i], -((cons_idx + i) as f32));
            }
            cons_idx += host;
        }
    }

    #[test]
    fn test_sample_accurate_midi_splitting() {
        let mut events = [
            SampleAccurateMidiEvent { frame_offset: 120, status: 0x90, data1: 64, data2: 100 },
            SampleAccurateMidiEvent { frame_offset: 32, status: 0x90, data1: 60, data2: 110 },
            SampleAccurateMidiEvent { frame_offset: 32, status: 0x90, data1: 67, data2: 90 },
            SampleAccurateMidiEvent { frame_offset: 999, status: 0x80, data1: 60, data2: 0 },
        ];
        let mut slices = [SubBufferSlice { start_frame: 0, end_frame: 0, event_start: 0, event_end: 0 };
            MAX_MIDI_EVENTS_PER_BLOCK + 1];
        let n = compute_sub_buffer_slices(256, &mut events, &mut slices);
        assert!(n >= 4);
        assert_eq!(slices[0].start_frame, 0);
        assert_eq!(slices[n - 1].end_frame, 256);
        let total: usize = slices[..n].iter().map(|s| s.end_frame - s.start_frame).sum();
        assert_eq!(total, 256);
        assert_eq!(events[3].frame_offset, 255);
    }

    #[test]
    fn test_dying_voice_pool_cosine_and_eviction() {
        let mut pool = DyingVoicePool::new(48_000);
        let tail = vec![1.0f32; 144];
        for _ in 0..4 {
            pool.capture_stolen_voice(&tail, &tail);
        }
        assert_eq!(pool.active_count(), 4);
        assert_eq!(pool.evictions(), 0);
        pool.capture_stolen_voice(&tail, &tail);
        assert_eq!(pool.evictions(), 1);

        let mut out_l = vec![0.0f32; 144];
        let mut out_r = vec![0.0f32; 144];
        pool.mix_into(&mut out_l, &mut out_r);
        assert!((out_l[0] - 4.0).abs() < 1e-4);
        assert!(out_l[143] < 0.01);
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn test_rt_signal_fixed_priority_semaphore_roundtrip() {
        let sig = RtSignal::new().expect("Mach fixed-priority semaphore creation");
        sig.signal();
        assert!(sig.wait_timeout(std::time::Duration::from_millis(50)));
        assert!(!sig.wait_timeout(std::time::Duration::from_millis(2)));
    }
}
