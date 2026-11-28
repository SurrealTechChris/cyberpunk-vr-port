//! Eye-tracked foveation: unified 3D gaze filtering, 2 m vergence frustum projection, and dual-source selection
//! between OpenXR `XR_EXT_eye_gaze_interaction` (`cvr_xr::eye_gaze`) and the Bigscreen Beyond 2e
//! (`EyeTrackingMemmapData` shared memory).
//!
//! The Beyond shared-memory layout is undocumented (reverse engineered, checked 2026-11-10 on Utility 0.108.2):
//!   +0  float3 left-eye direction   +12 float3 right-eye direction   +24 float3 combined direction
//!   +36 float  (smoothing setting)  +40 int64  timestamp (Unix ms)   +48 int32  valid (1 = valid)
//! Directions are head-relative unit vectors: +x right, +y up, -z forward.
use core::ffi::{c_char, c_void};
use std::sync::Mutex;

use cvr_crt::{cpp_clamp, format, ptr, scan, Arg};
#[cfg(feature = "rust-build")]
use cvr_xr::eye_gaze::XrGazeSnapshot;

#[cfg(not(feature = "rust-build"))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct XrGazeSnapshot {
    pub extension_enabled: bool,
    pub instance_ready: bool,
    pub system_supported: bool,
    pub bound_checked: bool,
    pub bound_any: bool,
    pub sample_valid: bool,
    pub duplicate_sample: bool,
    pub test_active: bool,
    pub sample_seq: u64,
    pub sample_us: u64,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub valid_samples: u64,
}
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Memory::{
    MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, VirtualQuery, FILE_MAP_READ, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS,
};

#[cfg(feature = "rust-build")]
extern "C" {
    static CyberpunkVR_MainIsRightEye: i32;
}

const MAPPING_BYTES: usize = 52;
const RETRY_MS: u64 = 2000;
const STALE_MS: u64 = 350;
const XR_FRESH_US: u64 = 120_000;

pub const K_DEADBAND_DEG: f32 = 0.5;
pub const K_SACCADE_DEG: f32 = 2.5;
pub const K_BLINK_HOLD_US: u64 = 350_000;
pub const K_MAX_DUPLICATE_HOLD_US: u64 = 150_000;
pub const K_FIXATION_TAU_SEC: f32 = 0.080;
pub const K_DECAY_TAU_SEC: f32 = 0.150;
pub const K_DEFAULT_CONVERGENCE_M: f32 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GazeSource {
    None,
    OpenXr,
    Beyond,
}

impl GazeSource {
    pub fn as_str(self) -> &'static str {
        match self {
            GazeSource::None => "none",
            GazeSource::OpenXr => "openxr",
            GazeSource::Beyond => "beyond",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackingState {
    Unavailable,
    Unbound,
    Inactive,
    HoldingBlink,
    Active,
}

impl TrackingState {
    pub fn as_str(self) -> &'static str {
        match self {
            TrackingState::Unavailable => "unavailable",
            TrackingState::Unbound => "unbound",
            TrackingState::Inactive => "inactive",
            TrackingState::HoldingBlink => "holding_blink",
            TrackingState::Active => "active",
        }
    }
}

/// Tangents of a rendered eye window in the head/view frame: `left < right`, `down < up`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrustumTangents {
    pub left: f32,
    pub right: f32,
    pub down: f32,
    pub up: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Raw {
    left: [f32; 3],
    right: [f32; 3],
    combined: [f32; 3],
    smoothing: f32,
    timestamp: i64,
    valid: i32,
    _pad: i32,
}
const _: () = assert!(core::mem::offset_of!(Raw, timestamp) == 40 && core::mem::offset_of!(Raw, valid) == 48);

/// `xr_eye_tracked_foveation`, `xr_eye_gaze_smoothing`, `xr_eye_gaze_deadzone`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub enabled: i32,
    /// 0 = raw, 0.95 = very slow.
    pub smoothing: f32,
    /// Percent of the eye image the centre ignores.
    pub deadzone: f32,
}
const DEFAULTS: Settings = Settings { enabled: 0, smoothing: 0.50, deadzone: 1.5 };
impl Default for Settings {
    fn default() -> Self {
        DEFAULTS
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Status {
    pub mapped: bool,
    pub valid: bool,
    pub age_ms: f32,
    pub rate_hz: f32,
    /// Last held centre per eye, percent from the image centre (+x right, +y down).
    pub eye_x: [f32; 2],
    pub eye_y: [f32; 2],
    pub samples: u64,
    pub rejected: u64,
    pub source: GazeSource,
    pub state: TrackingState,
    pub blend: f32,
    pub valid_samples: u64,
    pub extension_enabled: bool,
    pub system_supported: bool,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            mapped: false,
            valid: false,
            age_ms: 0.0,
            rate_hz: 0.0,
            eye_x: [0.0; 2],
            eye_y: [0.0; 2],
            samples: 0,
            rejected: 0,
            source: GazeSource::None,
            state: TrackingState::Unavailable,
            blend: 0.0,
            valid_samples: 0,
            extension_enabled: false,
            system_supported: false,
        }
    }
}

/// Normalizes a 3D vector; returns `None` if non-finite or near-zero length.
pub fn normalize_vec3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return None;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || !(len_sq > 1e-10) {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

/// Projects a head-space gaze ray `(origin, dir)` into physical eye `eye` (`0 = left`, `1 = right`)
/// image-center percentage offsets (`+X` right, `+Y` down toward hands), using `convergence_meters`
/// vergence when positive (`0.0` projects `dir` directly for per-eye rays).
pub fn project_gaze_to_eye_percent(
    origin: [f32; 3],
    dir: [f32; 3],
    eye: usize,
    ipd_meters: f32,
    convergence_meters: f32,
    w: FrustumTangents,
) -> Option<(f32, f32)> {
    if eye > 1 {
        return None;
    }
    if !origin[0].is_finite() || !origin[1].is_finite() || !origin[2].is_finite() {
        return None;
    }
    let dir = normalize_vec3(dir)?;
    if dir[2] >= -0.1 {
        return None;
    }
    let span_x = w.right - w.left;
    let span_y = w.up - w.down;
    if !span_x.is_finite() || !span_y.is_finite() || !(span_x > 1e-4) || !(span_y > 1e-4) {
        return None;
    }

    let ipd = if ipd_meters.is_finite() && ipd_meters > 0.0 && ipd_meters < 0.2 {
        ipd_meters
    } else {
        0.064
    };
    let eye_x = if eye == 0 { -0.5 } else { 0.5 } * ipd;

    let ray = if convergence_meters.is_finite() && convergence_meters > 0.0 {
        let fix = [
            origin[0] + convergence_meters * dir[0],
            origin[1] + convergence_meters * dir[1],
            origin[2] + convergence_meters * dir[2],
        ];
        [fix[0] - eye_x, fix[1], fix[2]]
    } else {
        dir
    };
    if !(ray[2] < -0.05) {
        return None;
    }

    let tx = ray[0] / (-ray[2]);
    let ty = ray[1] / (-ray[2]);
    let u = (tx - w.left) / span_x;
    let v = (w.up - ty) / span_y;
    let x = (u - 0.5) * 100.0;
    let y = (v - 0.5) * 100.0;
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some((cpp_clamp(x, -50.0, 50.0), cpp_clamp(y, -50.0, 50.0)))
}

/// Clamps both gaze and fallback offsets to `[-limit, +limit]` before blending by `blend`,
/// so post-blink decay from a peripheral gaze moves immediately instead of sticking on the edge.
pub fn resolve_clamped_offset(gaze_percent: f32, fallback_percent: f32, max_abs_percent: f32, blend: f32) -> f32 {
    let limit = if max_abs_percent.is_finite() && max_abs_percent > 0.0 {
        max_abs_percent
    } else {
        0.0
    };
    let fb = cpp_clamp(if fallback_percent.is_finite() { fallback_percent } else { 0.0 }, -limit, limit);
    if !(blend > 0.0) || !gaze_percent.is_finite() {
        return fb;
    }
    let clamped_gaze = cpp_clamp(gaze_percent, -limit, limit);
    let t = cpp_clamp(blend, 0.0, 1.0);
    cpp_clamp(fb + (clamped_gaze - fb) * t, -limit, limit)
}

/// Velocity-adaptive fixation deadband + saccade pass-through + blink hold-and-decay 3D gaze filter.
#[derive(Clone, Copy, Debug)]
pub struct GazeFilter {
    has_valid: bool,
    dir: [f32; 3],
    origin: [f32; 3],
    last_distinct_us: u64,
    last_tick_us: u64,
    last_valid_us: u64,
    active_blend: f32,
    state: TrackingState,
}

impl Default for GazeFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl GazeFilter {
    pub const fn new() -> Self {
        Self {
            has_valid: false,
            dir: [0.0, 0.0, -1.0],
            origin: [0.0, 0.0, 0.0],
            last_distinct_us: 0,
            last_tick_us: 0,
            last_valid_us: 0,
            active_blend: 0.0,
            state: TrackingState::Inactive,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn update(&mut self, valid: bool, origin: [f32; 3], dir: [f32; 3], now_ms: u64) {
        self.update_us(valid, origin, dir, now_ms.saturating_mul(1000), false, DEFAULTS);
    }

    pub fn update_us(
        &mut self,
        valid: bool,
        origin: [f32; 3],
        dir: [f32; 3],
        now_us: u64,
        duplicate_sample: bool,
        settings: Settings,
    ) {
        let tick_dt_sec = if self.last_tick_us == 0 {
            0.0
        } else if now_us > self.last_tick_us {
            ((now_us - self.last_tick_us) as f32 * 1e-6).min(0.1)
        } else {
            0.0
        };
        self.last_tick_us = self.last_tick_us.max(now_us);

        let norm_dir = if valid && origin[0].is_finite() && origin[1].is_finite() && origin[2].is_finite() {
            normalize_vec3(dir).filter(|d| d[2] < -0.1)
        } else {
            None
        };
        let raw_usable = norm_dir.is_some();

        if raw_usable && duplicate_sample && self.has_valid {
            if self.state == TrackingState::Active
                && now_us >= self.last_distinct_us
                && (now_us - self.last_distinct_us) <= K_MAX_DUPLICATE_HOLD_US
            {
                self.last_valid_us = self.last_valid_us.max(now_us);
                self.active_blend = 1.0;
                return;
            }
            // Stale/frozen sampleTime (> 150 ms without a new hardware sample): fall through as unusable.
        }

        if !duplicate_sample {
            if let Some(dir) = norm_dir {
                if !self.has_valid {
                    self.dir = dir;
                    self.origin = origin;
                    self.has_valid = true;
                } else {
                    let sample_dt_sec = if self.last_distinct_us > 0 && now_us > self.last_distinct_us {
                        ((now_us - self.last_distinct_us) as f32 * 1e-6).min(0.1)
                    } else {
                        0.0
                    };
                    let dot = cpp_clamp(
                        self.dir[0] * dir[0] + self.dir[1] * dir[1] + self.dir[2] * dir[2],
                        -1.0,
                        1.0,
                    );
                    let delta_deg = dot.acos() * 57.2957795_f32;
                    let smoothing = if settings.smoothing.is_finite() { settings.smoothing } else { DEFAULTS.smoothing };
                    let deadzone = if settings.deadzone.is_finite() { settings.deadzone } else { DEFAULTS.deadzone };
                    let fixation_tau = (0.160 * smoothing).clamp(0.0, 0.300);
                    let deadband_deg = (deadzone / 3.0).clamp(0.0, 3.5);
                    let saccade_deg = deadband_deg + 2.0;
                    let slow_alpha = if fixation_tau <= 1e-5 {
                        1.0
                    } else {
                        1.0 - (-sample_dt_sec / fixation_tau).exp()
                    };
                    let t = cpp_clamp((delta_deg - deadband_deg) / (saccade_deg - deadband_deg), 0.0, 1.0);
                    let smooth = t * t * (3.0 - 2.0 * t);
                    let alpha = slow_alpha + (1.0 - slow_alpha) * smooth;

                    let next_dir = [
                        self.dir[0] + (dir[0] - self.dir[0]) * alpha,
                        self.dir[1] + (dir[1] - self.dir[1]) * alpha,
                        self.dir[2] + (dir[2] - self.dir[2]) * alpha,
                    ];
                    self.dir = normalize_vec3(next_dir).unwrap_or(dir);
                    for i in 0..3 {
                        self.origin[i] += (origin[i] - self.origin[i]) * alpha;
                    }
                }
                self.last_distinct_us = self.last_distinct_us.max(now_us);
                self.last_valid_us = self.last_valid_us.max(now_us);
                self.active_blend = 1.0;
                self.state = TrackingState::Active;
                return;
            }
        }

        if self.has_valid && now_us >= self.last_valid_us && (now_us - self.last_valid_us) <= K_BLINK_HOLD_US {
            self.active_blend = 1.0;
            self.state = TrackingState::HoldingBlink;
            return;
        }

        self.state = TrackingState::Inactive;
        self.active_blend *= (-tick_dt_sec / K_DECAY_TAU_SEC).exp();
        if self.active_blend < 0.001 {
            self.active_blend = 0.0;
            self.has_valid = false;
        }
    }

    pub fn state(&self) -> TrackingState {
        self.state
    }
    pub fn active_blend(&self) -> f32 {
        self.active_blend
    }
    pub fn has_direction(&self) -> bool {
        self.has_valid || self.active_blend > 0.0
    }
    pub fn direction(&self) -> [f32; 3] {
        self.dir
    }
    pub fn origin(&self) -> [f32; 3] {
        self.origin
    }
}

struct State {
    settings: Settings,
    /// Parsed from the ini during a poll, applied with the foveated settings (`None`: no gaze keys seen).
    pending: Option<Settings>,
    status: Status,
    mapping: HANDLE,
    view: *const u8,
    next_open: u64,
    last_change: u64,
    rate_window_start: u64,
    rate_count: u64,
    have_beyond_timestamp: bool,
    last_timestamp: i64,
    have_beyond_dir: bool,
    beyond_raw: Raw,
    source: GazeSource,
    direct_per_eye: bool,
    prev_direct_per_eye: bool,
    filters: [GazeFilter; 2],
    last_xr_seq: u64,
    prev_xr_test_active: bool,
    last_windows: [FrustumTangents; 2],
    have_last_windows: [bool; 2],
    logged_windows: bool,
}
// SAFETY: the mapping handle and view are only touched under the mutex.
unsafe impl Send for State {}

impl State {
    const fn new() -> Self {
        Self {
            settings: DEFAULTS,
            pending: None,
            status: Status {
                mapped: false,
                valid: false,
                age_ms: 0.0,
                rate_hz: 0.0,
                eye_x: [0.0; 2],
                eye_y: [0.0; 2],
                samples: 0,
                rejected: 0,
                source: GazeSource::None,
                state: TrackingState::Unavailable,
                blend: 0.0,
                valid_samples: 0,
                extension_enabled: false,
                system_supported: false,
            },
            mapping: core::ptr::null_mut(),
            view: core::ptr::null(),
            next_open: 0,
            last_change: 0,
            rate_window_start: 0,
            rate_count: 0,
            have_beyond_timestamp: false,
            last_timestamp: 0,
            have_beyond_dir: false,
            beyond_raw: Raw {
                left: [0.0; 3],
                right: [0.0; 3],
                combined: [0.0; 3],
                smoothing: 0.0,
                timestamp: 0,
                valid: 0,
                _pad: 0,
            },
            source: GazeSource::None,
            direct_per_eye: false,
            prev_direct_per_eye: false,
            filters: [GazeFilter::new(), GazeFilter::new()],
            last_xr_seq: 0,
            prev_xr_test_active: false,
            last_windows: [FrustumTangents { left: 0.0, right: 0.0, down: 0.0, up: 0.0 }; 2],
            have_last_windows: [false; 2],
            logged_windows: false,
        }
    }

    fn reset_tracking(&mut self) {
        self.filters = [GazeFilter::new(), GazeFilter::new()];
        self.source = GazeSource::None;
        self.direct_per_eye = false;
        self.prev_direct_per_eye = false;
        self.last_xr_seq = 0;
        self.prev_xr_test_active = false;
        self.status.valid = false;
        self.status.blend = 0.0;
        self.status.source = GazeSource::None;
        self.status.state = TrackingState::Unavailable;
    }

    fn close(&mut self) {
        // SAFETY: our own mapping and view, or null.
        unsafe {
            if !self.view.is_null() {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view as *mut c_void });
            }
            if !self.mapping.is_null() {
                CloseHandle(self.mapping);
            }
        }
        self.view = core::ptr::null();
        self.mapping = core::ptr::null_mut();
        self.status.mapped = false;
        self.have_beyond_dir = false;
    }

    fn beyond_should_reopen(&self, raw_ok: bool, now_ms: u64) -> bool {
        self.status.mapped && (!raw_ok || now_ms.saturating_sub(self.last_change) > 3_000)
    }

    fn open(&mut self, now: u64) -> bool {
        if !self.view.is_null() {
            return true;
        }
        if now < self.next_open {
            return false;
        }
        self.next_open = now + RETRY_MS;
        let name: Vec<u16> = "EyeTrackingMemmapData\0".encode_utf16().collect();
        // SAFETY: a read-only open of a named mapping; every pointer checked.
        unsafe {
            self.mapping = OpenFileMappingW(FILE_MAP_READ, 0, name.as_ptr());
            if self.mapping.is_null() {
                self.have_beyond_timestamp = false;
                return false;
            }
            let view = MapViewOfFile(self.mapping, FILE_MAP_READ, 0, 0, 0);
            if view.Value.is_null() {
                CloseHandle(self.mapping);
                self.mapping = core::ptr::null_mut();
                return false;
            }
            self.view = view.Value as *const u8;
            let mut info: MEMORY_BASIC_INFORMATION = core::mem::zeroed();
            if VirtualQuery(self.view as *const c_void, &mut info, core::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0
                || info.RegionSize < MAPPING_BYTES
            {
                self.close();
                return false;
            }
            self.status.mapped = true;
            self.last_change = now;
            log(&std::format!(
                "[eye-gaze] reading Bigscreen eye tracking (EyeTrackingMemmapData, {} bytes)\n",
                info.RegionSize
            ));
        }
        true
    }

    /// Read twice and keep the copy only when both agree: the writer does not lock.
    fn read_raw(&self) -> Option<Raw> {
        for _ in 0..3 {
            let (mut a, mut b) = (Raw::default(), Raw::default());
            // SAFETY: the view is at least MAPPING_BYTES long (checked at open); volatile byte reads of shared memory.
            unsafe {
                let (pa, pb) = (&mut a as *mut Raw as *mut u8, &mut b as *mut Raw as *mut u8);
                for i in 0..MAPPING_BYTES {
                    *pa.add(i) = core::ptr::read_volatile(self.view.add(i));
                }
                for i in 0..MAPPING_BYTES {
                    *pb.add(i) = core::ptr::read_volatile(self.view.add(i));
                }
                if core::slice::from_raw_parts(pa, MAPPING_BYTES) == core::slice::from_raw_parts(pb, MAPPING_BYTES) {
                    return Some(a);
                }
            }
        }
        None
    }
}

static STATE: Mutex<State> = Mutex::new(State::new());
fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|p| p.into_inner())
}
fn tick_ms() -> u64 {
    // SAFETY: a plain clock read.
    unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() }
}
fn log(text: &str) {
    cvr_host::log::write(text);
}

fn usable(v: &[f32; 3]) -> bool {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    n.is_finite() && (n - 1.0).abs() < 0.05 && v[2] < -0.2 // unit length, pointing forward
}

/// The tangents of the image the engine renders for runtime eye `eye`: the asymmetric eye
/// window when the port renders one, otherwise the symmetric game frustum.
#[cfg(not(feature = "rust-build"))]
fn rendered_window(_eye: usize) -> Option<FrustumTangents> {
    None
}
#[cfg(feature = "rust-build")]
fn rendered_window(eye: usize) -> Option<FrustumTangents> {
    let asym = if crate::eye_windows::projection_active() { crate::eye_windows::eye_windows(true) } else { None };
    let w = match asym {
        Some(w) => FrustumTangents { left: w[eye].l, right: w[eye].r, down: w[eye].d, up: w[eye].u },
        None => {
            let (h, v) = (crate::vr_core_settings::GetGameRenderFovDeg(), crate::vr_core_settings::GetGameRenderVerticalFovDeg());
            if !(h > 1.0 && h < 170.0 && v > 1.0 && v < 179.0) {
                return None;
            }
            let (tx, ty) = ((h * 0.5).to_radians().tan(), (v * 0.5).to_radians().tan());
            FrustumTangents { left: -tx, right: tx, down: -ty, up: ty }
        }
    };
    (w.left < w.right && w.down < w.up && w.left < 0.0 && w.right > 0.0 && w.up > 0.0 && w.down < 0.0).then_some(w)
}

pub fn normalize(mut s: Settings) -> Settings {
    s.enabled = (s.enabled != 0) as i32;
    s.smoothing = if s.smoothing.is_finite() { cpp_clamp(s.smoothing, 0.0, 0.95) } else { DEFAULTS.smoothing };
    s.deadzone = if s.deadzone.is_finite() { cpp_clamp(s.deadzone, 0.0, 10.0) } else { DEFAULTS.deadzone };
    s
}
pub fn get_settings() -> Settings {
    state().settings
}
pub fn set_settings(s: Settings) {
    let s = normalize(s);
    let mut g = state();
    if g.settings.enabled != s.enabled {
        log(&std::format!("[eye-gaze] eye-tracked foveation {}\n", if s.enabled != 0 { "on" } else { "off" }));
        if s.enabled == 0 {
            g.reset_tracking();
        }
    }
    g.settings = s;
}
pub fn set_enabled(enabled: bool) {
    let mut g = state();
    let next = enabled as i32;
    if g.settings.enabled != next {
        log(&std::format!("[eye-gaze] eye-tracked foveation {}\n", if enabled { "on" } else { "off" }));
        if !enabled {
            g.reset_tracking();
        }
    }
    g.settings.enabled = next;
}
pub fn get_status() -> Status {
    state().status
}
pub fn status() -> Status {
    get_status()
}

/// Seeds pending gaze settings with `DEFAULTS` before an INI parse pass so removed keys revert cleanly.
pub fn seed_pending() {
    state().pending = Some(DEFAULTS);
}

/// One ini line into the pending gaze settings (started from the current ones); false when it is not a gaze key.
///
/// # Safety
/// `line` is a C string.
pub unsafe fn parse_setting(line: *const c_char) -> bool {
    let mut g = state();
    let mut s = g.pending.unwrap_or(g.settings);
    let (mut number, mut amount) = (0i32, 0f32);
    // SAFETY: the caller's line; each field converted into its own type.
    let hit = unsafe {
        if scan(line, c"xr_eye_tracked_foveation = %d", &[ptr(&mut number)]) == 1
            || scan(line, c"xr_foveated_eye_tracked = %d", &[ptr(&mut number)]) == 1
        {
            s.enabled = number;
            true
        } else if scan(line, c"xr_eye_gaze_smoothing = %f", &[ptr(&mut amount)]) == 1 {
            s.smoothing = amount;
            true
        } else if scan(line, c"xr_eye_gaze_deadzone = %f", &[ptr(&mut amount)]) == 1 {
            s.deadzone = amount;
            true
        } else {
            false
        }
    };
    if hit {
        g.pending = Some(s);
    }
    hit
}
/// The settings parsed since the last poll, applied (no gaze keys in the file: unchanged).
pub fn apply_pending() {
    let pending = state().pending.take();
    if let Some(s) = pending {
        set_settings(s);
    }
}
pub fn settings_text(s: Settings) -> std::ffi::CString {
    let s = normalize(s);
    format(
        c"xr_eye_tracked_foveation=%d\nxr_eye_gaze_smoothing=%.2f\nxr_eye_gaze_deadzone=%.2f\n",
        &[Arg::I(s.enabled), Arg::F(s.smoothing as f64), Arg::F(s.deadzone as f64)],
    )
}
/// # Safety
/// `file` is an open C runtime FILE.
pub unsafe fn write_settings(file: *mut c_void) {
    // SAFETY: the caller's FILE.
    unsafe { cvr_crt::fputs_to(file, &settings_text(get_settings())) };
}

fn tick_with_inputs(
    g: &mut State,
    now_us: u64,
    now_ms: u64,
    xr_snap: &XrGazeSnapshot,
    beyond_probe: impl FnOnce(&mut State, u64) -> Option<Raw>,
    windows: [Option<FrustumTangents>; 2],
    ipd_meters: f32,
) {
    g.status.extension_enabled = xr_snap.extension_enabled;
    g.status.system_supported = xr_snap.system_supported;

    if g.settings.enabled == 0 {
        g.reset_tracking();
        g.status.valid_samples = xr_snap.valid_samples;
        return;
    }

    for (eye, w) in windows.iter().enumerate() {
        if let Some(w) = *w {
            g.last_windows[eye] = w;
            g.have_last_windows[eye] = true;
            if !g.logged_windows && eye == 0 {
                g.logged_windows = true;
                log(&std::format!(
                    "[eye-gaze] eye window tangents l={:.3} r={:.3} u={:.3} d={:.3}\n",
                    w.left, w.right, w.up, w.down
                ));
            }
        }
    }

    let settings = g.settings;
    if g.prev_xr_test_active != xr_snap.test_active {
        g.filters = [GazeFilter::new(), GazeFilter::new()];
        g.last_xr_seq = 0;
        g.prev_xr_test_active = xr_snap.test_active;
    }
    let xr_fresh_window = xr_snap.sample_valid && now_us.saturating_sub(xr_snap.sample_us) <= XR_FRESH_US;
    let xr_dup = xr_snap.sample_seq == g.last_xr_seq || xr_snap.duplicate_sample;
    let xr_has_fresh = xr_fresh_window && !xr_dup;
    let xr_continuing = g.source == GazeSource::OpenXr
        && (xr_snap.bound_any || xr_snap.test_active)
        && g.filters[0].has_direction();

    if xr_has_fresh || xr_continuing {
        if g.source != GazeSource::OpenXr {
            g.filters = [GazeFilter::new(), GazeFilter::new()];
            g.source = GazeSource::OpenXr;
            g.direct_per_eye = false;
            g.prev_direct_per_eye = false;
        }
        if xr_fresh_window {
            if !xr_dup {
                g.last_xr_seq = xr_snap.sample_seq;
            }
            g.filters[0].update_us(true, xr_snap.origin, xr_snap.dir, now_us, xr_dup, settings);
        } else {
            g.filters[0].update_us(false, [0.0; 3], [0.0, 0.0, -1.0], now_us, false, settings);
        }
        g.status.valid_samples = xr_snap.valid_samples;
    } else {
        let beyond_raw = beyond_probe(g, now_ms);
        let mut beyond_fresh = false;
        if let Some(raw) = beyond_raw {
            if !g.have_beyond_timestamp || raw.timestamp != g.last_timestamp {
                g.have_beyond_timestamp = true;
                g.last_timestamp = raw.timestamp;
                g.last_change = now_ms;
                g.rate_count += 1;
                if raw.valid == 1 && usable(&raw.combined) {
                    g.beyond_raw = raw;
                    g.have_beyond_dir = true;
                    g.status.samples += 1;
                    beyond_fresh = true;
                } else {
                    g.have_beyond_dir = false;
                    g.status.rejected += 1;
                }
            }
            if now_ms.saturating_sub(g.rate_window_start) >= 1000 {
                let elapsed = now_ms.saturating_sub(g.rate_window_start).max(1);
                g.status.rate_hz = g.rate_count as f32 * 1000.0 / elapsed as f32;
                g.rate_count = 0;
                g.rate_window_start = now_ms;
            }
            g.status.age_ms = now_ms.saturating_sub(g.last_change) as f32;
        }

        let beyond_usable = g.have_beyond_dir && now_ms.saturating_sub(g.last_change) <= STALE_MS;
        let beyond_continuing = g.source == GazeSource::Beyond && g.filters[0].has_direction();

        if beyond_usable || beyond_continuing {
            if g.source != GazeSource::Beyond {
                g.filters = [GazeFilter::new(), GazeFilter::new()];
                g.source = GazeSource::Beyond;
                g.direct_per_eye = false;
                g.prev_direct_per_eye = false;
            }
            if beyond_usable {
                let raw = g.beyond_raw;
                let next_direct = usable(&raw.left) && usable(&raw.right);
                if next_direct != g.prev_direct_per_eye {
                    if next_direct {
                        g.filters[1] = g.filters[0];
                    } else {
                        g.filters[1].reset();
                    }
                    g.prev_direct_per_eye = next_direct;
                }
                g.direct_per_eye = next_direct;
                if next_direct {
                    g.filters[0].update_us(true, [0.0; 3], raw.left, now_us, !beyond_fresh, settings);
                    g.filters[1].update_us(true, [0.0; 3], raw.right, now_us, !beyond_fresh, settings);
                } else {
                    g.filters[0].update_us(true, [0.0; 3], raw.combined, now_us, !beyond_fresh, settings);
                }
            } else {
                g.filters[0].update_us(false, [0.0; 3], [0.0, 0.0, -1.0], now_us, false, settings);
                if g.direct_per_eye {
                    g.filters[1].update_us(false, [0.0; 3], [0.0, 0.0, -1.0], now_us, false, settings);
                }
            }
            g.status.valid_samples = g.status.samples;
        } else {
            if g.source == GazeSource::OpenXr && g.filters[0].has_direction() {
                g.filters[0].update_us(false, [0.0; 3], [0.0, 0.0, -1.0], now_us, false, settings);
            }
            g.status.valid_samples = xr_snap.valid_samples;
        }
    }

    if !g.filters[0].has_direction() {
        if g.prev_direct_per_eye {
            g.filters[1].reset();
            g.prev_direct_per_eye = false;
        }
        g.source = GazeSource::None;
        g.direct_per_eye = false;
        g.status.valid = false;
        g.status.blend = 0.0;
        g.status.source = GazeSource::None;
        g.status.state = if g.status.mapped {
            TrackingState::Inactive
        } else if xr_snap.extension_enabled
            && xr_snap.instance_ready
            && (xr_snap.system_supported || xr_snap.bound_any)
        {
            if xr_snap.system_supported && xr_snap.bound_checked && !xr_snap.bound_any {
                TrackingState::Unbound
            } else {
                TrackingState::Inactive
            }
        } else {
            TrackingState::Unavailable
        };
        return;
    }

    if !g.have_last_windows[0] || !g.have_last_windows[1] {
        g.status.valid = false;
        g.status.blend = 0.0;
        g.status.source = g.source;
        g.status.state = TrackingState::Inactive;
        return;
    }

    for eye in 0..2 {
        let (filter, conv) = if g.direct_per_eye {
            (&g.filters[eye], 0.0)
        } else {
            (&g.filters[0], K_DEFAULT_CONVERGENCE_M)
        };
        let Some((ox, oy)) = project_gaze_to_eye_percent(
            filter.origin(),
            filter.direction(),
            eye,
            ipd_meters,
            conv,
            g.last_windows[eye],
        ) else {
            g.status.valid = false;
            g.status.blend = 0.0;
            g.status.source = g.source;
            g.status.state = TrackingState::Inactive;
            return;
        };
        g.status.eye_x[eye] = ox;
        g.status.eye_y[eye] = oy;
    }

    g.status.source = g.source;
    g.status.state = g.filters[0].state();
    g.status.blend = g.filters[0].active_blend();
    g.status.valid = g.status.blend > 0.0;
}

fn now_us() -> u64 {
    use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    let (mut t, mut f) = (0i64, 0i64);
    // SAFETY: plain out-parameters.
    unsafe {
        QueryPerformanceFrequency(&mut f);
        QueryPerformanceCounter(&mut t);
    }
    if f <= 0 || t <= 0 {
        return 0;
    }
    let whole = (t / f) as u64;
    let rem = (t % f) as u64;
    whole.saturating_mul(1_000_000).saturating_add(rem.saturating_mul(1_000_000) / f as u64)
}

#[cfg(feature = "rust-build")]
fn live_xr_snapshot() -> XrGazeSnapshot {
    cvr_xr::eye_gaze::snapshot()
}
#[cfg(not(feature = "rust-build"))]
fn live_xr_snapshot() -> XrGazeSnapshot {
    XrGazeSnapshot::default()
}

#[cfg(feature = "rust-build")]
fn live_ipd() -> f32 {
    cvr_xr::runtime_info::RUNTIME.ipd.load()
}
#[cfg(not(feature = "rust-build"))]
fn live_ipd() -> f32 {
    0.064
}

/// Once per game Present: read the newest OpenXR or Bigscreen Beyond sample and advance 3D filtering.
pub fn tick() {
    let now_us = now_us();
    let now_ms = tick_ms();
    let xr_snap = live_xr_snapshot();
    let ipd = live_ipd();
    let windows = [rendered_window(0), rendered_window(1)];
    let mut g = state();
    tick_with_inputs(
        &mut g,
        now_us,
        now_ms,
        &xr_snap,
        |s, ms| {
            if !s.open(ms) {
                return None;
            }
            let raw = s.read_raw();
            if s.beyond_should_reopen(raw.is_some(), ms) {
                s.close();
                s.next_open = ms + RETRY_MS;
                return None;
            }
            raw
        },
        windows,
        ipd,
    );
}

/// Resolves the placed foveation centre for physical `eye`, clamping both gaze and fallback to
/// `[-max_abs_x, +max_abs_x]` / `[-max_abs_y, +max_abs_y]` before blending. Returns `(out_x, out_y, active)`.
///
/// When `enabled == 0` or `blend <= 0.0`, returns `(clamped_fb_x, clamped_fb_y, false)`.
/// When `Active` (`blend == 1.0`), returns `(clamped_gaze_x, clamped_gaze_y, true)` with zero fallback bias.
pub fn resolve_eye_offsets(
    eye: usize,
    fallback_x: f32,
    fallback_y: f32,
    max_abs_x: f32,
    max_abs_y: f32,
) -> (f32, f32, bool) {
    let fb_x = resolve_clamped_offset(fallback_x, fallback_x, max_abs_x, 0.0);
    let fb_y = resolve_clamped_offset(fallback_y, fallback_y, max_abs_y, 0.0);
    if eye > 1 {
        return (fb_x, fb_y, false);
    }
    let g = state();
    if g.settings.enabled == 0 || !(g.status.blend > 0.0) {
        return (fb_x, fb_y, false);
    }
    let out_x = resolve_clamped_offset(g.status.eye_x[eye], fallback_x, max_abs_x, g.status.blend);
    let out_y = resolve_clamped_offset(g.status.eye_y[eye], fallback_y, max_abs_y, g.status.blend);
    (out_x, out_y, true)
}

/// Where the user is looking in runtime eye `eye` (0 left, 1 right), as a percent offset of that eye's rendered image
/// from its centre (+x right, +y down). `None` when eye tracking is off or no active/decaying gaze exists.
pub fn eye_offset_percent(eye: usize) -> Option<(f32, f32)> {
    if eye > 1 {
        return None;
    }
    let g = state();
    if g.settings.enabled == 0 || !(g.status.blend > 0.0) {
        return None;
    }
    let ox = resolve_clamped_offset(g.status.eye_x[eye], 0.0, 50.0, g.status.blend);
    let oy = resolve_clamped_offset(g.status.eye_y[eye], 0.0, 50.0, g.status.blend);
    Some((ox, oy))
}

/// Maps foveated DLSS / VRS view index (`stereo_eye >= 0` for engine stereo, else `view_eye` via
/// `CyberpunkVR_MainIsRightEye`, which AFW/OSR also updates per frame) to physical OpenXR eye (`0` left, `1` right).
pub fn runtime_eye(stereo_eye: i32, view_eye: usize) -> usize {
    if stereo_eye >= 0 {
        return (stereo_eye as usize) & 1;
    }
    #[cfg(feature = "rust-build")]
    // SAFETY: an export of the plugin, alive for the process.
    let main_right = unsafe { core::ptr::read_volatile(&raw const CyberpunkVR_MainIsRightEye) } != 0;
    #[cfg(not(feature = "rust-build"))]
    let main_right = false;
    if ((view_eye & 1) == 0) == main_right { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn sym_window() -> FrustumTangents {
        FrustumTangents { left: -1.0, right: 1.0, down: -1.0, up: 1.0 }
    }

    fn reset_global() {
        let mut g = state();
        *g = State::new();
    }

    #[test]
    fn rejects_backward_and_non_unit() {
        assert!(usable(&[0.0, 0.0, -1.0]));
        assert!(!usable(&[0.0, 0.0, 1.0]));
        assert!(!usable(&[0.0, 0.0, -0.5]));
        assert!(!usable(&[f32::NAN, 0.0, -1.0]));
    }

    #[test]
    fn normalizes() {
        let s = normalize(Settings { enabled: 5, smoothing: 2.0, deadzone: f32::NAN });
        assert_eq!(s, Settings { enabled: 1, smoothing: 0.95, deadzone: 1.5 });
    }

    #[test]
    fn vergence_2m_and_asymmetric_frustum_projection() {
        // Straight ahead cyclopean ray at 2 m converges inward slightly in each eye:
        // left eye is at x = -0.032, so fix.x - eye_x = +0.032 at z = -2.0 -> tx = +0.016.
        let w = FrustumTangents { left: -1.2, right: 0.8, down: -1.0, up: 1.0 };
        let (lx, ly) = project_gaze_to_eye_percent([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0, 0.064, 2.0, w).unwrap();
        // span_x = 2.0; u = (0.016 - (-1.2)) / 2.0 = 0.608 -> x = (0.608 - 0.5) * 100 = +10.8%
        assert!((lx - 10.8).abs() < 0.05, "lx={lx}");
        assert!(ly.abs() < 1e-4, "ly={ly}");

        // Right eye is at x = +0.032, so tx = -0.016 in right eye with symmetric window.
        let (rx, ry) = project_gaze_to_eye_percent([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 1, 0.064, 2.0, sym_window()).unwrap();
        // tx = -0.016 -> u = (-0.016 - (-1.0))/2.0 = 0.492 -> x = -0.8%
        assert!((rx - (-0.8)).abs() < 0.05, "rx={rx}");
        assert!(ry.abs() < 1e-4, "ry={ry}");

        // Per-eye direct ray (convergence_meters = 0.0) omits synthetic IPD vergence.
        let (dx, dy) = project_gaze_to_eye_percent([0.0, 0.0, 0.0], [0.2, -0.3, -1.0], 0, 0.064, 0.0, sym_window()).unwrap();
        assert!((dx - 10.0).abs() < 0.05, "dx={dx}");
        // ty = -0.3 -> v = (1.0 - (-0.3))/2.0 = 0.65 -> y = +15.0% (+Y down)
        assert!((dy - 15.0).abs() < 0.05, "dy={dy}");
    }

    #[test]
    fn gaze_filter_fixation_vs_saccade_and_blink_hold_decay() {
        let mut f = GazeFilter::new();
        // Seed straight ahead
        f.update_us(true, [0.0; 3], [0.0, 0.0, -1.0], 10_000, false, DEFAULTS);
        assert_eq!(f.state(), TrackingState::Active);
        assert_eq!(f.active_blend(), 1.0);

        // Tiny fixation jitter (0.3 deg <= 0.5 deg deadband) -> slow EMA (tau = 80 ms)
        let small_rad = 0.3_f32.to_radians();
        f.update_us(true, [0.0; 3], [small_rad.sin(), 0.0, -small_rad.cos()], 21_000, false, DEFAULTS);
        assert!(f.direction()[0] > 0.0 && f.direction()[0] < small_rad.sin() * 0.3);

        // Large saccade (10 deg >= 2.5 deg) -> immediate pass-through
        let big_rad = 10.0_f32.to_radians();
        let big_dir = [big_rad.sin(), 0.0, -big_rad.cos()];
        f.update_us(true, [0.0; 3], big_dir, 32_000, false, DEFAULTS);
        assert!((f.direction()[0] - big_dir[0]).abs() < 1e-4);

        // Duplicate sample held cleanly up to 150 ms (170_000 - 32_000 = 138_000 <= 150_000)
        f.update_us(true, [0.0; 3], big_dir, 170_000, true, DEFAULTS);
        assert_eq!(f.state(), TrackingState::Active);
        assert_eq!(f.active_blend(), 1.0);

        // Stale duplicate sample past 150 ms transitions to HoldingBlink (last_valid_us was 170_000)
        f.update_us(true, [0.0; 3], big_dir, 190_000, true, DEFAULTS);
        assert_eq!(f.state(), TrackingState::HoldingBlink);
        assert_eq!(f.active_blend(), 1.0);

        // Still HoldingBlink up to 350 ms after last_valid_us (170_000 + 350_000 = 520_000)
        f.update_us(false, [0.0; 3], [0.0, 0.0, -1.0], 510_000, false, DEFAULTS);
        assert_eq!(f.state(), TrackingState::HoldingBlink);
        assert_eq!(f.active_blend(), 1.0);

        // Past 350 ms -> Inactive and exponential decay (tau = 150 ms)
        f.update_us(false, [0.0; 3], [0.0, 0.0, -1.0], 590_000, false, DEFAULTS);
        assert_eq!(f.state(), TrackingState::Inactive);
        assert!(f.active_blend() > 0.4 && f.active_blend() < 0.8, "blend={}", f.active_blend());
        assert!(f.has_direction());

        // Decays down to 0 over enough time
        let mut t = 590_000;
        for _ in 0..30 {
            t += 100_000;
            f.update_us(false, [0.0; 3], [0.0, 0.0, -1.0], t, false, DEFAULTS);
        }
        assert_eq!(f.active_blend(), 0.0);
        assert!(!f.has_direction());
    }

    #[test]
    fn gaze_filter_respects_smoothing_and_deadzone_settings() {
        let mut raw_filter = GazeFilter::new();
        let raw_settings = Settings { enabled: 1, smoothing: 0.0, deadzone: 0.0 };
        raw_filter.update_us(true, [0.0; 3], [0.0, 0.0, -1.0], 10_000, false, raw_settings);
        let small_rad = 0.3_f32.to_radians();
        let small_dir = [small_rad.sin(), 0.0, -small_rad.cos()];
        raw_filter.update_us(true, [0.0; 3], small_dir, 21_000, false, raw_settings);
        assert!((raw_filter.direction()[0] - small_dir[0]).abs() < 1e-6, "expected alpha==1.0");

        let mut default_filter = GazeFilter::new();
        default_filter.update_us(true, [0.0; 3], [0.0, 0.0, -1.0], 10_000, false, DEFAULTS);
        default_filter.update_us(true, [0.0; 3], small_dir, 21_000, false, DEFAULTS);
        assert!(
            default_filter.direction()[0] > 0.0 && default_filter.direction()[0] < small_dir[0] * 0.3,
            "expected fixation smoothing under DEFAULTS"
        );
    }

    #[test]
    fn resolve_eye_offsets_clamps_before_blend_and_has_zero_additive_bias() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        set_enabled(true);

        // Simulate active OpenXR gaze at (0, 0, -1) with cached symmetric windows
        let snap = XrGazeSnapshot {
            extension_enabled: true,
            instance_ready: true,
            system_supported: true,
            bound_checked: true,
            bound_any: true,
            sample_valid: true,
            duplicate_sample: false,
            test_active: false,
            sample_seq: 1,
            sample_us: 100_000,
            origin: [0.0; 3],
            dir: [0.0, 0.5, -1.0], // +0.5 tanY -> -25% Y in symmetric +/-1 window
            valid_samples: 1,
        };
        {
            let mut g = state();
            tick_with_inputs(
                &mut g,
                100_000,
                100,
                &snap,
                |_, _| None,
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert_eq!(g.status.state, TrackingState::Active);
            assert_eq!(g.status.source, GazeSource::OpenXr);
            assert_eq!(g.status.blend, 1.0);
        }

        // Fallback has -10.0% Y default; when Active (blend == 1.0), resolved Y must NOT add -10.0%!
        let (ox, oy, active) = resolve_eye_offsets(0, 0.0, -10.0, 15.0, 17.5);
        assert!(active);
        assert!(ox.abs() < 2.0, "ox={ox}");
        // Gaze is at -25% Y, clamped to max_abs_y = 17.5% -> -17.5%, NOT -27.5% or -17.5-10!
        assert!((oy - (-17.5)).abs() < 0.01, "oy={oy}");

        // And resolve_clamped_offset decays smoothly from -17.5 toward fallback -10.0 (not from -25.0 stuck at edge)
        let mid = resolve_clamped_offset(-25.0, -10.0, 17.5, 0.5);
        assert!((mid - (-13.75)).abs() < 0.01, "mid={mid}");

        // When disabled, returns clamped fallback and active=false
        set_enabled(false);
        let (fx, fy, f_active) = resolve_eye_offsets(0, 20.0, -10.0, 15.0, 17.5);
        assert!(!f_active);
        assert_eq!((fx, fy), (15.0, -10.0));
        reset_global();
    }

    #[test]
    fn dual_source_prefers_openxr_and_falls_back_to_beyond_and_reports_states() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        set_enabled(true);

        // 1. Unbound OpenXR without Beyond (only when system supports eye gaze)
        let unbound_xr = XrGazeSnapshot {
            extension_enabled: true,
            instance_ready: true,
            system_supported: true,
            bound_checked: true,
            bound_any: false,
            ..Default::default()
        };
        {
            let mut g = state();
            tick_with_inputs(&mut g, 10_000, 10, &unbound_xr, |_, _| None, [Some(sym_window()), Some(sym_window())], 0.064);
            assert_eq!(g.status.state, TrackingState::Unbound);
            assert_eq!(g.status.source, GazeSource::None);
        }

        // 2. Beyond drives per-eye rays without synthetic vergence when OpenXR has no sample
        let beyond = Raw {
            left: [0.2, 0.0, -0.9797959],
            right: [-0.2, 0.0, -0.9797959],
            combined: [0.0, 0.0, -1.0],
            smoothing: 0.0,
            timestamp: 1000,
            valid: 1,
            _pad: 0,
        };
        {
            let mut g = state();
            g.status.mapped = true;
            tick_with_inputs(
                &mut g,
                20_000,
                20,
                &unbound_xr,
                |_, _| Some(beyond),
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert_eq!(g.status.source, GazeSource::Beyond);
            assert_eq!(g.status.state, TrackingState::Active);
            assert!(g.status.eye_x[0] > 9.0 && g.status.eye_x[1] < -9.0);
        }

        // 3. Stale Beyond beyond 350 ms transitions through blink hold and decay, then mapped -> Inactive
        {
            let mut g = state();
            let mut t_us = 20_000u64;
            let mut t_ms = 20u64;
            for _ in 0..35 {
                t_us += 100_000;
                t_ms += 100;
                tick_with_inputs(
                    &mut g,
                    t_us,
                    t_ms,
                    &unbound_xr,
                    |_, _| Some(beyond),
                    [None, None],
                    0.064,
                );
            }
            assert_eq!(g.status.state, TrackingState::Inactive);
            assert_eq!(g.status.source, GazeSource::None);
            assert_eq!(g.status.blend, 0.0);
        }

        reset_global();
    }

    #[test]
    fn non_eye_tracked_headset_reports_unavailable_not_unbound() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        set_enabled(true);

        let no_hw_xr = XrGazeSnapshot {
            extension_enabled: true,
            instance_ready: true,
            system_supported: false,
            bound_checked: true,
            bound_any: false,
            ..Default::default()
        };
        {
            let mut g = state();
            tick_with_inputs(&mut g, 10_000, 10, &no_hw_xr, |_, _| None, [Some(sym_window()), Some(sym_window())], 0.064);
            assert_eq!(g.status.state, TrackingState::Unavailable);
        }

        let supported_unbound_xr = XrGazeSnapshot {
            system_supported: true,
            ..no_hw_xr
        };
        {
            let mut g = state();
            tick_with_inputs(
                &mut g,
                20_000,
                20,
                &supported_unbound_xr,
                |_, _| None,
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert_eq!(g.status.state, TrackingState::Unbound);
        }

        reset_global();
    }

    #[test]
    fn seed_pending_resets_deleted_ini_keys_on_hot_reload() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();

        set_settings(Settings { enabled: 1, smoothing: 0.25, deadzone: 3.0 });
        assert_eq!(get_settings(), Settings { enabled: 1, smoothing: 0.25, deadzone: 3.0 });

        // Hot-reload where user removed all xr_eye_* lines from vrport.ini
        seed_pending();
        apply_pending();
        assert_eq!(get_settings(), DEFAULTS);

        reset_global();
    }

    #[test]
    fn beyond_direct_per_eye_transition_and_frozen_reopen() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        set_enabled(true);

        let xr_none = XrGazeSnapshot::default();
        // Start with combined-only Beyond sample (direct_per_eye = false)
        let combined_only = Raw {
            left: [0.0; 3],
            right: [0.0; 3],
            combined: [0.2, 0.0, -0.9797959],
            smoothing: 0.0,
            timestamp: 100,
            valid: 1,
            _pad: 0,
        };
        {
            let mut g = state();
            g.status.mapped = true;
            tick_with_inputs(
                &mut g,
                10_000,
                100,
                &xr_none,
                |_, _| Some(combined_only),
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert!(!g.direct_per_eye);
            assert!(!g.beyond_should_reopen(true, 3_100));
            assert!(g.beyond_should_reopen(true, 3_101));
            assert!(g.beyond_should_reopen(false, 100));
        }

        // Transition false -> true seeds filters[1] from filters[0]
        let per_eye = Raw {
            left: [0.2, 0.0, -0.9797959],
            right: [-0.2, 0.0, -0.9797959],
            combined: [0.0, 0.0, -1.0],
            smoothing: 0.0,
            timestamp: 101,
            valid: 1,
            _pad: 0,
        };
        {
            let mut g = state();
            tick_with_inputs(
                &mut g,
                20_000,
                110,
                &xr_none,
                |_, _| Some(per_eye),
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert!(g.direct_per_eye);
            assert!(g.prev_direct_per_eye);
            assert!(g.filters[1].has_direction());
        }

        // Transition true -> false resets filters[1]
        let combined_again = Raw { timestamp: 102, ..combined_only };
        {
            let mut g = state();
            tick_with_inputs(
                &mut g,
                30_000,
                120,
                &xr_none,
                |_, _| Some(combined_again),
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert!(!g.direct_per_eye);
            assert!(!g.prev_direct_per_eye);
            assert!(!g.filters[1].has_direction());
        }

        reset_global();
    }

    #[test]
    fn openxr_unbind_decays_to_unbound_without_sticking() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        set_enabled(true);

        let active_xr = XrGazeSnapshot {
            extension_enabled: true,
            instance_ready: true,
            system_supported: true,
            bound_checked: true,
            bound_any: true,
            sample_valid: true,
            duplicate_sample: false,
            test_active: false,
            sample_seq: 1,
            sample_us: 100_000,
            origin: [0.0; 3],
            dir: [0.1, 0.0, -0.9949874],
            valid_samples: 1,
        };
        {
            let mut g = state();
            tick_with_inputs(
                &mut g,
                100_000,
                100,
                &active_xr,
                |_, _| None,
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert_eq!(g.status.state, TrackingState::Active);
            assert_eq!(g.status.source, GazeSource::OpenXr);
        }

        // OpenXR drops bound_any -> false without Beyond: must decay cleanly to Unbound, never stick at Active
        let unbound_xr = XrGazeSnapshot {
            bound_any: false,
            sample_valid: false,
            ..active_xr
        };
        {
            let mut g = state();
            let mut t_us = 100_000u64;
            let mut t_ms = 100u64;
            for _ in 0..35 {
                t_us += 100_000;
                t_ms += 100;
                tick_with_inputs(&mut g, t_us, t_ms, &unbound_xr, |_, _| None, [None, None], 0.064);
            }
            assert_eq!(g.status.state, TrackingState::Unbound);
            assert_eq!(g.status.source, GazeSource::None);
            assert_eq!(g.status.blend, 0.0);
        }

        reset_global();
    }

    #[test]
    fn reopened_frozen_beyond_mapping_does_not_refire() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        set_enabled(true);

        let xr_none = XrGazeSnapshot::default();
        let frozen_raw = Raw {
            left: [0.0; 3],
            right: [0.0; 3],
            combined: [0.2, 0.0, -0.9797959],
            smoothing: 0.0,
            timestamp: 123_456,
            valid: 1,
            _pad: 0,
        };
        {
            let mut g = state();
            g.status.mapped = true;
            tick_with_inputs(
                &mut g,
                100_000,
                100,
                &xr_none,
                |_, _| Some(frozen_raw),
                [Some(sym_window()), Some(sym_window())],
                0.064,
            );
            assert_eq!(g.status.samples, 1);
            assert_eq!(g.status.state, TrackingState::Active);

            // Simulate close() + reopen() on the same still-frozen mapping 5 s later
            assert!(g.beyond_should_reopen(true, 3_101));
            g.close();
            g.status.mapped = true;
            g.last_change = 5_101;
            tick_with_inputs(
                &mut g,
                5_101_000,
                5_101,
                &xr_none,
                |_, _| Some(frozen_raw),
                [None, None],
                0.064,
            );
            // Same frozen timestamp must NOT be re-accepted as fresh
            assert_eq!(g.status.samples, 1);
            assert!(!g.have_beyond_dir);
        }

        reset_global();
    }

    #[test]
    fn ini_round_trip_and_alias() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        reset_global();
        let l1 = CString::new("xr_foveated_eye_tracked = 1").unwrap();
        let l2 = CString::new("xr_eye_gaze_smoothing = 0.35").unwrap();
        let l3 = CString::new("xr_eye_gaze_deadzone = 2.25").unwrap();
        unsafe {
            assert!(parse_setting(l1.as_ptr()));
            assert!(parse_setting(l2.as_ptr()));
            assert!(parse_setting(l3.as_ptr()));
        }
        apply_pending();
        let s = get_settings();
        assert_eq!(s, Settings { enabled: 1, smoothing: 0.35, deadzone: 2.25 });
        let txt = settings_text(s).into_string().unwrap();
        assert!(txt.contains("xr_eye_tracked_foveation=1"));
        assert!(txt.contains("xr_eye_gaze_smoothing=0.35"));
        assert!(txt.contains("xr_eye_gaze_deadzone=2.25"));
        reset_global();
    }
}
