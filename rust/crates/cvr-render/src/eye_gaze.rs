//! Eye-tracked foveation: gaze from the Bigscreen Beyond 2e (the Beyond Utility's "EyeTrackingMemmapData" shared
//! memory), projected into each eye's rendered window. Used to move the foveated-DLSS centre with the eyes.
//!
//! Ported to Rust from ENZO69's C++ patch on issue #86 (eye-tracked-foveation-0.2.3.patch, src/Render/EyeGaze.cpp).
//!
//! The shared-memory layout is undocumented (reverse engineered, checked 2026-11-10 on Utility 0.108.2):
//!   +0  float3 left-eye direction   +12 float3 right-eye direction   +24 float3 combined direction
//!   +36 float  (smoothing setting)  +40 int64  timestamp (Unix ms)   +48 int32  valid (1 = valid)
//! Directions are head-relative unit vectors: +x right, +y up, -z forward. Every read is validated; anything
//! unexpected (mapping missing, invalid flag, non-unit or backward vector, frozen timestamp) falls back to the fixed
//! centre.
use core::ffi::{c_char, c_void};
use std::sync::Mutex;

use cvr_crt::{cpp_clamp, format, ptr, scan, Arg};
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
/// A blink lasts ~100-300 ms: hold the last gaze that long instead of snapping the centre back and forth.
const RETRY_MS: u64 = 2000;
const STALE_MS: u64 = 400;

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

/// xr_eye_tracked_foveation, xr_eye_gaze_smoothing, xr_eye_gaze_deadzone.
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

#[derive(Clone, Copy, Debug, Default)]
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
}

struct State {
    settings: Settings,
    /// Parsed from the ini during a poll, applied with the foveated settings (None: no gaze keys seen).
    pending: Option<Settings>,
    status: Status,
    mapping: HANDLE,
    view: *const u8,
    next_open: u64,
    last_change: u64,
    rate_window_start: u64,
    rate_count: u64,
    last_timestamp: i64,
    have_dir: bool,
    dir: [[f32; 3]; 2],
    smooth: [[f32; 2]; 2],
    held: [[f32; 2]; 2],
    have_smooth: [bool; 2],
    last_tick: u64,
    logged_windows: bool,
}
// SAFETY: the mapping handle and view are only touched under the mutex.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State {
    settings: DEFAULTS,
    pending: None,
    status: Status { mapped: false, valid: false, age_ms: 0.0, rate_hz: 0.0, eye_x: [0.0; 2], eye_y: [0.0; 2], samples: 0, rejected: 0 },
    mapping: core::ptr::null_mut(),
    view: core::ptr::null(),
    next_open: 0,
    last_change: 0,
    rate_window_start: 0,
    rate_count: 0,
    last_timestamp: 0,
    have_dir: false,
    dir: [[0.0; 3]; 2],
    smooth: [[0.0; 2]; 2],
    held: [[0.0; 2]; 2],
    have_smooth: [false; 2],
    last_tick: 0,
    logged_windows: false,
});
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

impl State {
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

fn usable(v: &[f32; 3]) -> bool {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    n.is_finite() && (n - 1.0).abs() < 0.05 && v[2] < -0.2 // unit length, pointing forward
}

/// The tangents (left, right, up, down) of the image the engine renders for runtime eye `eye`: the asymmetric eye
/// window when the port renders one, otherwise the symmetric game frustum.
#[cfg(not(feature = "rust-build"))]
fn rendered_window(_eye: usize) -> Option<(f32, f32, f32, f32)> {
    None
}
#[cfg(feature = "rust-build")]
fn rendered_window(eye: usize) -> Option<(f32, f32, f32, f32)> {
    let asym = if crate::eye_windows::projection_active() { crate::eye_windows::eye_windows(true) } else { None };
    let w = match asym {
        Some(w) => (w[eye].l, w[eye].r, w[eye].u, w[eye].d),
        None => {
            let (h, v) = (crate::vr_core_settings::GetGameRenderFovDeg(), crate::vr_core_settings::GetGameRenderVerticalFovDeg());
            if !(h > 1.0 && h < 170.0 && v > 1.0 && v < 179.0) {
                return None;
            }
            let (tx, ty) = ((h * 0.5).to_radians().tan(), (v * 0.5).to_radians().tan());
            (-tx, tx, ty, -ty)
        }
    };
    (w.0 < 0.0 && w.1 > 0.0 && w.2 > 0.0 && w.3 < 0.0).then_some(w)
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
    }
    g.settings = s;
}
pub fn status() -> Status {
    state().status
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
        if scan(line, c"xr_eye_tracked_foveation = %d", &[ptr(&mut number)]) == 1 {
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

/// Once per game Present: read the newest sample and advance smoothing.
pub fn tick() {
    let mut g = state();
    let now = tick_ms();
    if g.settings.enabled == 0 {
        g.status.valid = false;
        g.have_smooth = [false; 2];
        return;
    }
    if !g.open(now) {
        g.status.valid = false;
        return;
    }
    let Some(raw) = g.read_raw() else {
        g.status.valid = false;
        return;
    };
    if raw.timestamp != g.last_timestamp {
        g.last_timestamp = raw.timestamp;
        g.last_change = now;
        g.rate_count += 1;
        if raw.valid == 1 && usable(&raw.combined) {
            let l = if usable(&raw.left) { raw.left } else { raw.combined };
            let r = if usable(&raw.right) { raw.right } else { raw.combined };
            g.dir = [l, r];
            g.have_dir = true;
            g.status.samples += 1;
        } else {
            g.have_dir = false;
            g.status.rejected += 1;
        }
    }
    if now - g.rate_window_start >= 1000 {
        g.status.rate_hz = g.rate_count as f32 * 1000.0 / (now - g.rate_window_start).max(1) as f32;
        g.rate_count = 0;
        g.rate_window_start = now;
    }
    g.status.age_ms = (now - g.last_change) as f32;
    g.status.valid = g.have_dir && now - g.last_change <= STALE_MS;
    if !g.status.valid {
        g.have_smooth = [false; 2];
        return;
    }
    // Per-frame smoothing toward the newest gaze point, frame-rate independent (reference 75 Hz).
    let dt = cpp_clamp((now - g.last_tick) as f32 / 1000.0, 0.0, 0.1);
    g.last_tick = now;
    let alpha = 1.0 - g.settings.smoothing.powf(dt * 75.0);
    let deadzone = g.settings.deadzone;
    for eye in 0..2 {
        let Some((left, right, up, down)) = rendered_window(eye) else {
            g.have_smooth[eye] = false;
            continue;
        };
        if !g.logged_windows {
            g.logged_windows = true;
            log(&std::format!("[eye-gaze] eye window tangents l={left:.3} r={right:.3} u={up:.3} d={down:.3}\n"));
        }
        let d = g.dir[eye];
        let (tx, ty) = (d[0] / -d[2], d[1] / -d[2]);
        let (u, v) = ((tx - left) / (right - left), (up - ty) / (up - down));
        let x = cpp_clamp((u - 0.5) * 100.0, -50.0, 50.0);
        let y = cpp_clamp((v - 0.5) * 100.0, -50.0, 50.0);
        if !g.have_smooth[eye] {
            g.smooth[eye] = [x, y];
            g.held[eye] = [x, y];
            g.have_smooth[eye] = true;
        }
        // A saccade (a big jump) is taken at once; small drift is smoothed.
        let jump = (x - g.smooth[eye][0]).hypot(y - g.smooth[eye][1]);
        let a = if jump > 15.0 { 1.0 } else { alpha };
        g.smooth[eye][0] += a * (x - g.smooth[eye][0]);
        g.smooth[eye][1] += a * (y - g.smooth[eye][1]);
        if (g.smooth[eye][0] - g.held[eye][0]).hypot(g.smooth[eye][1] - g.held[eye][1]) > deadzone {
            g.held[eye] = g.smooth[eye];
        }
        g.status.eye_x[eye] = g.held[eye][0];
        g.status.eye_y[eye] = g.held[eye][1];
    }
}

/// Where the user is looking in runtime eye `eye` (0 left, 1 right), as a percent offset of that eye's rendered image
/// from its centre (+x right, +y down) -- the convention of the foveation offset sliders. None when eye tracking is
/// off or no fresh valid gaze exists; callers then keep their fixed centre.
pub fn eye_offset_percent(eye: usize) -> Option<(f32, f32)> {
    if eye > 1 {
        return None;
    }
    let g = state();
    (g.settings.enabled != 0 && g.status.valid && g.have_smooth[eye]).then(|| (g.held[eye][0], g.held[eye][1]))
}

/// The runtime eye of foveated DLSS's view index: engine stereo's evaluating eye, or MAIN (view 0) mapped through the
/// stereo assignment.
pub fn runtime_eye(stereo_eye: i32, view_eye: usize) -> usize {
    if stereo_eye >= 0 {
        return stereo_eye as usize;
    }
    #[cfg(feature = "rust-build")]
    // SAFETY: an export of the plugin, alive for the process.
    let main_right = unsafe { core::ptr::read_volatile(&raw const CyberpunkVR_MainIsRightEye) } != 0;
    #[cfg(not(feature = "rust-build"))]
    let main_right = false;
    if (view_eye == 0) == main_right { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
