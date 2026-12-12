// #![windows_subsystem = "windows"]
#![allow(dead_code)]
pub use color_eyre::eyre::eyre;
use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
    Graphics::Gdi::{InvalidateRect, RDW_INVALIDATE, RDW_UPDATENOW, RedrawWindow, UpdateWindow, ValidateRect},
    Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
        IAudioCaptureClient, IAudioClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator,
        WAVEFORMATEXTENSIBLE, eCapture, eConsole, eRender,
    },
    Media::{
        KernelStreaming::WAVE_FORMAT_EXTENSIBLE,
        Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT},
    },
    System::{Com::*, Threading::Sleep},
    UI::{Input::KeyboardAndMouse::*, WindowsAndMessaging::*},
};

mod raster;
mod renderer;
mod resample;
mod spectrum;
mod window;

use raster::{AUDIO_LEN, Engine, View};
use renderer::{D2DRenderer, HelpRow, Input, Label};
use window::Window;

pub type ResultAny<T = ()> = color_eyre::Result<T>;

/// How far the shown moment trails the newest audio, in seconds. Audio
/// comes in packets about 10 ms apart; trailing a little more lets the
/// picture scroll at an even pace between them instead of jumping.
const LAG: f64 = 0.03;
/// How fast, per second, the scroll speed corrects drift from `LAG`.
const LAG_GAIN: f64 = 3.0;
const WM_FFT_READY: u32 = WM_APP + 1;
/// How far from the cursor, in pixels, the readout looks for a line.
const SNAP_PX: f32 = 10.0;
/// How long the frequency range stays labeled after the view changes.
const RANGE_SHOW: Duration = Duration::from_millis(1200);
const RANGE_FADE: Duration = Duration::from_millis(400);
/// View change per wheel notch: four notches halve or double.
const ZOOM_STEP: f32 = 0.840_896_4;
const PAN_STEP: f32 = 0.1;
const FLOOR_STEP_DB: f32 = 5.0;

/// What each input does, for the help panel.
fn help_rows() -> Vec<HelpRow> {
    use Input::*;
    let row = |inputs: Vec<Input>, text| HelpRow { inputs, text };
    vec![
        row(vec![Wheel], "Zoom frequencies"),
        row(vec![Key("Shift"), Wheel], "Move along frequencies"),
        row(vec![Key("Ctrl"), Wheel], "Zoom time"),
        row(vec![Key("Alt"), Wheel], "Brightness"),
        row(vec![Key("["), Key("]")], "Sharper in time or in frequency"),
        row(vec![RightButton], "Reset view"),
        row(vec![Key("L")], "Log frequency scale"),
        row(vec![Key("M")], "Microphone or desktop audio"),
        row(vec![Key("Space")], "Pause"),
        row(vec![Key("T")], "Keep on top"),
        row(vec![LeftButton, Drag], "Move window"),
        row(vec![RightButton, Drag], "Resize window"),
        row(vec![Key("Esc")], "Quit"),
    ]
}

/// Nearest note.
fn hz_to_note(freq: f32) -> String {
    let n = (12.0 * (freq.max(1.0) / 440.0).log2() + 69.0).max(0.0);
    let n_int = n.round() as i32;

    let note_name = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ][(n_int % 12) as usize];
    let octave = n_int / 12 - 1;
    format!("{note_name}{octave}")
}

/// What the cursor points at: the exact frequency of a line near it, or the
/// frequency under it when there is none.
fn readout(ws: &WindowState, paused: bool, mx: i32, my: i32, width: u32) -> String {
    let view = &ws.view;
    let w = width as f32;
    let (x, y) = (mx as f32 + 0.5, my as f32);
    let cursor_hz = view.hz_at(x, w);
    let line = ws
        .engine
        .line_near(y, x - SNAP_PX, x + SNAP_PX)
        .filter(|&(_, db)| db >= view.visible_db());

    let (text, db) = match line {
        Some((hz, db)) => {
            let d = view.decimals() + 1;
            (format!("{hz:.d$} Hz • {}", hz_to_note(hz)), db)
        }
        None => {
            let d = view.decimals();
            (
                format!("{cursor_hz:.d$} Hz • {}", hz_to_note(cursor_hz)),
                ws.engine.db_at(x, y),
            )
        }
    };
    if paused && db.is_finite() {
        format!("{text}\n{db:.1} dB")
    } else {
        text
    }
}

/// The view's frequency range at the bottom corners, fading out shortly after
/// the last change.
fn range_labels(ws: &WindowState, width: u32, height: u32) -> Vec<Label> {
    let Some(changed) = ws.view_changed else {
        return Vec::new();
    };
    let age = changed.elapsed();
    if age > RANGE_SHOW + RANGE_FADE {
        return Vec::new();
    }
    let opacity = 1.0 - age.saturating_sub(RANGE_SHOW).as_secs_f32() / RANGE_FADE.as_secs_f32();
    let y = height as f32 - 8.0;
    if let Some(notice) = &ws.notice {
        return vec![Label {
            text: notice.clone(),
            x: width as f32 / 2.0,
            y,
            anchor: (0.5, 1.0),
            opacity,
        }];
    }
    let d = ws.view.decimals();
    [
        (ws.view.lo, 10.0, 0.0),
        (ws.view.hi, width as f32 - 10.0, 1.0),
    ]
    .into_iter()
    .map(|(hz, x, ax)| Label {
        text: format!("{hz:.d$} Hz"),
        x,
        y,
        anchor: (ax, 1.0),
        opacity,
    })
    .collect()
}

/// The cursor relative to the window's top left, in physical pixels.
fn cursor_in_window(hwnd: HWND) -> (i32, i32) {
    let mut screen_cursor = POINT::default();
    unsafe { GetPhysicalCursorPos(&mut screen_cursor).ok() };
    let mut window_rect = RECT::default();
    unsafe { GetWindowRect(hwnd, &mut window_rect).ok() };
    (screen_cursor.x - window_rect.left, screen_cursor.y - window_rect.top)
}

/// Whether the next frame could look different from the last one painted
/// without anything telling the window so: analysis still running, labels
/// fading, a resize settling or the cursor moving. Audio and input paint
/// by themselves.
fn needs_frame(hwnd: HWND, ws: &WindowState) -> bool {
    ws.engine.busy()
        || ws.shown_at < ws.seen_samples as f64
        || ws.view_changed.is_some()
        || ws.size_changed.is_some()
        || cursor_in_window(hwnd) != ws.painted_cursor
}

/// Moves the shown moment on by the time since the last paint, at the
/// audio's pace, steering it toward `LAG` behind the newest sample.
fn advance_clock(shown_at: &mut f64, clock: &mut Instant, samples: u64, sample_rate: u32) {
    let now = Instant::now();
    let dt = now.duration_since(*clock).as_secs_f64();
    *clock = now;
    let (total, sr) = (samples as f64, sample_rate as f64);
    let lag = total - *shown_at;
    if !(0.0..=raster::MAX_LAG as f64 * sr).contains(&lag) {
        // Fell too far behind, or the history restarted.
        *shown_at = (total - LAG * sr).max(0.0);
    } else {
        // Without new audio this still reaches the newest sample soon,
        // since the correction is a small part of the pace.
        *shown_at = (*shown_at + dt * (sr + LAG_GAIN * (lag - LAG * sr))).min(total);
    }
}

/// Applies a change to the view and labels the new range.
fn change_view(hwnd: HWND, change: impl FnOnce(&mut View, f32, f32)) {
    let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
    if ws_ptr.is_null() {
        return;
    }
    let ws = unsafe { &mut *ws_ptr };
    let (nyquist, mx) = {
        let guard = ws.state.lock().unwrap();
        (guard.sample_rate as f32 / 2.0, guard.mouse_x)
    };
    let (width, _) = ws.renderer.pixel_size();
    let x_frac = ((mx as f32 + 0.5) / width.max(1) as f32).clamp(0.0, 1.0);
    let before = ws.view;
    change(&mut ws.view, x_frac, nyquist);
    if ws.view != before {
        let _ = unsafe { InvalidateRect(Some(hwnd), None, false) };
        ws.view_changed = Some(Instant::now());
        ws.notice = if ws.view.floor != before.floor {
            Some(format!("{:.0} dB", ws.view.floor))
        } else if ws.view.window_step != before.window_step {
            let (ms, hz) = ws.view.window_spread();
            Some(format!("{ms:.0} ms · {hz:.0} Hz"))
        } else {
            None
        };
    }
}

unsafe extern "system" fn window_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => return LRESULT(1),
        WM_FFT_READY => {
            // The audio thread posts this only after publishing a complete
            // FFT column. This keeps spectrum repaints synchronized to the
            // sample-rate / hop-size cadence instead of polling for them.
            let _ = unsafe { InvalidateRect(Some(hwnd), None, false) };
            LRESULT(0)
        }
        WM_PAINT => {
            let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
            if !ws_ptr.is_null() {
                let ws = unsafe { &mut *ws_ptr };
                let (width, height) = ws.renderer.pixel_size();
                let size = (width as usize, height as usize);
                if size != ws.drawn_size {
                    let changed = *ws.size_changed.get_or_insert_with(Instant::now);
                    if ws.drawn_size.0 == 0 || changed.elapsed() >= RESIZE_SETTLE {
                        ws.drawn_size = size;
                        ws.size_changed = None;
                    }
                } else {
                    ws.size_changed = None;
                }
                let (draw_w, draw_h) = ws.drawn_size;

                let (mouse_in_client, paused, mx, my) = {
                    let guard = ws.state.lock().unwrap();
                    let (samples, sample_rate) = (guard.samples, guard.sample_rate);
                    advance_clock(&mut ws.shown_at, &mut ws.shown_clock, samples, sample_rate);
                    ws.seen_samples = samples;
                    ws.engine.pull(
                        &guard.audio,
                        guard.samples,
                        guard.stream_start,
                        guard.sample_rate,
                        draw_w,
                        draw_h,
                        ws.view,
                    );

                    let (cx, cy) = cursor_in_window(hwnd);
                    ws.painted_cursor = (cx, cy);
                    let mouse_in_client =
                        cx >= 0 && cx < width as i32 && cy >= 0 && cy < height as i32;
                    (
                        mouse_in_client,
                        guard.is_paused,
                        guard.mouse_x,
                        guard.mouse_y,
                    )
                }; // mutex released here

                ws.engine.update();
                ws.engine.show(ws.shown_at as i64);
                let text = if mouse_in_client && width > 0 {
                    readout(ws, paused, mx, my, width)
                } else {
                    String::new()
                };
                let changed = ws.engine.compose();
                if !changed.is_empty() || ws.shown_size != size {
                    let result = if ws.drawn_size == size {
                        let rows = ws.engine.image.len() / 4 / size.0.max(1);
                        ws.renderer.upload(&ws.engine.image, width, rows as u32, &changed)
                    } else {
                        // Shown newest row first, so the ring starts at the
                        // bottom row and runs upward.
                        let shown = ws.engine.display_image();
                        let scaled = resample::resize(&shown, draw_w, draw_h, size.0, size.1);
                        let stride = size.0 * 4;
                        let ring: Vec<u8> = scaled.chunks_exact(stride).rev().flatten().copied().collect();
                        ws.renderer.upload(&ring, width, height, &[0..size.1])
                    };
                    if let Err(error) = result {
                        eprintln!("Upload error: {error:?}");
                    }
                    ws.shown_size = size;
                }
                if ws.drawn_size == size {
                    ws.renderer.show(ws.engine.top_slot(), ws.engine.visible_rows());
                } else {
                    ws.renderer.show(size.1.saturating_sub(1), size.1);
                }
                let mut labels = range_labels(ws, width, height);
                if labels.is_empty() {
                    // Faded out; nothing left to animate.
                    ws.view_changed = None;
                }
                if mouse_in_client && !ws.show_help {
                    labels.push(Label {
                        text,
                        x: mx as f32 + 16.0,
                        y: my as f32 - 6.0,
                        anchor: (0.0, 0.0),
                        opacity: 1.0,
                                });
                }
                let help = ws.show_help.then(help_rows);
                if let Err(error) = ws.renderer.paint(&labels, help.as_deref()) {
                    eprintln!("Render error: {error:?}");
                }

                let _ = unsafe { ValidateRect(Some(hwnd), None) };
            }

            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
            if !ws_ptr.is_null() {
                let ws = unsafe { &mut *ws_ptr };
                if let Ok(mut guard) = ws.state.lock() {
                    let mut screen_cursor = POINT::default();
                    unsafe { GetPhysicalCursorPos(&mut screen_cursor).ok() };
                    let mut window_rect = RECT::default();
                    unsafe { GetWindowRect(hwnd, &mut window_rect).ok() };
                    let mut cursor = POINT::default();
                    cursor.x = screen_cursor.x - window_rect.left;
                    cursor.y = screen_cursor.y - window_rect.top;
                    guard.mouse_x = cursor.x;
                    guard.mouse_y = cursor.y;

                    let width = window_rect.right - window_rect.left;
                    let height = window_rect.bottom - window_rect.top;
                    if guard.dragging {
                        let delta_x = screen_cursor.x - guard.drag_start.x;
                        let delta_y = screen_cursor.y - guard.drag_start.y;
                        guard.drag_start = screen_cursor;

                        // Move the window
                        unsafe {
                            SetWindowPos(
                                hwnd,
                                None,
                                window_rect.left + delta_x,
                                window_rect.top + delta_y,
                                0,
                                0,
                                SWP_NOSIZE | SWP_NOZORDER,
                            )
                            .ok();
                        }
                    }

                    let do_resize = if guard.resizing {
                        let delta_x = screen_cursor.x - guard.resize_start.x;
                        let delta_y = screen_cursor.y - guard.resize_start.y;
                        guard.resize_start = screen_cursor;
                        guard.resize_moved |= delta_x != 0 || delta_y != 0;

                        let new_width = (width + delta_x).max(200);
                        let new_height = (height + delta_y).max(200);
                        Some((new_width, new_height))
                    } else {
                        None
                    };

                    // Drop the lock before resize (SetWindowPos sends WM_SIZE synchronously)
                    drop(guard);

                    if let Some((new_width, new_height)) = do_resize {
                        if let Err(error) = ws.renderer.resize(new_width as u32, new_height as u32)
                        {
                            eprintln!("Resize error: {error:?}");
                        }
                        unsafe {
                            SetWindowPos(
                                hwnd,
                                None,
                                0,
                                0,
                                new_width,
                                new_height,
                                SWP_NOMOVE | SWP_NOZORDER,
                            )
                            .ok();
                            _ = RedrawWindow(
                                Some(hwnd),
                                None,
                                None,
                                RDW_INVALIDATE | RDW_UPDATENOW,
                            );
                        }
                    }
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
            if !ws_ptr.is_null() {
                let ws = unsafe { &*ws_ptr };
                if let Ok(mut guard) = ws.state.lock() {
                    guard.dragging = true;
                    unsafe { GetPhysicalCursorPos(&mut guard.drag_start).ok() };
                    unsafe { SetCapture(hwnd) };
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
            if !ws_ptr.is_null() {
                let ws = unsafe { &*ws_ptr };
                if let Ok(mut guard) = ws.state.lock() {
                    guard.dragging = false;
                    unsafe { ReleaseCapture().unwrap() };
                }
            }
            LRESULT(0)
        }
        WM_RBUTTONDOWN => {
            let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
            if !ws_ptr.is_null() {
                let ws = unsafe { &*ws_ptr };
                if let Ok(mut guard) = ws.state.lock() {
                    guard.resizing = true;
                    guard.resize_moved = false;
                    unsafe { GetPhysicalCursorPos(&mut guard.resize_start).ok() };
                    unsafe { SetCapture(hwnd) };
                }
            }
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
            if !ws_ptr.is_null() {
                let ws = unsafe { &*ws_ptr };
                let clicked = if let Ok(mut guard) = ws.state.lock() {
                    guard.resizing = false;
                    unsafe { ReleaseCapture().unwrap() };
                    !guard.resize_moved
                } else {
                    false
                };
                if clicked {
                    change_view(hwnd, |view, _, nyquist| *view = View::new(view.log, nyquist));
                }
            }
            LRESULT(0)
        }
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
            let notches = ((wparam.0 >> 16) & 0xFFFF) as i16 as f32 / WHEEL_DELTA as f32;
            let keys = wparam.0 & 0xFFFF;
            let (shift, ctrl) = (keys & 0x4 != 0, keys & 0x8 != 0);
            let alt = unsafe { GetKeyState(VK_MENU.0 as i32) } < 0;
            change_view(hwnd, |view, x_frac, nyquist| {
                if msg == WM_MOUSEHWHEEL {
                    view.pan(notches * PAN_STEP, nyquist);
                } else if shift {
                    view.pan(-notches * PAN_STEP, nyquist);
                } else if alt {
                    // Up brightens: quieter sounds come into view.
                    view.shift_floor(-notches * FLOOR_STEP_DB);
                } else if ctrl {
                    view.zoom_time(ZOOM_STEP.powf(notches));
                } else {
                    view.zoom(x_frac, ZOOM_STEP.powf(notches), nyquist);
                }
            });
            LRESULT(0)
        }
        WM_KEYDOWN => {
            let _ = unsafe { InvalidateRect(Some(hwnd), None, false) };
            match VIRTUAL_KEY(wparam.0 as u16) {
                VK_ESCAPE => {
                    unsafe { PostQuitMessage(0) };
                }
                VK_SPACE => {
                    let ws_ptr =
                        unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
                    if !ws_ptr.is_null() {
                        let ws = unsafe { &*ws_ptr };
                        if let Ok(mut guard) = ws.state.lock() {
                            guard.is_paused = !guard.is_paused;
                        }
                    }
                }
                VK_L => change_view(hwnd, |view, _, nyquist| view.set_log(!view.log, nyquist)),
                VK_OEM_4 => change_view(hwnd, |view, _, _| view.shift_window(-1)),
                VK_OEM_6 => change_view(hwnd, |view, _, _| view.shift_window(1)),
                VK_M => {
                    let ws_ptr =
                        unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
                    if !ws_ptr.is_null() {
                        let ws = unsafe { &mut *ws_ptr };
                        let mic = {
                            let mut guard = ws.state.lock().unwrap();
                            guard.microphone = !guard.microphone;
                            guard.microphone
                        };
                        let name = if mic { "Microphone" } else { "Desktop audio" };
                        ws.notice = Some(name.to_string());
                        ws.view_changed = Some(Instant::now());
                    }
                }
                VK_H => {
                    let ws_ptr =
                        unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
                    if !ws_ptr.is_null() {
                        let ws = unsafe { &mut *ws_ptr };
                        ws.show_help = !ws.show_help;
                    }
                }
                VK_T => {
                    let ws_ptr =
                        unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
                    if !ws_ptr.is_null() {
                        let ws = unsafe { &*ws_ptr };
                        if let Ok(mut guard) = ws.state.lock() {
                            guard.is_always_on_top = !guard.is_always_on_top;
                            let hwnd_insert_after = if guard.is_always_on_top {
                                HWND_TOPMOST
                            } else {
                                HWND_NOTOPMOST
                            };
                            unsafe {
                                SetWindowPos(
                                    hwnd,
                                    Some(hwnd_insert_after),
                                    0,
                                    0,
                                    0,
                                    0,
                                    SWP_NOMOVE | SWP_NOSIZE,
                                )
                                .ok();
                            };
                        }
                    }
                }
                _ => {}
            }
            LRESULT(0)
        }
        WM_SIZE => {
            let width = (lparam.0 & 0xFFFF) as u32;
            let height = ((lparam.0 >> 16) & 0xFFFF) as u32;
            if width > 0 && height > 0 {
                let ws_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
                if !ws_ptr.is_null() {
                    let ws = unsafe { &mut *ws_ptr };
                    if let Err(error) = ws.renderer.resize(width, height) {
                        eprintln!("Resize error: {error:?}");
                    }
                }
                let _ = unsafe { InvalidateRect(Some(hwnd), None, false) };
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn audio_thread_loop(state: &Arc<Mutex<AppState>>) -> ResultAny {
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;

        // A WASAPI client can become invalid when the default device changes or
        // the audio service restarts. Recreate the whole client instead of
        // allowing one transient error to permanently kill the worker thread.
        loop {
            if let Err(error) = audio_capture_session(state) {
                eprintln!("Audio session stopped: {error:?}; retrying");
                Sleep(250);
            }
        }
    }
}

fn audio_capture_session(state: &Arc<Mutex<AppState>>) -> ResultAny {
    unsafe {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let microphone = state.lock().unwrap().microphone;
        let flow = if microphone { eCapture } else { eRender };
        let device: IMMDevice = enumerator.GetDefaultAudioEndpoint(flow, eConsole)?;
        let audio_client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;

        let format = audio_client.GetMixFormat()?;
        let channels = (*format).nChannels as usize;
        let sample_rate = (*format).nSamplesPerSec;
        let is_float32 = if (*format).wFormatTag == WAVE_FORMAT_IEEE_FLOAT as u16 {
            (*format).wBitsPerSample == 32
                && (*format).nBlockAlign == (channels * std::mem::size_of::<f32>()) as u16
        } else if (*format).wFormatTag == WAVE_FORMAT_EXTENSIBLE as u16 && (*format).cbSize >= 22 {
            let extensible = format as *const WAVEFORMATEXTENSIBLE;
            std::ptr::read_unaligned(std::ptr::addr_of!((*extensible).SubFormat))
                == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
                && (*format).wBitsPerSample == 32
                && (*format).nBlockAlign == (channels * std::mem::size_of::<f32>()) as u16
        } else {
            false
        };
        if channels == 0 || !is_float32 {
            CoTaskMemFree(Some(format as *const c_void));
            return Err(eyre!("audio device format is not interleaved 32-bit float"));
        }

        // GetMixFormat returns an allocated WAVEFORMATEX. Initialize copies it,
        // so release it immediately after Initialize, including on failure.
        let initialize_result = audio_client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            // Desktop audio is what the speakers play, captured on its way
            // out; a microphone is captured directly.
            if microphone { 0 } else { AUDCLNT_STREAMFLAGS_LOOPBACK },
            0,
            0,
            format,
            None,
        );
        CoTaskMemFree(Some(format as *const c_void));
        initialize_result?;

        {
            let mut guard = state.lock().unwrap();
            guard.sample_rate = sample_rate;
            guard.stream_start = guard.samples;
        }

        let capture: IAudioCaptureClient = audio_client.GetService()?;
        audio_client.Start()?;

        loop {
            if state.lock().unwrap().microphone != microphone {
                // Switched source: start a session on the other device.
                return Ok(());
            }
            let packet_frames = capture.GetNextPacketSize()?;
            if packet_frames == 0 {
                Sleep(1);
                continue;
            }

            let mut data_ptr = std::ptr::null_mut();
            let mut frames = 0;
            let mut flags = 0;
            capture.GetBuffer(&mut data_ptr, &mut frames, &mut flags, None, None)?;

            // Copy the packet and release WASAPI's buffer before doing any FFT
            // or mutex work. This prevents capture-buffer overruns.
            let samples: Vec<f32> = if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 {
                vec![0.0; frames as usize * channels]
            } else {
                if data_ptr.is_null() {
                    capture.ReleaseBuffer(frames)?;
                    return Err(eyre!("WASAPI returned a null audio buffer"));
                }
                let raw_samples =
                    std::slice::from_raw_parts(data_ptr as *const f32, frames as usize * channels);
                raw_samples
                    .chunks_exact(channels)
                    .map(|chunk| chunk.iter().copied().sum::<f32>() / channels as f32)
                    .collect()
            };
            capture.ReleaseBuffer(frames)?;

            let mut guard = state.lock().unwrap();
            // Pausing freezes the picture; audio that plays meanwhile is
            // not kept.
            if guard.is_paused {
                continue;
            }
            for &sample in &samples {
                let at = guard.samples as usize % AUDIO_LEN;
                guard.audio[at] = sample;
                guard.samples += 1;
            }
            let hwnd = HWND(guard.hwnd as *mut c_void);
            drop(guard);
            let _ = PostMessageW(Some(hwnd), WM_FFT_READY, WPARAM(0), LPARAM(0));
        }
    }
}

struct AppState {
    hwnd: isize,
    /// The last `AUDIO_LEN` mono samples, sample i at i % AUDIO_LEN.
    audio: Vec<f32>,
    /// Samples captured so far.
    samples: u64,
    sample_rate: u32,
    dragging: bool,
    drag_start: POINT,
    resizing: bool,
    resize_start: POINT,
    /// Whether the cursor moved since the right button went down.
    resize_moved: bool,
    is_always_on_top: bool,
    mouse_x: i32,
    mouse_y: i32,
    is_paused: bool,
    /// Listening to the microphone instead of desktop audio.
    microphone: bool,
    /// Sample where the current capture session began; each session starts
    /// a new history.
    stream_start: u64,
}

/// Stored in GWLP_USERDATA. Renderer is only accessed from the UI thread
/// so it doesn't need the mutex. Shared audio state is behind the Mutex.
struct WindowState {
    state: Arc<Mutex<AppState>>,
    renderer: D2DRenderer,
    engine: Engine,
    view: View,
    view_changed: Option<Instant>,
    /// Shown instead of the range after a change that isn't to the range,
    /// such as brightness or the audio source.
    notice: Option<String>,
    show_help: bool,
    /// Size the picture is drawn at. While the window is being resized it
    /// keeps the old size and is shown resampled, and is drawn again once
    /// the size has held still.
    drawn_size: (usize, usize),
    size_changed: Option<Instant>,
    /// The size last uploaded, to know when the resampled picture is stale.
    shown_size: (usize, usize),
    /// Where the cursor was at the last paint, relative to the window.
    painted_cursor: (i32, i32),
    /// Sample shown at the top, trailing the newest by about `LAG`, and
    /// when it was last moved on.
    shown_at: f64,
    shown_clock: Instant,
    /// Samples captured as of the last paint.
    seen_samples: u64,
}

/// How long the window size must hold still before the picture is drawn at
/// it.
const RESIZE_SETTLE: Duration = Duration::from_millis(150);

fn run_app() -> ResultAny {
    unsafe {
        let window = Window::new(1024, 768, Some(window_proc))?;

        let d2d_renderer = D2DRenderer::new(window.hwnd())?;

        let state = Arc::new(Mutex::new(AppState {
            hwnd: window.hwnd().0 as isize,
            audio: vec![0.0; AUDIO_LEN],
            samples: 0,
            sample_rate: 48000,
            dragging: false,
            drag_start: POINT::default(),
            resizing: false,
            resize_start: POINT::default(),
            resize_moved: false,
            is_always_on_top: false,
            mouse_x: 0,
            mouse_y: 0,
            is_paused: false,
            microphone: false,
            stream_start: 0,
        }));

        let ws = Box::new(WindowState {
            state: state.clone(),
            renderer: d2d_renderer,
            engine: Engine::new(),
            view: View::new(false, 24000.0),
            view_changed: None,
            notice: None,
            show_help: false,
            drawn_size: (0, 0),
            size_changed: None,
            shown_size: (0, 0),
            painted_cursor: (i32::MIN, i32::MIN),
            shown_at: 0.0,
            shown_clock: Instant::now(),
            seen_samples: 0,
        });
        window.set_user_data(Box::into_raw(ws) as isize);

        std::thread::spawn(move || {
            if let Err(e) = audio_thread_loop(&state) {
                eprintln!("Audio Error: {:?}", e);
            }
        });

        // Painting waits for the display's refresh, which paces the loop
        // while something moves; this caps it where that wait doesn't
        // happen, as when the window is hidden.
        let min_period = Duration::from_millis(4);
        let mut last_frame = Instant::now();
        while window.handle_events() {
            let ws = &*(window.user_data() as *const WindowState);
            let hwnd = window.hwnd();
            if !IsIconic(hwnd).as_bool() && needs_frame(hwnd, ws) {
                let since = last_frame.elapsed();
                if since < min_period {
                    window.wait_for_events(min_period - since);
                    continue;
                }
                last_frame = Instant::now();
                let _ = InvalidateRect(Some(hwnd), None, false);
                let _ = UpdateWindow(hwnd);
            } else {
                // Wake at once for input or audio; otherwise check now and
                // then for the cursor leaving.
                window.wait_for_events(Duration::from_millis(15));
            }
        }
    }

    Ok(())
}

use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};

/// Opts out of Windows' power throttling, which runs processes it deems in
/// the background (such as this window while another has focus) on slow
/// cores at low clocks. A live display has to keep up with the audio.
fn run_unthrottled() {
    use windows::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    let _ = unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            &state as *const _ as *const c_void,
            std::mem::size_of_val(&state) as u32,
        )
    };
}

fn main() -> color_eyre::Result<()> {
    color_eyre::install()?;
    run_unthrottled();
    // Sleeps last about a millisecond instead of 15.6, so audio packets are
    // picked up as they come rather than in bursts.
    unsafe { windows::Win32::Media::timeBeginPeriod(1) };
    unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2).ok() };
    Ok(run_app()?)
}
