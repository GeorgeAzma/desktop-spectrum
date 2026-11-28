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
    Graphics::Gdi::{InvalidateRect, RDW_INVALIDATE, RDW_UPDATENOW, RedrawWindow, ValidateRect},
    Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
        IAudioCaptureClient, IAudioClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator,
        WAVEFORMATEXTENSIBLE, eConsole, eRender,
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
mod spectrum;
mod window;

use raster::{DB_MAX, DB_MIN, RING, Raster};
use renderer::D2DRenderer;
use spectrum::{Analyzer, FFT_SIZE, HOP_SIZE, MAX_HZ, Point};
use window::Window;

pub type ResultAny<T = ()> = color_eyre::Result<T>;

const UI_FPS: u32 = 360;
const WM_FFT_READY: u32 = WM_APP + 1;
/// How far from the cursor, in pixels, the readout looks for a line.
const SNAP_PX: f32 = 10.0;
/// Lines dimmer than this are too faint to be what the cursor points at.
const SNAP_DB: f32 = DB_MIN + 0.35 * (DB_MAX - DB_MIN);

/// Nearest note, with how far off it is in cents when `cents` is set.
fn hz_to_note(freq: f32, cents: bool) -> String {
    let n = (12.0 * (freq.max(1.0) / 440.0).log2() + 69.0).max(0.0);
    let n_int = n.round() as i32;

    let note_name = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ][(n_int % 12) as usize];
    let octave = n_int / 12 - 1;

    let off = ((n - n_int as f32) * 100.0).round() as i32;
    if cents && off != 0 {
        format!("{note_name}{octave} {off:+}¢")
    } else {
        format!("{note_name}{octave}")
    }
}

/// What the cursor points at: the exact frequency of a line near it, or the
/// frequency under it when there is none.
fn readout(ws: &WindowState, app: &AppState, mx: i32, my: i32, width: u32) -> String {
    let row = ws.raster.row_at(my as f32);
    let cursor_hz = (mx as f32 + 0.5) / width as f32 * MAX_HZ;
    let radius = SNAP_PX * MAX_HZ / width as f32;
    let line = raster::line_near(
        &app.frames,
        app.frame_count,
        row,
        cursor_hz,
        radius,
        app.sample_rate,
    )
    .filter(|&(_, db)| db >= SNAP_DB);

    let (text, db) = match line {
        Some((hz, db)) => (format!("{hz:.1} Hz • {}", hz_to_note(hz, true)), db),
        None => (
            format!("{cursor_hz:.0} Hz • {}", hz_to_note(cursor_hz, false)),
            ws.raster.db_at(row, mx.max(0) as usize),
        ),
    };
    if app.is_paused && db.is_finite() {
        format!("{text}
{db:.1} dB")
    } else {
        text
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

                let (mouse_in_client, text, mx, my) = {
                    let guard = ws.state.lock().unwrap();
                    ws.raster.sync(
                        &guard.frames,
                        guard.frame_count,
                        width as usize,
                        height as usize,
                    );

                    let mut screen_cursor = POINT::default();
                    unsafe { GetPhysicalCursorPos(&mut screen_cursor).ok() };
                    let mut window_rect = RECT::default();
                    unsafe { GetWindowRect(hwnd, &mut window_rect).ok() };
                    let cx = screen_cursor.x - window_rect.left;
                    let cy = screen_cursor.y - window_rect.top;
                    let mouse_in_client =
                        cx >= 0 && cx < width as i32 && cy >= 0 && cy < height as i32;

                    let text = if mouse_in_client && width > 0 {
                        readout(ws, &guard, guard.mouse_x, guard.mouse_y, width)
                    } else {
                        String::new()
                    };
                    (mouse_in_client, text, guard.mouse_x, guard.mouse_y)
                }; // mutex released here

                if ws.raster.compose() {
                    if let Err(error) = ws.renderer.upload(&ws.raster.image, width, height) {
                        eprintln!("Upload error: {error:?}");
                    }
                }
                if let Err(error) =
                    ws.renderer
                        .paint(mouse_in_client, &text, mx as f32, my as f32)
                {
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
                if let Ok(mut guard) = ws.state.lock() {
                    guard.resizing = false;
                    unsafe { ReleaseCapture().unwrap() };
                }
            }
            LRESULT(0)
        }
        WM_KEYDOWN => {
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
        let device: IMMDevice = enumerator.GetDefaultAudioEndpoint(eRender, eConsole)?;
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
            AUDCLNT_STREAMFLAGS_LOOPBACK,
            0,
            0,
            format,
            None,
        );
        CoTaskMemFree(Some(format as *const c_void));
        initialize_result?;

        state.lock().unwrap().sample_rate = sample_rate;

        let mut buffer = vec![0.0f32; FFT_SIZE];
        let mut buffer_head = 0;
        let mut analyzer = Analyzer::new();
        let mut points = Vec::new();

        let capture: IAudioCaptureClient = audio_client.GetService()?;
        audio_client.Start()?;

        loop {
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

            let mut sample_idx = 0;
            while sample_idx < samples.len() {
                // Pausing freezes the displayed spectrum and discards incoming
                // samples. Resetting the partial frame also prevents the
                // full-buffer/zero-space infinite loop.
                if state.lock().unwrap().is_paused {
                    buffer_head = 0;
                    break;
                }

                if buffer_head == buffer.len() {
                    analyzer.analyze(&buffer, sample_rate, &mut points);

                    buffer.copy_within(HOP_SIZE.., 0);
                    buffer_head = FFT_SIZE - HOP_SIZE;

                    let mut guard = state.lock().unwrap();
                    let slot = guard.frame_count as usize % RING;
                    // Swap so the old slot's allocation is reused next frame.
                    std::mem::swap(&mut guard.frames[slot], &mut points);
                    guard.frame_count += 1;
                    let hwnd = HWND(guard.hwnd as *mut c_void);
                    drop(guard);
                    let _ = PostMessageW(Some(hwnd), WM_FFT_READY, WPARAM(0), LPARAM(0));
                }

                let space = buffer.len() - buffer_head;
                let n = (samples.len() - sample_idx).min(space);
                buffer[buffer_head..buffer_head + n]
                    .copy_from_slice(&samples[sample_idx..sample_idx + n]);
                buffer_head += n;
                sample_idx += n;
            }
        }
    }
}

struct AppState {
    hwnd: isize,
    /// Reassigned points of the last `RING` frames, frame f at f % RING.
    frames: Vec<Vec<Point>>,
    frame_count: u64,
    sample_rate: u32,
    dragging: bool,
    drag_start: POINT,
    resizing: bool,
    resize_start: POINT,
    is_always_on_top: bool,
    mouse_x: i32,
    mouse_y: i32,
    is_paused: bool,
}

/// Stored in GWLP_USERDATA. Renderer is only accessed from the UI thread
/// so it doesn't need the mutex. Shared audio state is behind the Mutex.
struct WindowState {
    state: Arc<Mutex<AppState>>,
    renderer: D2DRenderer,
    raster: Raster,
}

fn run_app() -> ResultAny {
    unsafe {
        let window = Window::new(1024, 768, Some(window_proc))?;

        let d2d_renderer = D2DRenderer::new(window.hwnd())?;

        let state = Arc::new(Mutex::new(AppState {
            hwnd: window.hwnd().0 as isize,
            frames: vec![Vec::new(); RING],
            frame_count: 0,
            sample_rate: 48000,
            dragging: false,
            drag_start: POINT::default(),
            resizing: false,
            resize_start: POINT::default(),
            is_always_on_top: false,
            mouse_x: 0,
            mouse_y: 0,
            is_paused: false,
        }));

        let ws = Box::new(WindowState {
            state: state.clone(),
            renderer: d2d_renderer,
            raster: Raster::new(),
        });
        window.set_user_data(Box::into_raw(ws) as isize);

        std::thread::spawn(move || {
            if let Err(e) = audio_thread_loop(&state) {
                eprintln!("Audio Error: {:?}", e);
            }
        });

        let frame_period = Duration::from_nanos(1_000_000_000 / UI_FPS as u64);
        let mut next_frame = Instant::now();

        while window.handle_events() {
            let now = Instant::now();
            if now >= next_frame {
                let _ = InvalidateRect(Some(window.hwnd()), None, false);

                // Keep UI-only updates responsive at the target display rate.
                // The spectrogram image is redrawn only when a frame arrives
                // or the window changes size.
                next_frame += frame_period;
                if next_frame <= now {
                    // Do not accumulate lateness after a blocked or slow frame.
                    next_frame = now + frame_period;
                }
            } else {
                // Wake immediately for input, but otherwise wait until the next
                // frame deadline instead of polling at maximum speed.
                window.wait_for_events(next_frame - now);
            }
        }
    }

    Ok(())
}

use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};

fn main() -> color_eyre::Result<()> {
    color_eyre::install()?;
    unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2).ok() };
    Ok(run_app()?)
}
