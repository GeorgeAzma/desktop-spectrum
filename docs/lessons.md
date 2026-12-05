# Lessons

- Timings from Claude's shell lie: Windows throttles those processes about 10x, and spawned threads too. Run benchmarks with `Start-Process ... ; $p.PriorityClass='High'`, and expect multithreaded runs there to show no speedup. The app itself opts out of power throttling (`run_unthrottled`), since a live display behind other windows must keep up.
- Offline renders: `cargo test --release render_file -- --ignored` with `SPECTRUM_RAW` (f32 mono 48 kHz, e.g. from `ffmpeg -ac 1 -ar 48000 -f f32le`), `SPECTRUM_OUT` (PPM), optional `SPECTRUM_LOG`, `SPECTRUM_LO`, `SPECTRUM_HI`.
- Taper count was chosen by rendering a tone pair, vibrato and speech: 3 tapers or favouring pitch over time visibly smear vibrato; 2 is the balance.
- Live tests with `Media.SoundPlayer` can silently produce no desktop audio (the output device or mute state is the user's). If the app stays black, check a previous build with the same script before blaming the code; switching to the microphone (M) gives a live source either way.
- Zoom must never re-analyze: analysis depends only on frequency, frames are kept, and a view change only redraws them. An earlier build re-analyzed on every wheel notch and looked broken (black refill), and cached a new window size per zoom, growing memory.

## Strokes along the chirp didn't pay off

Each bin's glide rate comes free from the three transforms
(c = Re(X_dh/X_h) / Im(X_th/X_h), fitted about the means so fades don't count as
glides). Drawing pieces as strokes along it made vibrato no sharper, made two
close beating tones grow horizontal streaks, and drew 3–4× slower. Kept in
`git stash` as "Stroke drawing experiment".

## Blobs on fast glides were edge leakage

A bin that catches a fast glide only through the window's edge reassigns
outside the window. Drawing that as a wide bump at the frame center put blobs
along the line; dropping it is right, since frames that hold the sound measure
it properly.

## A semitone needs the 16 ms window at 440 Hz

At 11.5 ms the readout could no longer tell 440 from 466 Hz. 16 ms tells them
apart within 2 cents.
