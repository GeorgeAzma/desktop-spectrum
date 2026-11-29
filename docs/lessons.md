# Lessons

- Timings from Claude's shell lie: Windows throttles those processes about 10x, and spawned threads too. Run benchmarks with `Start-Process ... ; $p.PriorityClass='High'`, and expect multithreaded runs there to show no speedup. The app itself opts out of power throttling (`run_unthrottled`), since a live display behind other windows must keep up.
- Offline renders: `cargo test --release render_file -- --ignored` with `SPECTRUM_RAW` (f32 mono 48 kHz, e.g. from `ffmpeg -ac 1 -ar 48000 -f f32le`), `SPECTRUM_OUT` (PPM), optional `SPECTRUM_LOG`, `SPECTRUM_LO`, `SPECTRUM_HI`.
- Taper count was chosen by rendering a tone pair, vibrato and speech: 3 tapers or favouring pitch over time visibly smear vibrato; 2 is the balance.
