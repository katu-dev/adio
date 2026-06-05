# adio — Audio Visualizer Video Generator

A Python CLI tool that renders a synchronized spectrogram video from any audio file.
Supports two visual layouts, GPU acceleration, and auto-extracts cover art and accent colour from audio tags.

---

## Layouts

### Band layout (default)
A horizontal centre band with cover art thumbnail, spectrum waveform, title/artist text, and a Lissajous vectorscope.

### Legacy layout (`--legacy`)
Full-height spectrogram filling the entire frame, original design.

---

## Requirements

- Python 3.9+
- [FFmpeg](https://ffmpeg.org/download.html) — must be on `PATH`

**Install FFmpeg:**

| Platform | Command |
|---|---|
| Windows | `choco install ffmpeg` |
| macOS | `brew install ffmpeg` |
| Linux | `sudo apt install ffmpeg` |

---

## Installation

```bash
git clone https://github.com/your-username/adio.git
cd adio
pip install -r requirements.txt
```

**Optional GPU acceleration** (pick one, improves render speed significantly):

```bash
pip install torch torch-directml   # AMD / any DirectX 12 GPU (Windows)
pip install cupy-cuda12x           # NVIDIA CUDA
pip install numba                  # CPU parallel JIT (any GPU-less machine)
```

---

## Usage

```bash
python spectrum_video.py <audio> <output.mp4> [options]
```

| Argument | Description |
|---|---|
| `audio` | Input audio file (MP3, FLAC, WAV, M4A, …) |
| `output` | Output video file (MP4 recommended) |
| `--color` | Hex accent colour e.g. `#6366f1` — auto-detected from cover art if omitted |
| `--width` | Frame width in pixels (default: `360`) |
| `--height` | Frame height in pixels (default: `640`) |
| `--fps` | Frames per second (default: `24`) |
| `--legacy` | Use the legacy full-height spectrogram layout |

### Examples

```bash
# Band layout, auto colour from cover art
python spectrum_video.py song.mp3 output.mp4

# Custom colour, 1080p
python spectrum_video.py song.mp3 output.mp4 --color "#a855f7" --width 1080 --height 1920

# Legacy layout at 60 fps
python spectrum_video.py track.flac output.mp4 --legacy --fps 60
```

### Colour presets

`#6366f1` indigo · `#a855f7` purple · `#ec4899` pink · `#3b82f6` blue · `#22c55e` green · `#f97316` orange

---

## Project structure

```
adio/
├── spectrum_video.py   — CLI entry point
├── layout_band.py      — Band layout (cover + spectrum + vectorscope)
├── layout_legacy.py    — Legacy full-height spectrogram layout
├── _audio.py           — Audio loading & spectral analysis
├── _cover.py           — Cover art extraction, background, colour helpers
├── _render.py          — Accelerator detection & frame rendering backends
├── _term.py            — Coloured terminal output & progress bars
├── requirements.txt
└── demo/               — Example output videos
```

---

## How it works

1. **Single audio decode** — `librosa` loads stereo audio once; mono is derived from the stereo mix
2. **STFT analysis** — Short-Time Fourier Transform extracts per-frame frequency data
3. **Log-parabolic interpolation** — Maps FFT bins onto display columns with smooth logarithmic scaling
4. **Frame rendering** — Vectorised NumPy (or GPU via torch-directml / CuPy / numba) renders chunks in parallel
5. **FFmpeg pipe** — Raw RGB frames are streamed directly to FFmpeg; no temporary files are written

---

## Troubleshooting

**`ffmpeg not found`** — Install FFmpeg and ensure it is on your `PATH`.

**Slow render** — Install one of the optional GPU/JIT packages listed above. The tool prints the detected accelerator at startup.

**No cover art / colour** — Pass `--color "#rrggbb"` explicitly, or embed cover art in your audio file tags.

---

## License

This project is provided as-is for personal and commercial use.
