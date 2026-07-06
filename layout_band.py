"""
layout_band.py — Landscape visualizer layout (16:9)
  Centre band : cover art thumbnail (left) + spectrum waveform (right)
  Text         : title / artist below the band
  Vectorscope  : Lissajous L-vs-R in the bottom-left corner
"""
from __future__ import annotations

import os
import time
import queue
import threading
import subprocess
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _audio  import (SR, load_audio, analyze_spectrum,
                     build_lp_index_map, apply_lp_batch, frame_to_spec_map)
from _cover  import extract_cover_art, make_background_frame, resolve_color
from _render import (CHUNK_FRAMES, MAX_CHUNK_BYTES, BG_R, BG_G, BG_B,
                     build_gradient, render_chunk, n_workers_for, _render_worker)
from _term   import info, ok, warn, error, header, kv, progress, progress_done, banner

# ── Layout constants ──────────────────────────────────────────────────────────
_BAND_RATIO  = 0.38         # band height / frame height
_THUMB_GAP   = 16           # px between thumbnail right edge and spectrum
_TEXT_GAP    = 12           # px between band bottom and first text line
_VS_RATIO    = 0.14         # vectorscope size / min(width, height)
_VS_MARGIN   = 20           # px from bottom/left frame edges
_SIDE_MARGIN = 40           # px inset from left and right frame edges
_VS_WIN      = 2048         # audio samples per vectorscope window
_WRITE_SZ    = 64 * 1024    # 64 KB sub-write chunks for Windows pipe stability


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_metadata(audio_path: str):
    """Return (title, artist) strings from audio tags, or ('', '')."""
    try:
        from mutagen import File as MF
        f = MF(audio_path)
        if not f or not f.tags:
            return '', ''
        tags = f.tags

        def _pull(key_id3, key_mp4):
            v = tags.get(key_id3) or tags.get(key_mp4)
            if v is None:
                return ''
            if hasattr(v, 'text'):
                return v.text[0] if v.text else ''
            if isinstance(v, list):
                return str(v[0]) if v else ''
            return str(v)

        return _pull('TIT2', '\xa9nam').strip(), _pull('TPE1', '\xa9ART').strip()
    except Exception:
        return '', ''



def _load_font(size: int):
    for path in [
        'C:/Windows/Fonts/segoeui.ttf',
        'C:/Windows/Fonts/arial.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ── Layout geometry dataclass ────────────────────────────────────────────────

@dataclass
class Layout:
    width:    int;  height:   int
    band_y0:  int;  band_h:   int
    band_y1:  int
    thumb_x0: int;  thumb_w:  int
    spec_x0:  int;  spec_w:   int
    vs_x0:    int;  vs_y0:    int;  vs_sz: int
    bar_x0:   int;  bar_x1:   int
    bar_y0:   int;  bar_h:    int
    bar_w:    int

    @classmethod
    def compute(cls, width: int, height: int) -> 'Layout':
        band_h   = int(height * _BAND_RATIO)
        band_y0  = (height - band_h) // 2
        band_y1  = band_y0 + band_h
        thumb_x0 = _SIDE_MARGIN
        thumb_w  = min(band_h, (width - 2 * _SIDE_MARGIN) // 3)
        spec_x0  = thumb_x0 + thumb_w + _THUMB_GAP
        spec_w   = max(1, width - spec_x0 - _SIDE_MARGIN)
        vs_sz    = max(60, int(min(width, height) * _VS_RATIO))
        vs_x0    = _SIDE_MARGIN
        vs_y0    = height - _VS_MARGIN - vs_sz
        bar_h    = max(3, height // 250)
        bar_y0   = band_y1 - bar_h
        bar_x0   = _SIDE_MARGIN
        bar_x1   = width - _SIDE_MARGIN
        bar_w    = max(1, bar_x1 - bar_x0)
        return cls(width=width, height=height,
                   band_y0=band_y0, band_h=band_h, band_y1=band_y1,
                   thumb_x0=thumb_x0, thumb_w=thumb_w,
                   spec_x0=spec_x0, spec_w=spec_w,
                   vs_x0=vs_x0, vs_y0=vs_y0, vs_sz=vs_sz,
                   bar_x0=bar_x0, bar_x1=bar_x1,
                   bar_y0=bar_y0, bar_h=bar_h, bar_w=bar_w)


# ── Static frame builder ──────────────────────────────────────────────────────

def _build_static_frame(background: np.ndarray, cover,
                         title: str, artist: str,
                         lo: Layout) -> np.ndarray:
    """
    Compose all per-video static layers onto the blurred background:
      - subtle dark card behind the band
      - cover art thumbnail with rounded corners
      - separator line
      - title / artist text below band
      - empty progress-bar track
      - vectorscope dark background + border + crosshair

    Returns (H, W, 3) uint8.
    """
    arr = background.copy().astype(np.float32)

    # Dark card behind the band (frosted-glass feel)
    arr[lo.band_y0:lo.band_y1, _SIDE_MARGIN:lo.width - _SIDE_MARGIN] = (
        arr[lo.band_y0:lo.band_y1, _SIDE_MARGIN:lo.width - _SIDE_MARGIN] * 0.45 + 5
    ).clip(0, 255)

    # Darken vectorscope region
    arr[lo.vs_y0:lo.vs_y0 + lo.vs_sz, lo.vs_x0:lo.vs_x0 + lo.vs_sz] *= 0.2
    arr = arr.clip(0, 255).astype(np.uint8)

    img  = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Cover thumbnail
    if cover is not None:
        thumb = cover.convert('RGB').resize((lo.thumb_w, lo.band_h), Image.LANCZOS)
        img.paste(thumb, (lo.thumb_x0, lo.band_y0))

    # Thin separator between thumbnail and spectrum
    sx = lo.thumb_x0 + lo.thumb_w + _THUMB_GAP // 2
    draw.line([(sx, lo.band_y0 + 8), (sx, lo.band_y1 - 8)],
              fill=(80, 80, 95), width=1)

    # Title / artist text below band
    font_t = _load_font(max(14, min(40, lo.band_h // 7)))
    font_a = _load_font(max(10, min(26, lo.band_h // 11)))
    tx = lo.spec_x0
    ty = lo.band_y1 + _TEXT_GAP
    if title:
        draw.text((tx, ty), title,  font=font_t, fill=(240, 240, 240))
        ty += font_t.getbbox(title)[3] + 4
    if artist:
        draw.text((tx, ty), artist, font=font_a, fill=(170, 170, 185))

    # Empty progress bar track
    if lo.bar_x1 > lo.bar_x0 and lo.bar_y0 + lo.bar_h <= lo.height:
        draw.rectangle([lo.bar_x0, lo.bar_y0, lo.bar_x1 - 1, lo.bar_y0 + lo.bar_h - 1],
                       fill=(45, 45, 58))

    # Vectorscope border + centre crosshair
    draw.rectangle(
        [lo.vs_x0, lo.vs_y0, lo.vs_x0 + lo.vs_sz - 1, lo.vs_y0 + lo.vs_sz - 1],
        outline=(55, 55, 70), width=1,
    )
    mx = lo.vs_x0 + lo.vs_sz // 2
    my = lo.vs_y0 + lo.vs_sz // 2
    draw.line([(lo.vs_x0 + 2, my), (lo.vs_x0 + lo.vs_sz - 3, my)], fill=(30, 30, 42), width=1)
    draw.line([(mx, lo.vs_y0 + 2), (mx, lo.vs_y0 + lo.vs_sz - 3)], fill=(30, 30, 42), width=1)

    return np.array(img, dtype=np.uint8)


# ── Vectorscope renderer ──────────────────────────────────────────────────────

def _render_vs_chunk(y_L: np.ndarray, y_R: np.ndarray,
                      frame_indices: np.ndarray,
                      fps: float, sr: int,
                      vs_sz: int, color: tuple) -> np.ndarray:
    """
    Lissajous (L on X-axis, R on Y-axis) for each frame in the chunk.
    Dense regions accumulate additively → natural glow where paths cross.
    Returns (T, vs_sz, vs_sz, 3) uint8 ready for additive blending.
    """
    T    = len(frame_indices)
    out  = np.zeros((T, vs_sz, vs_sz, 3), dtype=np.uint16)  # uint16 for safe accumulation
    r, g, b  = color
    half     = _VS_WIN // 2
    n_samp   = len(y_L)
    scale    = (vs_sz - 1) * 0.5

    for i, fi in enumerate(frame_indices):
        c  = int(int(fi) / fps * sr)
        s  = max(0, c - half)
        e  = min(n_samp, s + _VS_WIN)
        L  = y_L[s:e]
        R  = y_R[s:e]
        xp = np.clip(((L + 1.0) * scale).astype(np.int32), 0, vs_sz - 1)
        yp = np.clip(((1.0 - (R + 1.0) * 0.5) * (vs_sz - 1)).astype(np.int32), 0, vs_sz - 1)
        np.add.at(out[i, :, :, 0], (yp, xp), r)
        np.add.at(out[i, :, :, 1], (yp, xp), g)
        np.add.at(out[i, :, :, 2], (yp, xp), b)

    return out.clip(0, 255).astype(np.uint8)


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_video_landscape(audio_path: str, output_path: str, color: str = None,
                             width: int = 1280, height: int = 720, fps: int = 24):
    """Landscape layout (16:9): centred band (cover + spectrum) + title text + vectorscope."""
    banner()

    # ── Cover art + colour ────────────────────────────────────────────────────
    cover = extract_cover_art(audio_path)
    if cover is not None:
        background = make_background_frame(cover, width, height)
        ok(f"Cover art    {cover.size[0]}×{cover.size[1]}")
    else:
        background = np.full((height, width, 3), [BG_R, BG_G, BG_B], dtype=np.uint8)
        warn("No cover art — solid background")

    rgb_color = resolve_color(cover, color)
    if color is not None:
        info(f"Colour  {color}  →  RGB{rgb_color}")
    elif cover is not None:
        info(f"Auto colour  RGB{rgb_color}")
    else:
        info(f"Default colour  RGB{rgb_color}")

    # ── Metadata ──────────────────────────────────────────────────────────────
    title, artist = _get_metadata(audio_path)
    if title or artist:
        info(f"Metadata     {title!r} · {artist!r}")

    # ── Audio (single decode) ─────────────────────────────────────────────────
    header("Analysing")
    kv("file", os.path.basename(audio_path))
    y_mono, y_L, y_R = load_audio(audio_path)
    spectrum = analyze_spectrum(y_mono)
    n_spec   = len(spectrum)
    n_bins   = spectrum.shape[1]
    duration = len(y_mono) / SR
    n_frames = int(duration * fps)
    kv("duration", f"{duration:.2f}s")
    kv("frames",   f"{n_frames} @ {fps} fps")
    kv("resolution", f"{width}×{height}")

    # ── Layout ────────────────────────────────────────────────────────────────
    lo = Layout.compute(width, height)
    header("Layout")
    kv("band",        f"y=[{lo.band_y0},{lo.band_y1}]  {lo.band_h}px")
    kv("thumbnail",   f"{lo.thumb_w}px")
    kv("spectrum",    f"{lo.spec_w}×{lo.band_h}")
    kv("vectorscope", f"{lo.vs_sz}px")

    # ── Static base frame ─────────────────────────────────────────────────────
    static_base = _build_static_frame(background, cover, title, artist, lo)

    # ── Spectrum lookup tables (strip region only) ────────────────────────────
    idx0, idx1, idx2, t_lp, t2_lp = build_lp_index_map(n_bins, lo.spec_w)
    gradient     = build_gradient(lo.band_h)
    bg_strip     = static_base[lo.band_y0:lo.band_y1, lo.spec_x0:lo.spec_x0 + lo.spec_w].copy()
    fts          = frame_to_spec_map(n_frames, n_spec)
    j_idx        = np.arange(lo.bar_w, dtype=np.int32)   # pre-computed, reused each chunk

    # ── Adaptive chunk size ───────────────────────────────────────────────────
    frame_bytes  = height * width * 3
    chunk_frames = max(8, min(CHUNK_FRAMES, MAX_CHUNK_BYTES // frame_bytes))
    if chunk_frames < CHUNK_FRAMES:
        kv("chunk", f"{chunk_frames} fr  [{chunk_frames * frame_bytes / 1024**2:.0f} MB]")

    # ── FFmpeg subprocess ──────────────────────────────────────────────────────
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
        '-r', str(fps), '-i', '-',
        '-i', audio_path,
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
        '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-shortest',
        output_path,
    ]
    try:
        process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
    except FileNotFoundError:
        error('ffmpeg not found — install it and add to PATH.')
        raise

    stderr_buf: list = []
    def _drain():
        for ln in process.stderr:
            stderr_buf.append(ln.decode(errors='replace').rstrip())
    threading.Thread(target=_drain, daemon=True).start()

    write_q:   queue.Queue = queue.Queue()
    write_err: list        = []
    written    = [0]

    def _writer():
        try:
            while True:
                data = write_q.get()
                if data is None:
                    break
                mv = memoryview(data)
                for off in range(0, len(mv), _WRITE_SZ):
                    process.stdin.write(mv[off:off + _WRITE_SZ])
                    process.stdin.flush()
                written[0] += len(data) // frame_bytes
        except Exception as exc:
            write_err.append(exc)

    _wt = threading.Thread(target=_writer, daemon=True)
    _wt.start()

    # ── Render loop ───────────────────────────────────────────────────────────
    t0 = time.perf_counter()

    c_on = np.array(rgb_color, dtype=np.uint8)   # progress bar accent, constant

    for start in range(0, n_frames, chunk_frames):
        end       = min(start + chunk_frames, n_frames)
        T         = end - start
        spec_rows = fts[start:end]

        # Spectrum strip  →  (T, band_h, spec_w, 3)
        displays   = apply_lp_batch(spectrum[spec_rows], idx0, idx1, idx2, t_lp, t2_lp)
        spec_strip = render_chunk(displays, lo.band_h, rgb_color, gradient, bg_strip)

        # Full frames: broadcast static base, then insert spectrum strip
        full = np.empty((T, height, width, 3), dtype=np.uint8)
        full[:] = static_base
        full[:, lo.band_y0:lo.band_y1, lo.spec_x0:lo.spec_x0 + lo.spec_w] = spec_strip

        # Vectorscope overlay (additive blend)
        fi  = np.arange(start, end, dtype=np.int64)
        vs  = _render_vs_chunk(y_L, y_R, fi, fps, SR, lo.vs_sz, rgb_color)
        roi = full[:, lo.vs_y0:lo.vs_y0 + lo.vs_sz, lo.vs_x0:lo.vs_x0 + lo.vs_sz].astype(np.int16)
        full[:, lo.vs_y0:lo.vs_y0 + lo.vs_sz, lo.vs_x0:lo.vs_x0 + lo.vs_sz] = \
            np.clip(roi + vs.astype(np.int16), 0, 255).astype(np.uint8)

        # Progress bar — fill played portion with accent colour
        prog_xs = ((np.arange(start, end, dtype=np.float32) / n_frames)
                   * lo.bar_w).astype(np.int32)                              # (T,)
        filled  = (j_idx[np.newaxis, :] <
                   prog_xs[:, np.newaxis])[:, np.newaxis, :, np.newaxis]     # (T,1,bar_w,1)
        bar_sec = full[:, lo.bar_y0:lo.bar_y0 + lo.bar_h, lo.bar_x0:lo.bar_x1]
        full[:, lo.bar_y0:lo.bar_y0 + lo.bar_h, lo.bar_x0:lo.bar_x1] = \
            np.where(filled, c_on, bar_sec)

        write_q.put(full.tobytes())

        if write_err:
            break

        elapsed = time.perf_counter() - t0
        spd = end / elapsed if elapsed else 0
        eta = (n_frames - end) / spd if spd else 0
        progress('Rendering', end, n_frames, spd, eta)

    progress_done('Rendering', n_frames, time.perf_counter() - t0)
    write_q.put(None)

    # Encoding drain phase
    enc_t0 = time.perf_counter()
    while _wt.is_alive():
        w   = written[0]
        el  = time.perf_counter() - enc_t0
        spd = w / el if el > 0.5 else 0
        eta = (n_frames - w) / spd if spd > 0 else 0
        progress('Encoding', w, n_frames, spd, eta)
        time.sleep(0.25)
    _wt.join()
    progress_done('Encoding', n_frames, time.perf_counter() - enc_t0)

    process.stdin.close()
    process.wait()

    if write_err:
        raise write_err[0]
    if process.returncode != 0:
        raise RuntimeError('FFmpeg error:\n' + '\n'.join(stderr_buf[-20:]))

    ok(f'Done in {time.perf_counter() - t0:.1f}s  →  {output_path}')
