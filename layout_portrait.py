"""
layout_portrait.py — Portrait visualizer layout (9:16)
  Background   : dimmed blurred cover art (full frame)
  Top section  : cover art thumbnail (left) + title / artist (right)
  Centre band  : full-width spectrum waveform
  Bottom row   : vectorscope (left) + CDJ scrolling waveform strip (right)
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
_TOP_RATIO      = 0.3     # top section height / frame height  (cover + text)
_BAND_RATIO     = 0.44    # waveform band height / frame height
_VS_WIDTH_RATIO = 0.27    # vectorscope size / frame width
_CDJ_GAP        = 14      # px between VS right edge and CDJ strip left
_CDJ_WINDOW_SECS = 4.0    # total visible time in the CDJ strip (~2 s each side)
_SIDE_MARGIN    = 30      # px inset from left / right edges
_TEXT_GAP       = 12      # px between cover right edge and text block
_VS_WIN         = 2048    # audio samples per vectorscope window
_N_WAVEFORM_COLS = 32000   # pre-computed waveform resolution (columns)
_WRITE_SZ       = 64 * 1024  # 64 KB sub-write chunks for Windows pipe stability

# ── Drop detection tuning ─────────────────────────────────────────────────────
_DROP_BASS_BINS    = 16    # spectrum bins used as "bass" for onset detection
_DROP_THRESHOLD_K  = 2.5   # how many std-devs above mean flux = a drop
_DROP_COOLDOWN_S   = 0.7   # minimum gap (seconds) between two detected drops
_DROP_DECAY_S      = 0.35  # exponential tail after each drop (seconds)
_DROP_FLASH_MAX    = 60    # max global brightness add per channel (0-255)
_DROP_SPEC_BOOST   = 55    # max per-channel boost applied to the waveform bars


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



# ── Layout geometry dataclass ─────────────────────────────────────────────────

@dataclass
class PortraitLayout:
    width:    int;  height:   int
    # Top section (cover thumbnail + title/artist)
    top_h:    int
    cover_sz: int;  cover_x0: int;  cover_y0: int
    text_x:   int;  title_y:  int;  artist_y: int
    # Centre band (full-width waveform)
    band_y0:  int;  band_h:   int;  band_y1:  int
    spec_x0:  int;  spec_w:   int
    # Bottom row (vectorscope left + CDJ strip right)
    vs_x0:    int;  vs_y0:    int;  vs_sz:    int
    cdj_x0:   int;  cdj_w:    int
    cdj_y0:   int;  cdj_h:    int

    @classmethod
    def compute(cls, width: int, height: int) -> 'PortraitLayout':
        # ── Top section ───────────────────────────────────────────────────────
        top_h   = int(height * _TOP_RATIO)

        # ── Centre band: full-width waveform ─────────────────────────────────
        band_h  = int(height * _BAND_RATIO)
        band_y0 = top_h
        band_y1 = band_y0 + band_h
        spec_x0 = _SIDE_MARGIN
        spec_w  = max(1, width - 2 * _SIDE_MARGIN)

        # ── Bottom row ────────────────────────────────────────────────────────
        # VS: square, ~27% of width, fitting within remaining vertical space
        bottom_pad = max(16, (height - band_y1) // 6)
        vs_y0      = band_y1 + bottom_pad
        avail_h    = height - vs_y0 - bottom_pad
        vs_sz      = max(40, min(int(width * _VS_WIDTH_RATIO), avail_h))
        vs_x0      = _SIDE_MARGIN

        # CDJ strip: right of VS, same height as VS
        cdj_x0 = vs_x0 + vs_sz + _CDJ_GAP
        cdj_w  = max(1, width - _SIDE_MARGIN - cdj_x0)
        cdj_y0 = vs_y0
        cdj_h  = vs_sz

        # ── Cover thumbnail ───────────────────────────────────────────────────
        cover_sz = min(top_h - 20, int(width * 0.23))
        cover_y0 = (top_h - cover_sz) // 2
        cover_x0 = _SIDE_MARGIN

        # ── Title / artist, vertically centred in top section ─────────────────
        text_x   = cover_x0 + cover_sz + _TEXT_GAP
        title_y  = top_h // 2 - 26
        artist_y = top_h // 2 + 4

        return cls(
            width=width, height=height,
            top_h=top_h,
            cover_sz=cover_sz, cover_x0=cover_x0, cover_y0=cover_y0,
            text_x=text_x, title_y=title_y, artist_y=artist_y,
            band_y0=band_y0, band_h=band_h, band_y1=band_y1,
            spec_x0=spec_x0, spec_w=spec_w,
            vs_x0=vs_x0, vs_y0=vs_y0, vs_sz=vs_sz,
            cdj_x0=cdj_x0, cdj_w=cdj_w,
            cdj_y0=cdj_y0, cdj_h=cdj_h,
        )


# ── Static frame builder ──────────────────────────────────────────────────────

def _build_static_frame(background: np.ndarray, cover,
                         title: str, artist: str,
                         lo: PortraitLayout) -> np.ndarray:
    """
    Compose all per-video static layers onto the dimmed background:
      - subtle dark card behind the waveform band
      - cover art thumbnail (top section)
      - title / artist text
      - vectorscope dark background + border + crosshair
      - CDJ strip dark background
    Returns (H, W, 3) uint8.
    """
    arr = background.copy().astype(np.float32)

    # Subtle dark card behind the full-width waveform band
    arr[lo.band_y0:lo.band_y1, lo.spec_x0:lo.spec_x0 + lo.spec_w] = (
        arr[lo.band_y0:lo.band_y1, lo.spec_x0:lo.spec_x0 + lo.spec_w] * 0.45 + 5
    ).clip(0, 255)

    # Darken vectorscope region
    arr[lo.vs_y0:lo.vs_y0 + lo.vs_sz, lo.vs_x0:lo.vs_x0 + lo.vs_sz] *= 0.2
    arr = arr.clip(0, 255).astype(np.uint8)

    img  = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Cover thumbnail (top section)
    if cover is not None:
        thumb = cover.convert('RGB').resize((lo.cover_sz, lo.cover_sz), Image.LANCZOS)
        img.paste(thumb, (lo.cover_x0, lo.cover_y0))

    # Title / artist text
    font_t = _load_font(max(14, min(36, lo.cover_sz // 3 + 2)))
    font_a = _load_font(max(10, min(24, lo.cover_sz // 5)))
    if title:
        draw.text((lo.text_x, lo.title_y), title, font=font_t, fill=(240, 240, 240))
    if artist:
        draw.text((lo.text_x, lo.artist_y), artist, font=font_a, fill=(170, 170, 185))

    # CDJ strip dark background + thin border
    draw.rectangle(
        [lo.cdj_x0, lo.cdj_y0, lo.cdj_x0 + lo.cdj_w - 1, lo.cdj_y0 + lo.cdj_h - 1],
        fill=(8, 8, 12), outline=(50, 50, 65), width=1,
    )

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
    Returns (T, vs_sz, vs_sz, 3) uint8 ready for additive blending.
    """
    T    = len(frame_indices)
    out  = np.zeros((T, vs_sz, vs_sz, 3), dtype=np.uint16)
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


# ── CDJ waveform overview + renderer ─────────────────────────────────────────

def _build_waveform_overview(y_mono: np.ndarray, n_cols: int) -> np.ndarray:
    """
    Downsample y_mono to n_cols amplitude columns via RMS.
    Returns (n_cols,) float32 in [0, 1].
    """
    n          = len(y_mono)
    chunk_size = max(1, n // n_cols)
    cols       = min(n_cols, n // chunk_size)
    trunc      = chunk_size * cols
    rms        = np.sqrt((y_mono[:trunc].reshape(cols, chunk_size) ** 2).mean(axis=1))
    peak       = rms.max()
    if peak > 0:
        rms /= peak
    if cols < n_cols:
        rms = np.pad(rms, (0, n_cols - cols))
    return rms.astype(np.float32)


def _build_drop_envelope(spectrum: np.ndarray, n_video_frames: int,
                          fps: float) -> tuple[np.ndarray, int]:
    """
    Detect energy drops (bass onsets) and build a per-video-frame intensity
    envelope: peaks at each detected drop, then exponentially decays to 0.

    Returns
    -------
    envelope  : (n_video_frames,) float32 in [0, 1]
    n_drops   : number of detected drop events (logged for info)
    """
    n_spec = len(spectrum)

    # ── Bass-frequency energy per spectrum frame ──────────────────────────────
    bass = spectrum[:, :_DROP_BASS_BINS].mean(axis=1).astype(np.float64)

    # ── Positive spectral flux = onset strength ───────────────────────────────
    flux      = np.maximum(np.diff(bass, prepend=bass[0]), 0.0)
    mu, sigma = flux.mean(), flux.std()
    threshold = mu + _DROP_THRESHOLD_K * sigma
    if threshold < 1e-10 or sigma < 1e-10:
        return np.zeros(n_video_frames, dtype=np.float32), 0

    # ── Pick drop events with cooldown ────────────────────────────────────────
    spec_fps        = n_spec / (n_video_frames / fps)
    cooldown_frames = max(1, int(_DROP_COOLDOWN_S * spec_fps))
    drop_spec       = np.zeros(n_spec, dtype=np.float32)
    last_drop, n_drops = -cooldown_frames, 0
    for i in range(n_spec):
        if flux[i] > threshold and (i - last_drop) >= cooldown_frames:
            drop_spec[i] = float(min(flux[i] / threshold, 4.0) / 4.0)  # → [0, 1]
            last_drop, n_drops = i, n_drops + 1

    # ── Resample drop impulses to video frames ────────────────────────────────
    vid_idx  = np.round(np.linspace(0, n_spec - 1, n_video_frames)).astype(np.int32)
    drop_vid = drop_spec[vid_idx]

    # ── Exponential decay: instant rise, smooth tail ──────────────────────────
    decay    = float(np.exp(-1.0 / (_DROP_DECAY_S * fps)))
    envelope = np.empty(n_video_frames, dtype=np.float32)
    current  = 0.0
    for i in range(n_video_frames):
        current *= decay
        if drop_vid[i] > current:
            current = float(drop_vid[i])
        envelope[i] = current

    return envelope, n_drops


def _render_cdj_chunk(waveform: np.ndarray, frame_indices: np.ndarray,
                       n_frames: int, cdj_w: int, cdj_h: int,
                       color: tuple, cols_per_pixel: float) -> np.ndarray:
    """
    Pioneer CDJ-style scrolling waveform — playhead fixed at centre, waveform scrolls.
      Left  of playhead = played   (dimmed bars)
      Right of playhead = upcoming (full-brightness bars)
      Playhead = bright white vertical line
    Returns (T, cdj_h, cdj_w, 3) uint8.
    """
    T      = len(frame_indices)
    N      = len(waveform)
    half_w = cdj_w // 2
    half_h = cdj_h // 2
    r, g, b = color

    # ── For each (frame, pixel-col) map to a waveform position ───────────────
    centers    = frame_indices.astype(np.float64) / n_frames * N          # (T,)
    px_offsets = (np.arange(cdj_w, dtype=np.float64) - half_w) * cols_per_pixel  # (cdj_w,)
    wv_pos     = centers[:, np.newaxis] + px_offsets[np.newaxis, :]       # (T, cdj_w)

    valid      = (wv_pos >= 0) & (wv_pos < N)
    wv_idx     = np.clip(wv_pos.astype(np.int32), 0, N - 1)
    amps       = np.where(valid, waveform[wv_idx], 0.0).astype(np.float32) # (T, cdj_w)

    # ── Symmetric bar: height from vertical centre ────────────────────────────
    half_bar = (amps * half_h).astype(np.int32)                           # (T, cdj_w)

    # ── Played = dimmed, upcoming = full brightness ───────────────────────────
    is_past    = np.arange(cdj_w) < half_w                                # (cdj_w,)
    brightness = np.where(is_past, 0.40, 1.0).astype(np.float32)
    r_col = np.clip(r * brightness, 0, 255).astype(np.uint8)              # (cdj_w,)
    g_col = np.clip(g * brightness, 0, 255).astype(np.uint8)
    b_col = np.clip(b * brightness, 0, 255).astype(np.uint8)

    # ── Rasterise: mask[t, y, x] = True where bar covers that pixel ──────────
    row_dist = np.abs(np.arange(cdj_h, dtype=np.int32) - half_h)         # (cdj_h,)
    mask = row_dist[np.newaxis, :, np.newaxis] < half_bar[:, np.newaxis, :]
                                                                           # (T, cdj_h, cdj_w)
    out = np.zeros((T, cdj_h, cdj_w, 3), dtype=np.uint8)
    out[..., 0] = np.where(mask, r_col, 0)
    out[..., 1] = np.where(mask, g_col, 0)
    out[..., 2] = np.where(mask, b_col, 0)

    # ── Playhead: bright white line at centre ─────────────────────────────────
    out[:, :, half_w] = 210

    return out


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_video_portrait(audio_path: str, output_path: str, color: str = None,
                             width: int = 360, height: int = 640, fps: int = 24):
    """Portrait layout (9:16): dimmed cover background, centred waveform + vectorscope,
    cover thumbnail + title / artist, progress bar."""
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
    lo = PortraitLayout.compute(width, height)
    header("Layout  (portrait)")
    kv("top section", f"h={lo.top_h}px  cover={lo.cover_sz}px")
    kv("band",        f"y=[{lo.band_y0},{lo.band_y1}]  {lo.band_h}px")
    kv("spectrum",    f"{lo.spec_w}×{lo.band_h}  (full width)")
    kv("vectorscope", f"{lo.vs_sz}px  bottom-left  y0={lo.vs_y0}")
    kv("CDJ strip",   f"{lo.cdj_w}×{lo.cdj_h}  x0={lo.cdj_x0}")

    # ── Static base frame ─────────────────────────────────────────────────────
    static_base = _build_static_frame(background, cover, title, artist, lo)

    # ── Spectrum lookup tables ────────────────────────────────────────────────
    idx0, idx1, idx2, t_lp, t2_lp = build_lp_index_map(n_bins, lo.spec_w)
    gradient     = build_gradient(lo.band_h)
    bg_strip     = static_base[lo.band_y0:lo.band_y1, lo.spec_x0:lo.spec_x0 + lo.spec_w].copy()
    fts          = frame_to_spec_map(n_frames, n_spec)
    waveform_ov     = _build_waveform_overview(y_mono, _N_WAVEFORM_COLS)
    cdj_cols_per_px = (_N_WAVEFORM_COLS / duration) * (_CDJ_WINDOW_SECS / lo.cdj_w)
    drop_envelope, n_drops = _build_drop_envelope(spectrum, n_frames, fps)
    kv("drops", f"{n_drops} detected")

    # ── Adaptive chunk size ───────────────────────────────────────────────────
    frame_bytes  = height * width * 3
    chunk_frames = max(8, min(CHUNK_FRAMES, MAX_CHUNK_BYTES // frame_bytes))
    if chunk_frames < CHUNK_FRAMES:
        kv("chunk", f"{chunk_frames} fr  [{chunk_frames * frame_bytes / 1024**2:.0f} MB]")

    # ── FFmpeg subprocess ─────────────────────────────────────────────────────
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

    for start in range(0, n_frames, chunk_frames):
        end       = min(start + chunk_frames, n_frames)
        T         = end - start
        spec_rows = fts[start:end]

        # Spectrum strip  →  (T, band_h, spec_w, 3)
        displays   = apply_lp_batch(spectrum[spec_rows], idx0, idx1, idx2, t_lp, t2_lp)
        spec_strip = render_chunk(displays, lo.band_h, rgb_color, gradient, bg_strip)

        # Drop envelope slice for this chunk
        drop_chunk = drop_envelope[start:end]                              # (T,) float32

        # Waveform pulse: bars glow brighter on drops
        if drop_chunk.max() > 0.005:
            pulse      = (drop_chunk[:, np.newaxis, np.newaxis, np.newaxis]
                          * _DROP_SPEC_BOOST).astype(np.int16)
            spec_strip = np.clip(spec_strip.astype(np.int16) + pulse, 0, 255).astype(np.uint8)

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

        # CDJ scrolling waveform strip
        cdj = _render_cdj_chunk(waveform_ov, fi, n_frames, lo.cdj_w, lo.cdj_h, rgb_color,
                                 cdj_cols_per_px)
        full[:, lo.cdj_y0:lo.cdj_y0 + lo.cdj_h, lo.cdj_x0:lo.cdj_x0 + lo.cdj_w] = cdj

        # Full-frame brightness flash on drops
        if drop_chunk.max() > 0.005:
            flash = (drop_chunk[:, np.newaxis, np.newaxis, np.newaxis]
                     * _DROP_FLASH_MAX).astype(np.int16)
            full  = np.clip(full.astype(np.int16) + flash, 0, 255).astype(np.uint8)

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
