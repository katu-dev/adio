"""layout_legacy.py — Full-height spectrogram layout (original design)."""
from __future__ import annotations

import os
import time
import queue
import threading
import subprocess
import multiprocessing as mp

import numpy as np

from _audio  import (load_audio, analyze_spectrum,
                     build_lp_index_map, apply_lp_batch, frame_to_spec_map)
from _cover  import extract_cover_art, make_background_frame, resolve_color
from _render import (CHUNK_FRAMES, MAX_CHUNK_BYTES, BG_R, BG_G, BG_B,
                     build_gradient, render_chunk, n_workers_for, _render_worker)
from _term   import info, ok, warn, error, header, kv, progress, progress_done

_WRITE_SZ = 64 * 1024    # 64 KB sub-write chunks for Windows pipe stability


def generate_video(audio_path: str, output_path: str, color: str = None,
                   width: int = 360, height: int = 640, fps: int = 24):
    """
    Legacy full-height spectrogram layout.
    Chunks of frames are vectorised and streamed as raw RGB to FFmpeg
    via a background writer thread (no disk I/O for frames).
    """
    # ── Cover art + colour ────────────────────────────────────────────────────
    cover = extract_cover_art(audio_path)
    if cover is not None:
        background = make_background_frame(cover, width, height)
        ok(f"Cover art    {cover.size[0]}×{cover.size[1]}")
    else:
        background = np.full((height, width, 3), [BG_R, BG_G, BG_B], dtype=np.uint8)
        warn("No cover art — using solid background")

    rgb_color = resolve_color(cover, color)
    if color is not None:
        info(f"Colour  {color}  →  RGB{rgb_color}")
    elif cover is not None:
        info(f"Auto colour  RGB{rgb_color}")
    else:
        info(f"Default colour  RGB{rgb_color}")

    # ── Audio ─────────────────────────────────────────────────────────────────
    header("Analysing")
    kv("file", os.path.basename(audio_path))
    y_mono, _y_L, _y_R = load_audio(audio_path)
    spectrum = analyze_spectrum(y_mono)
    n_spec   = len(spectrum)
    n_bins   = spectrum.shape[1]
    from _audio import SR
    duration = len(y_mono) / SR
    n_frames = int(duration * fps)
    kv("duration",   f"{duration:.2f}s")
    kv("frames",     f"{n_frames} @ {fps} fps")
    kv("resolution", f"{width}×{height}")

    # ── Pre-compute lookup tables ─────────────────────────────────────────────
    idx0, idx1, idx2, t_lp, t2_lp = build_lp_index_map(n_bins, width)
    gradient     = build_gradient(height)
    fts          = frame_to_spec_map(n_frames, n_spec)
    frame_bytes  = height * width * 3
    chunk_frames = max(8, min(CHUNK_FRAMES, MAX_CHUNK_BYTES // frame_bytes))
    if chunk_frames < CHUNK_FRAMES:
        kv("chunk", f"{chunk_frames} fr  [{chunk_frames * frame_bytes / 1024**2:.0f} MB]")

    n_workers = n_workers_for(height, width)
    if n_workers > 1:
        kv("workers", str(n_workers))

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
        error("FFmpeg not found — install it and add to PATH.")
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

    writer = threading.Thread(target=_writer, daemon=True)
    writer.start()

    # ── Build chunk args ──────────────────────────────────────────────────────
    chunk_args = []
    chunk_ends = []
    for start in range(0, n_frames, chunk_frames):
        end = min(start + chunk_frames, n_frames)
        chunk_args.append((
            spectrum[fts[start:end]],
            idx0, idx1, idx2, t_lp, t2_lp,
            height, rgb_color, gradient, background,
        ))
        chunk_ends.append(end)

    def _report(done, elapsed):
        spd = done / elapsed if elapsed else 0
        progress('Rendering', done, n_frames, spd,
                 (n_frames - done) / spd if spd else 0)

    # ── Render loop ───────────────────────────────────────────────────────────
    header("Rendering")
    t0 = time.perf_counter()

    if n_workers == 1:
        for i, args in enumerate(chunk_args):
            write_q.put(_render_worker(args))
            _report(chunk_ends[i], time.perf_counter() - t0)
            if write_err:
                break
    else:
        with mp.Pool(n_workers) as pool:
            for i, chunk_bytes in enumerate(
                    pool.imap(_render_worker, chunk_args, chunksize=1)):
                write_q.put(chunk_bytes)
                _report(chunk_ends[i], time.perf_counter() - t0)
                if write_err:
                    break

    progress_done('Rendering', n_frames, time.perf_counter() - t0)
    write_q.put(None)

    enc_t0 = time.perf_counter()
    while writer.is_alive():
        w  = written[0]
        el = time.perf_counter() - enc_t0
        spd = w / el if el > 0.5 else 0
        progress('Encoding', w, n_frames, spd,
                 (n_frames - w) / spd if spd > 0 else 0)
        time.sleep(0.25)
    writer.join()
    progress_done('Encoding', n_frames, time.perf_counter() - enc_t0)

    process.stdin.close()
    process.wait()

    if write_err:
        raise write_err[0]
    if process.returncode != 0:
        raise RuntimeError("FFmpeg error:\n" + "\n".join(stderr_buf[-20:]))

    ok(f"Done in {time.perf_counter() - t0:.1f}s  →  {output_path}")
