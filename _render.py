"""_render.py — accelerator detection and spectrum frame rendering."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from _audio import apply_lp_batch
from _term  import ok, info

# ── Tuneable constants ────────────────────────────────────────────────────────
CHUNK_FRAMES    = 128             # default; layouts may cap this dynamically
MAX_CHUNK_BYTES = 256 * 1024 * 1024  # 256 MB cap per chunk (uint8 RGB out)
BG_R, BG_G, BG_B = 15, 15, 19
FILL_ALPHA = 0.35
FALLOFF    = 0.55


# ── Gradient helper ───────────────────────────────────────────────────────────

def build_gradient(height: int) -> np.ndarray:
    """Returns (H,) float32 alpha values for the vertical fill gradient."""
    rel_y     = np.arange(height, dtype=np.float32) / height
    threshold = 1.0 - FALLOFF
    alpha_lo  = FILL_ALPHA * 0.4
    alpha_hi  = FILL_ALPHA
    return np.where(
        rel_y < threshold,
        alpha_lo,
        alpha_lo + (alpha_hi - alpha_lo) * (rel_y - threshold) / FALLOFF,
    ).astype(np.float32)


# ── Accelerator detection (lazy, runs once on first render_chunk call) ────────

_torch_device = None
_cupy         = None
_numba_render = None
_detected     = False


def _detect() -> None:
    global _torch_device, _cupy, _numba_render, _detected
    _detected = True

    try:
        import torch, torch_directml
        _torch_device = torch_directml.device()
        torch.zeros(1, device=_torch_device)
        ok(f"Accelerator: torch-directml ({torch_directml.device_name(0)})")
        return
    except Exception:
        pass

    try:
        import cupy as _cp
        _cp.zeros(1)
        _cupy = _cp
        ok("Accelerator: CuPy (NVIDIA CUDA)")
        return
    except Exception:
        pass

    try:
        from numba import njit, prange
        import numba as _nm

        @njit(parallel=True, cache=True, fastmath=True)
        def _numba_kernel(displays, height, r, g, b, gradient, bg):
            T, W = displays.shape
            out  = np.empty((T, height, W, 3), dtype=np.uint8)
            for t in prange(T):
                for x in range(W):
                    cy = int(height - displays[t, x] * height)
                    if cy < 0:       cy = 0
                    if cy >= height: cy = height - 1
                    for y in range(height):
                        alpha = gradient[y] if y >= cy else np.float32(0.0)
                        out[t, y, x, 0] = np.uint8(min(255, int(np.float32(bg[y, x, 0]) + alpha * (r - np.float32(bg[y, x, 0])))))
                        out[t, y, x, 1] = np.uint8(min(255, int(np.float32(bg[y, x, 1]) + alpha * (g - np.float32(bg[y, x, 1])))))
                        out[t, y, x, 2] = np.uint8(min(255, int(np.float32(bg[y, x, 2]) + alpha * (b - np.float32(bg[y, x, 2])))))
                    out[t, cy,         x, 0] = np.uint8(r)
                    out[t, cy,         x, 1] = np.uint8(g)
                    out[t, cy,         x, 2] = np.uint8(b)
                    if cy + 1 < height:
                        out[t, cy + 1, x, 0] = np.uint8(r)
                        out[t, cy + 1, x, 1] = np.uint8(g)
                        out[t, cy + 1, x, 2] = np.uint8(b)
            return out

        _numba_render = _numba_kernel
        ok(f"Accelerator: numba parallel JIT ({_nm.get_num_threads()} threads)")
        return
    except Exception:
        pass

    info("Accelerator: numpy + multiprocessing")


# ── Per-backend render implementations ───────────────────────────────────────

def _render_numpy(displays: np.ndarray, height: int,
                  color: tuple, gradient: np.ndarray,
                  bg: np.ndarray) -> np.ndarray:
    T, W = displays.shape
    r, g, b  = color
    curve_y  = np.clip((height - displays * height).astype(np.int32), 0, height - 1)
    y_coords = np.arange(height, dtype=np.int32).reshape(1, height, 1)
    mask     = y_coords >= curve_y[:, np.newaxis, :]
    alpha_2d = gradient.reshape(1, height, 1) * mask
    bg_f     = bg.astype(np.float32)
    frames   = np.empty((T, height, W, 3), dtype=np.float32)
    for c, val in enumerate((r, g, b)):
        bg_c = bg_f[np.newaxis, :, :, c]
        frames[..., c] = bg_c + alpha_2d * (val - bg_c)
    t_idx = np.arange(T).reshape(-1, 1)
    w_idx = np.arange(W).reshape(1, -1)
    for row in (curve_y, np.minimum(curve_y + 1, height - 1)):
        frames[t_idx, row, w_idx, 0] = r
        frames[t_idx, row, w_idx, 1] = g
        frames[t_idx, row, w_idx, 2] = b
    return frames.clip(0, 255).astype(np.uint8)


def _render_torch(displays: np.ndarray, height: int,
                  color: tuple, gradient: np.ndarray,
                  bg: np.ndarray) -> np.ndarray:
    import torch
    dev     = _torch_device
    T, W    = displays.shape
    r, g, b = color
    d       = torch.as_tensor(displays, device=dev, dtype=torch.float32)
    g_t     = torch.as_tensor(gradient, device=dev, dtype=torch.float32)
    bg_t    = torch.as_tensor(bg,       device=dev, dtype=torch.float32)
    curve_y = torch.clamp((height - d * height).to(torch.int64), 0, height - 1)
    y_c     = torch.arange(height, device=dev, dtype=torch.int64).view(1, height, 1)
    mask    = y_c >= curve_y.unsqueeze(1)
    alpha   = g_t.view(1, height, 1) * mask.float()
    frames  = torch.empty(T, height, W, 3, device=dev, dtype=torch.float32)
    for c, val in enumerate((float(r), float(g), float(b))):
        frames[..., c] = bg_t[..., c].unsqueeze(0) + alpha * (val - bg_t[..., c].unsqueeze(0))
    t_idx = torch.arange(T, device=dev, dtype=torch.int64).view(-1, 1)
    w_idx = torch.arange(W, device=dev, dtype=torch.int64).view(1, -1)
    for row in (curve_y, torch.clamp(curve_y + 1, max=height - 1)):
        frames[t_idx, row, w_idx, 0] = float(r)
        frames[t_idx, row, w_idx, 1] = float(g)
        frames[t_idx, row, w_idx, 2] = float(b)
    return frames.clamp(0, 255).to(torch.uint8).cpu().numpy()


def _render_cupy(displays: np.ndarray, height: int,
                 color: tuple, gradient: np.ndarray,
                 bg: np.ndarray) -> np.ndarray:
    cp      = _cupy
    T, W    = displays.shape
    r, g, b = color
    d       = cp.asarray(displays)
    g_cp    = cp.asarray(gradient)
    bg_cp   = cp.asarray(bg, dtype=cp.float32)
    curve_y = cp.clip((height - d * height).astype(cp.int32), 0, height - 1)
    y_c     = cp.arange(height, dtype=cp.int32).reshape(1, height, 1)
    mask    = y_c >= curve_y[:, cp.newaxis, :]
    alpha   = g_cp.reshape(1, height, 1) * mask
    frames  = cp.empty((T, height, W, 3), dtype=cp.float32)
    for c, val in enumerate((r, g, b)):
        frames[..., c] = bg_cp[cp.newaxis, :, :, c] + alpha * (val - bg_cp[cp.newaxis, :, :, c])
    t_idx = cp.arange(T).reshape(-1, 1)
    w_idx = cp.arange(W).reshape(1, -1)
    for row in (curve_y, cp.minimum(curve_y + 1, height - 1)):
        frames[t_idx, row, w_idx, 0] = r
        frames[t_idx, row, w_idx, 1] = g
        frames[t_idx, row, w_idx, 2] = b
    return cp.asnumpy(frames.clip(0, 255).astype(cp.uint8))


# ── Public API ────────────────────────────────────────────────────────────────

def render_chunk(displays: np.ndarray, height: int,
                 color: tuple, gradient: np.ndarray,
                 bg: np.ndarray) -> np.ndarray:
    """Dispatch to best available backend. Detects accelerator on first call."""
    if not _detected:
        _detect()
    if _torch_device is not None:
        return _render_torch(displays, height, color, gradient, bg)
    if _cupy is not None:
        return _render_cupy(displays, height, color, gradient, bg)
    if _numba_render is not None:
        r, g, b = color
        return _numba_render(displays, height, r, g, b, gradient, bg)
    return _render_numpy(displays, height, color, gradient, bg)


def n_workers_for(height: int, width: int) -> int:
    """
    Return the appropriate worker count:
      GPU / numba → 1 (parallelism is internal)
      CPU numpy   → RAM-capped multiprocessing count
    """
    if not _detected:
        _detect()
    if _torch_device is not None or _cupy is not None or _numba_render is not None:
        return 1
    mem_per = height * width * 3 * CHUNK_FRAMES * 6
    safe    = max(1, (3 * 1024 ** 3) // mem_per)
    return min(mp.cpu_count(), safe)


# ── Multiprocessing worker (module-level — required for Windows spawn) ────────

def _render_worker(args) -> bytes:
    """Render one chunk of frames in a subprocess."""
    spec_chunk, idx0, idx1, idx2, t_lp, t2_lp, height, color, gradient, bg = args
    displays = apply_lp_batch(spec_chunk, idx0, idx1, idx2, t_lp, t2_lp)
    return render_chunk(displays, height, color, gradient, bg).tobytes()
