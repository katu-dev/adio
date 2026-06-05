"""_cover.py — cover art extraction, background generation, and colour helpers."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

try:
    from mutagen import File as _MutaFile
    _HAS_MUTAGEN = True
except ImportError:
    _HAS_MUTAGEN = False


DEFAULT_COLOR = (99, 102, 241)   # indigo fallback


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse a hex colour string (e.g. '#6366f1') into an (r, g, b) tuple."""
    h = hex_color.lstrip('#')
    if len(h) != 6:
        raise ValueError(f"Hex colour must be 6 characters, got {hex_color!r}")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def extract_cover_art(audio_path: str) -> Image.Image | None:
    """Return the embedded cover art as a PIL Image, or None."""
    if not _HAS_MUTAGEN:
        return None
    try:
        audio = _MutaFile(audio_path)
        if audio is None or audio.tags is None:
            return None
        tags = audio.tags
        for key in tags.keys():
            if key.startswith('APIC'):
                return Image.open(io.BytesIO(tags[key].data))
        if 'covr' in tags:
            return Image.open(io.BytesIO(bytes(tags['covr'][0])))
        if hasattr(audio, 'pictures') and audio.pictures:
            return Image.open(io.BytesIO(audio.pictures[0].data))
    except Exception:
        pass
    return None


def make_background_frame(cover: Image.Image, width: int, height: int,
                           darken: float = 0.35) -> np.ndarray:
    """Resize, blur, and darken cover art into a (H, W, 3) uint8 background."""
    blur_r      = max(8, min(width, height) // 18)
    img         = cover.convert('RGB')
    cw, ch      = img.size
    scale       = max(width / cw, height / ch)
    nw, nh      = int(cw * scale) + 1, int(ch * scale) + 1
    img         = img.resize((nw, nh), Image.LANCZOS)
    left, top   = (nw - width) // 2, (nh - height) // 2
    img         = img.crop((left, top, left + width, top + height))
    img         = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
    return (np.array(img, dtype=np.float32) * darken).clip(0, 255).astype(np.uint8)


def extract_dominant_color(cover: Image.Image) -> tuple[int, int, int]:
    """Return the most vibrant (saturation-weighted) colour from the cover art."""
    img = cover.convert('RGB').resize((100, 100), Image.LANCZOS)
    px  = np.array(img, dtype=np.float32) / 255.0
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    cmax = np.maximum.reduce([r, g, b])
    cmin = np.minimum.reduce([r, g, b])
    sat  = np.where(cmax > 0.01, (cmax - cmin) / cmax, 0.0)
    val  = cmax
    mask = (sat > 0.4) & (val > 0.25) & (val < 0.97)
    if mask.sum() < 30:
        mask = (sat > 0.15) & (val > 0.15)
    if mask.sum() < 5:
        return tuple(int(c * 255) for c in px.mean(axis=(0, 1)))
    weights  = sat[mask] * val[mask]
    weighted = (px[mask] * weights[:, np.newaxis]).sum(axis=0) / weights.sum()
    return tuple(int(c * 255) for c in np.clip(weighted, 0, 1))


def resolve_color(cover: Image.Image | None, color_hex: str | None
                  ) -> tuple[int, int, int]:
    """
    Determine the accent RGB colour from priority:
      1. Explicit hex argument
      2. Auto-extracted from cover art
      3. DEFAULT_COLOR fallback
    """
    if color_hex is not None:
        return hex_to_rgb(color_hex)
    if cover is not None:
        return extract_dominant_color(cover)
    return DEFAULT_COLOR
