"""_term.py — terminal colour and progress-bar utilities."""
import os
import sys
import ctypes

# ── Enable ANSI escape processing on Windows (Win10 1511+) ───────────────────
if os.name == 'nt':
    try:
        _h = ctypes.windll.kernel32.GetStdHandle(-11)
        _m = ctypes.c_ulong(0)
        ctypes.windll.kernel32.GetConsoleMode(_h, ctypes.byref(_m))
        ctypes.windll.kernel32.SetConsoleMode(_h, _m.value | 0x0004)
    except Exception:
        pass

_TTY = sys.stdout.isatty()
_ENC = (sys.stdout.encoding or '').lower().replace('-', '')
_UTF = _ENC.startswith('utf') or _ENC == 'cp65001'

# ── ANSI codes (empty strings when not a TTY so output is pipe-safe) ─────────
_R  = '\033[0m'  if _TTY else ''
_B  = '\033[1m'  if _TTY else ''
_DM = '\033[2m'  if _TTY else ''
_GN = '\033[92m' if _TTY else ''   # bright green
_YL = '\033[93m' if _TTY else ''   # bright yellow
_RD = '\033[91m' if _TTY else ''   # bright red
_CY = '\033[96m' if _TTY else ''   # bright cyan
_BL = '\033[94m' if _TTY else ''   # bright blue

_FILL  = '█' if _UTF else '#'
_EMPTY = '░' if _UTF else '-'
_BW    = 22   # progress bar width in chars
_LW    = 10   # label column width


# ── One-line message helpers ──────────────────────────────────────────────────

def info(msg: str) -> None:
    print(f"  {_CY}{_B}›{_R}  {msg}")

def ok(msg: str) -> None:
    print(f"  {_GN}{_B}✓{_R}  {msg}")

def warn(msg: str) -> None:
    print(f"  {_YL}{_B}!{_R}  {msg}")

def error(msg: str) -> None:
    print(f"  {_RD}{_B}✗{_R}  {msg}", file=sys.stderr)


# ── Section headers and key-value pairs ──────────────────────────────────────

def header(title: str) -> None:
    pad = '─' * max(0, 52 - len(title))
    print(f"\n  {_B}── {title} {pad}{_R}")

def kv(key: str, val: str) -> None:
    print(f"     {_DM}{key:<16}{_R}{val}")


# ── Progress bar (overwrites current line with \r) ────────────────────────────

_PROGRESS_INTERVAL = 0.05   # minimum seconds between non-TTY progress lines
_last_plain_progress: dict = {}

def progress(label: str, done: int, total: int,
             rate: float = 0.0, eta: float = 0.0) -> None:
    """Overwrite current terminal line (TTY) or emit periodic plain lines (pipe)."""
    pct = done / total if total else 0.0
    if _TTY:
        filled = int(pct * _BW)
        bar    = _FILL * filled + _EMPTY * (_BW - filled)
        rate_s = f'{rate:6.0f} fr/s' if rate > 0 else '            '
        eta_s  = (f'ETA {int(eta)}s' if eta > 0.5 else 'done  ') if rate > 0 else '      '
        print(
            f'\r  {_CY}{label:<{_LW}}{_R}  {_BL}{bar}{_R}'
            f'  {_B}{pct * 100:5.1f}%{_R}'
            f'  {_DM}{done}/{total}  {rate_s}  {eta_s}{_R}   ',
            end='', flush=True,
        )
    else:
        import time as _time
        now = _time.monotonic()
        pct_int = int(pct * 10) * 10   # snap to 10% steps
        key = (label, pct_int)
        if _last_plain_progress.get(label, -1) != pct_int:
            _last_plain_progress[label] = pct_int
            rate_s = f'{rate:.0f} fr/s' if rate > 0 else ''
            print(f'  {label}  {pct * 100:.0f}%  {done}/{total}  {rate_s}', flush=True)


def progress_done(label: str, done: int, elapsed: float) -> None:
    """Print the final completed state of a progress bar (moves to next line)."""
    rate = done / elapsed if elapsed > 0 else 0.0
    print(
        f'\r  {_GN}{_B}{label:<{_LW}}{_R}  {_GN}{_FILL * _BW}{_R}'
        f'  {_B}100.0%{_R}'
        f'  {_DM}{done}/{done}  {rate:.0f} fr/s  {elapsed:.1f}s{_R}   '
    )


def banner() -> None:
    """Print a small app header."""
    print(f"\n  {_B}spectrum-video{_R}  {_DM}layout v2{_R}\n")
