#!/usr/bin/env python3
"""
spectrum_video.py -- CLI entry point.
All rendering logic lives in _audio, _cover, _render, layout_legacy, layout_band.
"""
from __future__ import annotations

import argparse
import os
import sys

from _term   import warn, error
from _render import _detect

_detect()   # run once at startup so the accelerator banner appears before any work


# -- CLI -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate a portrait video with a dancing spectrogram.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s input.mp3 output.mp4 --color "#6366f1"
  %(prog)s song.wav reel.mp4 --color "#a855f7" --width 720 --height 1280 --fps 60
        """
    )
    parser.add_argument('audio',  help='Input audio file')
    parser.add_argument('output', help='Output video file')
    parser.add_argument('--color', default=None,
                        help='Hex accent colour (e.g. "#6366f1"). '
                             'Auto-detected from cover art if omitted.')
    parser.add_argument('--width',  type=int, default=360, help='Width  (default: 360)')
    parser.add_argument('--height', type=int, default=640, help='Height (default: 640)')
    parser.add_argument('--fps',    type=int, default=24,  help='FPS    (default: 24)')
    parser.add_argument('--legacy', action='store_true',
                        help='Use the legacy full-height spectrogram layout.')
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        error(f"Audio file not found: {args.audio}")
        sys.exit(1)

    if abs(args.width / args.height - 9/16) > 0.1:
        warn(f"{args.width}x{args.height} is not a 9:16 aspect ratio")

    try:
        if args.legacy:
            from layout_legacy import generate_video
            generate_video(args.audio, args.output,
                           color=args.color,
                           width=args.width, height=args.height, fps=args.fps)
        else:
            from layout_band import generate_video_band
            generate_video_band(args.audio, args.output,
                                color=args.color,
                                width=args.width, height=args.height, fps=args.fps)
    except Exception as e:
        error(f"({type(e).__name__}) {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
