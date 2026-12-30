"""Command-line entry point for Gesture Guitar."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Optional

from . import __version__
from .app import CAM_HEIGHT, CAM_WIDTH, FPS, PLUCK_COOLDOWN, PLUCK_THRESHOLD, GestureGuitar
from .synthesis import generate_default_sounds


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gesture-guitar",
        description="Virtual Air Guitar with real-time MediaPipe hand tracking and Karplus-Strong synthesis.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=CAM_WIDTH,
        help=f"Camera capture width in pixels (default: {CAM_WIDTH})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=CAM_HEIGHT,
        help=f"Camera capture height in pixels (default: {CAM_HEIGHT})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=FPS,
        help=f"Target webcam FPS (default: {FPS})",
    )
    parser.add_argument(
        "--sounds-dir",
        default=None,
        help="Directory containing custom guitar .wav files (E2.wav .. E5.wav)",
    )
    parser.add_argument(
        "--config",
        default="strings_config.json",
        help="Path to save/load string layout JSON (default: strings_config.json)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional path to MediaPipe hand_landmarker.task model bundle",
    )
    parser.add_argument(
        "--pluck-threshold",
        type=float,
        default=PLUCK_THRESHOLD,
        help=f"Distance in pixels from fingertip to string to trigger pluck (default: {PLUCK_THRESHOLD})",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=PLUCK_COOLDOWN,
        help=f"Cooldown in seconds between plucks on the same string (default: {PLUCK_COOLDOWN})",
    )
    parser.add_argument(
        "--no-help",
        action="store_true",
        help="Start with the on-screen keyboard help overlay hidden",
    )
    parser.add_argument(
        "--generate-sounds",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        metavar="DIR",
        help="Generate Karplus-Strong guitar .wav samples into DIR (or default sounds folder) and exit",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parser().parse_args(argv)

    if args.generate_sounds is not None:
        out_dir = None if args.generate_sounds == "__DEFAULT__" else Path(args.generate_sounds)
        files = generate_default_sounds(out_dir=out_dir)
        target = files[0].parent if files else out_dir
        print(f"Generated {len(files)} guitar sound samples in {target}")
        return 0

    app = GestureGuitar(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        sounds_dir=args.sounds_dir,
        config_path=args.config,
        model_path=args.model,
        pluck_threshold=args.pluck_threshold,
        pluck_cooldown=args.cooldown,
        show_help=not args.no_help,
    )
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
