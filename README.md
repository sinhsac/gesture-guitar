# Gesture Guitar

[![CI](https://github.com/sinhsac/gesture-guitar/actions/workflows/ci.yml/badge.svg)](https://github.com/sinhsac/gesture-guitar/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sinhsac/gesture-guitar?include_prereleases&sort=semver)](https://github.com/sinhsac/gesture-guitar/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Real-time virtual **Air Guitar** CLI & Python library powered by **MediaPipe** hand tracking, **OpenCV**, **pygame**, and **Karplus-Strong** plucked-string synthesis.

Play 6 virtual guitar strings in front of your webcam, pluck with any fingertip, and pinch string endpoints to stretch or shorten strings and tune their pitch in real time.

## Features

- **Real-time 2-hand tracking** with full 21-point hand skeleton rendering (supports both modern MediaPipe Tasks `HandLandmarker` and legacy `mp.solutions.hands`)
- **Clean 1-string startup + interactive right-side String Panel**: launches with 1 default `E2` string; pick any of the 6 guitar string types (`E2`, `A2`, `D3`, `G3`, `B3`, `E4`) from the right panel (click, pinch-tap, or keys `1`–`6`) and draw new strings freely at any angle with mouse drag or hand pinch-drag
- **Realistic plucked-string standing-wave physics**: anchor pegs stay rigidly fixed while plucked strings oscillate in multi-harmonic standing waves with motion-blur shimmer and pluck-point ripple feedback
- **Pinch-to-tune pitch control**: pinch (or mouse-drag) either circular anchor peg of any string to reposition or change its length — longer string = deeper pitch, shorter string = higher pitch
- **Bundled Karplus-Strong guitar audio**: 13 pre-synthesized `.wav` samples (`E2`–`E5`) included inside the package, plus a CLI flag & Python API to regenerate or customize samples
- **Save & load custom layouts** (`S` / `L`) to JSON (`strings_config.json`)
- **Cross-platform packaging**: installable Python wheel/sdist and standalone executables for Linux, Windows, and macOS via GitHub Actions

## Installation

### Directly from GitHub

```bash
pip install git+https://github.com/sinhsac/gesture-guitar.git
```

### From Local Source (Development)

```bash
git clone https://github.com/sinhsac/gesture-guitar.git
cd gesture-guitar

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### Prebuilt Packages & Standalone Executables

Prebuilt Python library distributions (`.whl`, `.tar.gz`) and standalone executables (Linux, Windows `.exe`, macOS) are automatically built by [GitHub Actions](.github/workflows/release.yml) and published on the [Releases page](https://github.com/sinhsac/gesture-guitar/releases).

## Usage

After installation, run either `gesture-guitar` or `python -m gesture_guitar`:

```bash
# Launch with default webcam (index 0) and 1280x720 resolution
gesture-guitar

# Use a secondary webcam and custom resolution
gesture-guitar --camera 1 --width 1920 --height 1080

# Use your own real acoustic/electric guitar .wav samples
gesture-guitar --sounds-dir ./my_guitar_samples

# Regenerate Karplus-Strong .wav samples into a custom folder
gesture-guitar --generate-sounds ./custom_sounds
```

> **Note:** A webcam is required to play. When running on MediaPipe `>= 0.10.30` / `1.x`, the `hand_landmarker.task` model (~8 MB) is automatically downloaded once and cached locally on first launch.

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--camera` | `0` | Webcam device index |
| `--width` | `1280` | Capture width in pixels |
| `--height` | `720` | Capture height in pixels |
| `--fps` | `30` | Target webcam frame rate |
| `--sounds-dir` | bundled | Directory containing custom `.wav` files (`E2.wav`..`E5.wav`) |
| `--config` | `strings_config.json` | JSON file used for saving/loading string positions |
| `--model` | auto-cached | Explicit path to MediaPipe `hand_landmarker.task` bundle |
| `--pluck-threshold` | `28.0` | Distance (px) from fingertip to string to trigger a pluck |
| `--cooldown` | `0.25` | Minimum seconds between consecutive plucks on the same string |
| `--no-help` | off | Start with the on-screen help overlay hidden |
| `--generate-sounds [DIR]` | — | Synthesize `.wav` samples into `DIR` and exit |
| `--version` | — | Print installed package version |

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `1`–`6` | Select string type (`E2`–`E4`) to draw a new string on the canvas |
| `Z` / `Backspace` | Undo (remove the most recently drawn string) |
| `C` | Clear all strings |
| `R` | Reset back to 1 default centered string |
| `S` | Save current string layout to JSON |
| `L` | Load saved string layout from JSON |
| `H` | Show / hide on-screen help overlay |
| `ESC` | Cancel Draw Mode (or quit if in Play Mode) |
| `Q` | Quit |

## How to Play

1. **Pluck a string**: Move any fingertip across a string to pluck it — the anchors stay fixed while the string vibrates like a real guitar string.
2. **Add & draw new strings**: Click or pinch-tap a string type (`E2`–`E4`) in the right-side panel (or press `1`–`6`), then drag with your mouse or pinch-drag with your hand anywhere on the canvas to draw a new string.
3. **Tune pitch**: In Play Mode, pinch (or mouse-drag) either circular anchor peg to stretch (lower pitch) or shorten (higher pitch) any string.
4. **Save your setup**: Use `UNDO` / `RESET (1)` / `CLEAR ALL` in the right panel, and press `S` / `L` to save or reload your custom layout.

## Python Library API

```python
from gesture_guitar import (
    GestureGuitar,
    GuitarString,
    generate_default_sounds,
    karplus_strong,
    nearest_note,
)

# Synthesize a custom A4 (440 Hz) plucked string waveform
audio = karplus_strong(440.0, duration=1.5)

# Generate all 13 default guitar .wav samples to a folder
generate_default_sounds("./my_sounds")

# Compute pitch of a virtual string by its endpoints
string = GuitarString(idx=0, p1=(200, 120), p2=(200, 520))
print(f"Length: {string.length:.1f}px -> {string.frequency:.1f}Hz ({nearest_note(string.frequency)})")

# Launch the interactive Air Guitar app programmatically
app = GestureGuitar(camera_index=0, width=1280, height=720)
app.run()
```

## Project Structure

```
gesture-guitar/
├── .github/workflows/
│   ├── ci.yml                  # Automated test & wheel/sdist build on push/PR
│   └── release.yml             # Cross-platform binaries + Python package release
├── gesture_guitar/
│   ├── __init__.py             # Public library exports
│   ├── __main__.py             # `python -m gesture_guitar` & PyInstaller entrypoint
│   ├── app.py                  # Real-time OpenCV + MediaPipe Air Guitar loop
│   ├── cli.py                  # CLI argument parser and entrypoint
│   ├── sound.py                # pygame.mixer audio engine & nearest-note mapper
│   ├── strings.py              # String geometry, pitch mapping, JSON config I/O
│   ├── synthesis.py            # Karplus-Strong plucked-string synthesizer
│   ├── tracker.py              # Cross-version MediaPipe hand tracker
│   └── sounds/                 # Bundled 16-bit PCM guitar .wav samples (E2..E5)
├── tests/
│   └── test_gesture_guitar.py  # Automated unit & CLI tests
├── docs/
│   └── index.html              # GitHub Pages documentation site
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

Released under the [MIT License](LICENSE).

## Repository Stats

[![Star History Chart](https://api.star-history.com/svg?repos=sinhsac/gesture-guitar&type=Date)](https://star-history.com/#sinhsac/gesture-guitar&Date)
