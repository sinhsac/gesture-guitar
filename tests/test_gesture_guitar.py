"""Unit tests for gesture_guitar library, physics, UI panel, and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.io import wavfile

import gesture_guitar
from gesture_guitar import (
    BASE_FREQS,
    MAX_STRINGS,
    NOTE_FREQS,
    NOTE_NAMES,
    SAMPLE_RATE,
    STRING_NAMES,
    GestureGuitar,
    GuitarSound,
    GuitarString,
    __version__,
    default_sounds_dir,
    default_strings,
    detect_pinch,
    generate_default_sounds,
    karplus_strong,
    load_strings_config,
    nearest_note,
    save_strings_config,
)
from gesture_guitar.cli import main as cli_main


def test_version_and_bundled_sounds():
    assert __version__ == "0.2.0"
    sounds_dir = default_sounds_dir()
    assert sounds_dir.is_dir()
    for name in NOTE_NAMES:
        wav_path = sounds_dir / f"{name}.wav"
        assert wav_path.is_file(), f"Missing bundled WAV: {wav_path}"
        assert wav_path.stat().st_size > 1000


def test_guitar_string_geometry_and_pitch():
    short_str = GuitarString(0, (100, 100), (100, 200))
    long_str = GuitarString(0, (100, 100), (100, 600))

    assert pytest.approx(short_str.length) == 100.0
    assert pytest.approx(long_str.length) == 500.0
    assert short_str.frequency > long_str.frequency
    assert np.allclose(short_str.mid_point(), [100.0, 150.0])

    assert pytest.approx(short_str.distance_to_point((100, 150))) == 0.0
    assert pytest.approx(short_str.distance_to_point((115, 150))) == 15.0
    assert pytest.approx(short_str.distance_to_point((100, 70))) == 30.0
    assert pytest.approx(short_str.distance_to_point((100, 240))) == 40.0


def test_realistic_wave_keeps_anchors_strictly_fixed():
    # Test a diagonal string so perpendicular normal works at any angle
    string = GuitarString(2, (150, 120), (450, 520))
    string.trigger_pluck(now=1.0, pt=(270, 280), strength=1.0)

    pts_active = string.compute_wave_points(now=1.02, num_segments=32)
    assert pts_active.shape == (33, 2)
    # Endpoints MUST stay rigidly pinned to p1 and p2
    assert np.allclose(pts_active[0], string.p1)
    assert np.allclose(pts_active[-1], string.p2)

    # Interior points must deflect away from the straight rest line
    rest_mid = string.mid_point()
    mid_deflection = float(np.linalg.norm(pts_active[16] - rest_mid))
    assert mid_deflection > 1.0

    # After enough time, vibration decays smoothly back to rest
    pts_rest = string.compute_wave_points(now=5.0, num_segments=32)
    assert string.vibrating == 0.0
    assert np.allclose(pts_rest[0], string.p1)
    assert np.allclose(pts_rest[-1], string.p2)
    assert np.allclose(pts_rest[16], rest_mid)


def test_default_startup_has_single_string_and_config_roundtrip(tmp_path: Path):
    # Default startup should only create 1 string
    initial = default_strings(1280, 720)
    assert len(initial) == 1
    assert initial[0].active is True
    assert initial[0].note_name == "E2"

    # Multi-string helper still works when requested
    six = default_strings(1280, 720, MAX_STRINGS)
    assert len(six) == MAX_STRINGS

    six[2].active = False
    six[0].p1 = np.array([250.0, 140.0])

    cfg_path = tmp_path / "strings_config.json"
    save_strings_config(six, cfg_path)
    loaded = load_strings_config(cfg_path)

    assert len(loaded) == MAX_STRINGS
    assert loaded[2].active is False
    assert np.allclose(loaded[0].p1, [250.0, 140.0])
    assert loaded[0].idx == 0


def test_karplus_strong_and_generate_sounds(tmp_path: Path):
    wave = karplus_strong(440.0, duration=0.25, sr=SAMPLE_RATE, rng=np.random.default_rng(42))
    assert wave.dtype == np.float32
    assert len(wave) == int(SAMPLE_RATE * 0.25)
    assert float(np.max(np.abs(wave))) <= 0.86
    assert float(np.max(np.abs(wave))) > 0.5

    with pytest.raises(ValueError):
        karplus_strong(0.0)

    written = generate_default_sounds(out_dir=tmp_path, duration=0.1, seed=7)
    assert len(written) == len(NOTE_FREQS)
    sr, pcm = wavfile.read(tmp_path / "A4.wav")
    assert sr == SAMPLE_RATE
    assert pcm.dtype == np.int16
    assert len(pcm) == int(SAMPLE_RATE * 0.1)


def test_nearest_note_mapping():
    assert nearest_note(82.41) == "E2"
    assert nearest_note(442.0) == "A4"
    assert nearest_note(660.0) == "E5"
    assert nearest_note(BASE_FREQS[1]) == "A2"


def test_right_panel_and_drawing_with_mouse_and_pinch(tmp_path: Path):
    app = GestureGuitar(config_path=tmp_path / "cfg.json", init_hardware=False)
    app.audio = GuitarSound(init_mixer=False)

    # Starts with exactly 1 string
    assert len(app.strings) == 1
    assert app.draw_string_type is None

    # 1) Select string type 2 (D3) via right-side panel mouse click
    d3_btn = next(b for b in app._panel_buttons if b.action == "type" and b.value == 2)
    cx = (d3_btn.rect[0] + d3_btn.rect[2]) // 2
    cy = (d3_btn.rect[1] + d3_btn.rect[3]) // 2
    app._handle_mouse_event(cv2.EVENT_LBUTTONDOWN, cx, cy, now=1.0)
    assert app.draw_string_type == 2

    # Draw a new D3 string via mouse drag on canvas
    app._handle_mouse_event(cv2.EVENT_LBUTTONDOWN, 200, 150, now=1.1)
    app._handle_mouse_event(cv2.EVENT_MOUSEMOVE, 360, 500, now=1.2)
    app._handle_mouse_event(cv2.EVENT_LBUTTONUP, 360, 500, now=1.3)
    assert len(app.strings) == 2
    assert app.strings[1].note_name == STRING_NAMES[2]
    assert app.draw_string_type is None  # auto-returns to Play Mode

    # 2) Select string type 5 (E4) via hand pinch tap on the right panel
    e4_btn = next(b for b in app._panel_buttons if b.action == "type" and b.value == 5)
    ex = (e4_btn.rect[0] + e4_btn.rect[2]) // 2
    ey = (e4_btn.rect[1] + e4_btn.rect[3]) // 2
    app._handle_pinch_interaction((ex, ey), now=2.0)
    app._handle_pinch_interaction(None, now=2.1)
    assert app.draw_string_type == 5

    # Draw an E4 string via pinch-drag and release
    app._handle_pinch_interaction((300, 160), now=2.2)
    app._handle_pinch_interaction((300, 480), now=2.3)
    app._handle_pinch_interaction(None, now=2.4)
    assert len(app.strings) == 3
    assert app.strings[2].note_name == "E4"
    assert app.draw_string_type is None

    # 3) Undo removes the last drawn string; Reset returns to 1 default string
    undo_btn = next(b for b in app._panel_buttons if b.action == "undo")
    app._activate_panel_button(undo_btn, now=2.5)
    assert len(app.strings) == 2

    reset_btn = next(b for b in app._panel_buttons if b.action == "reset")
    app._activate_panel_button(reset_btn, now=2.6)
    assert len(app.strings) == 1


def test_pinch_anchor_drag_pluck_and_render_smoke(tmp_path: Path):
    is_pinch, mid = detect_pinch((100, 100), (120, 100), threshold=40.0)
    assert is_pinch is True
    assert mid == (110, 100)

    is_pinch_far, mid_far = detect_pinch((100, 100), (200, 100), threshold=40.0)
    assert is_pinch_far is False
    assert mid_far is None

    app = GestureGuitar(config_path=tmp_path / "cfg.json", init_hardware=False)
    app.audio = GuitarSound(init_mixer=False)

    # Pinch near string 0's p1 handle and drag it
    p1 = tuple(int(v) for v in app.strings[0].p1)
    app._handle_pinch_interaction((p1[0] + 5, p1[1] + 5), now=1.0)
    assert app.selected_string == 0
    assert app.dragging_point == "p1"

    app._handle_pinch_interaction((300, 200), now=1.1)
    assert np.allclose(app.strings[0].p1, [300.0, 200.0])

    # Release pinch
    app._handle_pinch_interaction(None, now=1.2)
    assert app.selected_string == -1
    assert app.dragging_point is None

    # Pluck string 0 at its midpoint and verify cooldown prevents double-pluck
    mid_pt = tuple(int(v) for v in app.strings[0].mid_point())
    plucked_first = app._check_plucks([mid_pt], now=2.0)
    assert plucked_first == [0]
    assert app.strings[0].vibrating == 1.0

    plucked_cooldown = app._check_plucks([mid_pt], now=2.1)
    assert plucked_cooldown == []

    plucked_after = app._check_plucks([mid_pt], now=2.5)
    assert plucked_after == [0]

    # Smoke-test all OpenCV drawing routines on a synthetic frame while vibrating
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    app._draw_strings(frame, now=2.55)
    app._draw_new_string_preview(frame)
    app._draw_right_panel(frame, [mid_pt])
    app._draw_help(frame)
    app._draw_status(frame, fps=30.0, n_hands=1, now=2.55)
    assert int(frame.sum()) > 0

    # Save and reload via app methods
    app.save_config()
    assert app.load_config() is True


def test_cli_generate_sounds_and_version(tmp_path: Path):
    out_dir = tmp_path / "cli_sounds"
    rc = cli_main(["--generate-sounds", str(out_dir)])
    assert rc == 0
    assert (out_dir / "E2.wav").is_file()
    assert (out_dir / "E5.wav").is_file()

    proc = subprocess.run(
        [sys.executable, "-m", "gesture_guitar", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert gesture_guitar.__version__ in proc.stdout
