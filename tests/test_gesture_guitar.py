"""Unit tests for gesture_guitar library, physics, 2-hand gestures, bundled model, and CLI."""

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
    default_bundled_model_path,
    default_sounds_dir,
    default_strings,
    detect_pinch,
    ensure_hand_landmarker_model,
    generate_default_sounds,
    karplus_strong,
    load_strings_config,
    nearest_note,
    save_strings_config,
)
from gesture_guitar.cli import main as cli_main


def _make_hand(
    index_tip: tuple[int, int],
    *,
    pinched: bool = False,
    palm_offset: tuple[int, int] = (0, 90),
) -> list[tuple[int, int]]:
    """Create a synthetic 21-landmark hand for testing multi-hand gesture logic."""
    ix, iy = index_tip
    px, py = ix + palm_offset[0], iy + palm_offset[1]
    pts = [(px, py) for _ in range(21)]
    pts[0] = (px, py + 55)          # wrist
    pts[9] = (px, py - 55)          # middle MCP (palm_size ~ 110px)
    pts[8] = (ix, iy)               # index tip
    pts[4] = (ix + 4, iy + 4) if pinched else (ix - 65, iy + 40)  # thumb tip
    pts[12] = (ix + 35, iy + 15)    # middle tip
    pts[16] = (ix + 65, iy + 25)    # ring tip
    pts[20] = (ix + 90, iy + 40)    # pinky tip
    return pts


def test_version_bundled_sounds_and_bundled_model():
    assert __version__ == "0.3.0"

    sounds_dir = default_sounds_dir()
    assert sounds_dir.is_dir()
    for name in NOTE_NAMES:
        wav_path = sounds_dir / f"{name}.wav"
        assert wav_path.is_file(), f"Missing bundled WAV: {wav_path}"
        assert wav_path.stat().st_size > 1000

    # MediaPipe HandLandmarker .task model is bundled directly in the package (100% offline)
    model_path = default_bundled_model_path()
    assert model_path.is_file(), f"Missing bundled model: {model_path}"
    assert model_path.stat().st_size > 1_000_000
    assert ensure_hand_landmarker_model() == model_path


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
    string = GuitarString(2, (150, 120), (450, 520))
    string.trigger_pluck(now=1.0, pt=(270, 280), strength=1.0)

    pts_active = string.compute_wave_points(now=1.02, num_segments=32)
    assert pts_active.shape == (33, 2)
    assert np.allclose(pts_active[0], string.p1)
    assert np.allclose(pts_active[-1], string.p2)

    rest_mid = string.mid_point()
    mid_deflection = float(np.linalg.norm(pts_active[16] - rest_mid))
    assert mid_deflection > 1.0

    pts_rest = string.compute_wave_points(now=5.0, num_segments=32)
    assert string.vibrating == 0.0
    assert np.allclose(pts_rest[0], string.p1)
    assert np.allclose(pts_rest[-1], string.p2)
    assert np.allclose(pts_rest[16], rest_mid)


def test_default_startup_has_single_string_and_config_roundtrip(tmp_path: Path):
    initial = default_strings(1280, 720)
    assert len(initial) == 1
    assert initial[0].active is True
    assert initial[0].note_name == "E2"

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


def test_spacious_two_column_panel_and_hover_dwell_selection(tmp_path: Path):
    app = GestureGuitar(config_path=tmp_path / "cfg.json", panel_dwell_time=0.5, init_hardware=False)
    app.audio = GuitarSound(init_mixer=False)

    # Verify the 6 string cards are spacious (large targets with clear gaps) and non-overlapping
    type_btns = [b for b in app._panel_buttons if b.action == "type"]
    assert len(type_btns) == 6
    for btn in type_btns:
        x1, y1, x2, y2 = btn.rect
        assert (x2 - x1) >= 100
        assert (y2 - y1) >= 80

    # Point index fingertip at the D3 card for 0.6s -> activates Draw Mode automatically
    d3_btn = next(b for b in type_btns if b.value == 2)
    cx = (d3_btn.rect[0] + d3_btn.rect[2]) // 2
    cy = (d3_btn.rect[1] + d3_btn.rect[3]) // 2
    pointing_hand = _make_hand((cx, cy), pinched=False)

    t = 1.0
    for _ in range(7):  # 7 * 0.1s = 0.7s > 0.5s dwell
        app._process_hands([pointing_hand], now=t)
        t += 0.1
    assert app.draw_string_type == 2


def test_two_hand_stretch_draw_and_simultaneous_tune_plus_pluck(tmp_path: Path):
    app = GestureGuitar(config_path=tmp_path / "cfg.json", init_hardware=False)
    app.audio = GuitarSound(init_mixer=False)
    assert len(app.strings) == 1

    # Enter Draw Mode for G3 (index 3)
    app.select_string_type(3, now=1.0)
    assert app.draw_string_type == 3

    # Both hands pinch simultaneously in canvas to stretch a new diagonal G3 string!
    h_left = _make_hand((220, 180), pinched=True)
    h_right = _make_hand((620, 480), pinched=True)
    app._process_hands([h_left, h_right], now=1.1)
    assert app._draw_source == "two_hand"
    assert app.drawing_p1 is not None and app.drawing_p2 is not None

    # Release right hand -> commits the new G3 string and returns to Play Mode
    h_right_open = _make_hand((620, 480), pinched=False)
    app._process_hands([h_left, h_right_open], now=1.2)
    assert len(app.strings) == 2
    assert app.strings[1].note_name == STRING_NAMES[3]
    assert app.draw_string_type is None

    # Play Mode: Hand 1 grabs & moves p1 of string 0 while Hand 2 plucks string 0 at the same time!
    p1 = tuple(int(v) for v in app.strings[0].p1)
    mid = tuple(int(v) for v in app.strings[0].mid_point())
    h_tuner = _make_hand(p1, pinched=True)
    h_strummer = _make_hand((mid[0] - 120, mid[1]), pinched=False)

    # First frame after lockout (now=2.0): Hand 1 grabs p1
    app._process_hands([h_tuner, h_strummer], now=2.0)
    assert app._tracked_hands[0].grabbed_string == 0
    assert app._tracked_hands[0].grabbed_point == "p1"

    # Next frame: Hand 1 stretches p1 higher while Hand 2 touches string 0's midpoint -> PLUCKS LIVE!
    h_tuner_moved = _make_hand((p1[0] - 20, p1[1] - 30), pinched=True)
    h_strummer_hit = _make_hand(mid, pinched=False)
    plucked = app._process_hands([h_tuner_moved, h_strummer_hit], now=2.1)
    assert 0 in plucked
    assert app.strings[0].vibrating == 1.0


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


def test_pinch_anchor_drag_pluck_and_render_smoke(tmp_path: Path):
    is_pinch, mid = detect_pinch((100, 100), (120, 100), threshold=40.0)
    assert is_pinch is True
    assert mid == (110, 100)

    is_pinch_far, mid_far = detect_pinch((100, 100), (200, 100), threshold=40.0)
    assert is_pinch_far is False
    assert mid_far is None

    app = GestureGuitar(config_path=tmp_path / "cfg.json", init_hardware=False)
    app.audio = GuitarSound(init_mixer=False)

    # Mouse click on panel + drag draw still works seamlessly
    a2_btn = next(b for b in app._panel_buttons if b.action == "type" and b.value == 1)
    cx = (a2_btn.rect[0] + a2_btn.rect[2]) // 2
    cy = (a2_btn.rect[1] + a2_btn.rect[3]) // 2
    app._handle_mouse_event(cv2.EVENT_LBUTTONDOWN, cx, cy, now=1.0)
    assert app.draw_string_type == 1

    app._handle_mouse_event(cv2.EVENT_LBUTTONDOWN, 200, 150, now=1.1)
    app._handle_mouse_event(cv2.EVENT_MOUSEMOVE, 340, 480, now=1.2)
    app._handle_mouse_event(cv2.EVENT_LBUTTONUP, 340, 480, now=1.3)
    assert len(app.strings) == 2

    # Pluck string 0 and smoke-test all OpenCV rendering routines including hand cursors
    mid_pt = tuple(int(v) for v in app.strings[0].mid_point())
    app._process_hands([_make_hand((cx, cy), pinched=False), _make_hand(mid_pt, pinched=False)], now=2.0)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    app._draw_strings(frame, now=2.05)
    app._draw_new_string_preview(frame)
    app._draw_right_panel(frame, [(cx, cy)])
    app._draw_hand_cursors(frame)
    app._draw_help(frame)
    app._draw_status(frame, fps=30.0, n_hands=2, now=2.05)
    assert int(frame.sum()) > 0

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
