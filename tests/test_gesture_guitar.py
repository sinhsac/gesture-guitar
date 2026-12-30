"""Unit tests for gesture_guitar library and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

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
    assert __version__ == "0.1.0"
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
    # Shorter string produces a higher frequency than a longer string
    assert short_str.frequency > long_str.frequency
    assert np.allclose(short_str.mid_point(), [100.0, 150.0])

    # Distance to point on segment, beside segment, and past endpoints
    assert pytest.approx(short_str.distance_to_point((100, 150))) == 0.0
    assert pytest.approx(short_str.distance_to_point((115, 150))) == 15.0
    assert pytest.approx(short_str.distance_to_point((100, 70))) == 30.0
    assert pytest.approx(short_str.distance_to_point((100, 240))) == 40.0


def test_default_strings_and_config_roundtrip(tmp_path: Path):
    strings = default_strings(1280, 720, MAX_STRINGS)
    assert len(strings) == MAX_STRINGS
    assert all(s.active for s in strings)

    strings[2].active = False
    strings[0].p1 = np.array([250.0, 140.0])

    cfg_path = tmp_path / "strings_config.json"
    save_strings_config(strings, cfg_path)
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


def test_pinch_and_pluck_interaction_headless(tmp_path: Path):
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
