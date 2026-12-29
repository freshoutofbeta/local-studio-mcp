from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np
import pytest

from local_studio_mcp.ambient import LAYERS, PRESETS, _Ctx, generate_ambient, resolve_layers, synthesize
from local_studio_mcp.config import StudioInputError
from local_studio_mcp.media import ffprobe_info, measure_audio_levels

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def _sha(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _read_wav(p: str) -> tuple[np.ndarray, int]:
    with wave.open(p, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())
        return x.astype(np.float32) / 32768.0, w.getframerate()


def test_catalogue():
    assert set(PRESETS) == {"rain_carriage", "canal_night", "fireplace_rain", "alpine_wind", "deep_brown",
                            "midnight_train"}
    assert set(LAYERS) == {"rain", "carriage", "fireplace", "wind", "canal", "brown_noise", "pink_noise", "drone"}
    for p in PRESETS.values():
        assert set(p["layers"]) <= set(LAYERS)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_renders_verified_wav(cfg, preset):
    r = generate_ambient(cfg, preset=preset, duration_sec=3, seed=7)
    assert r["ok"] is True, r["verification"]
    out = Path(r["output_path"])
    assert out.is_file() and out.parent == cfg.output_dir
    probe = ffprobe_info(out)
    assert probe["audio_codec"] == "pcm_s16le" and probe["channels"] == 2 and probe["sample_rate"] == 48000
    assert abs(probe["duration_sec"] - 3.0) < 0.01
    lv = r["verification"]["levels"]
    assert not lv["is_silent"]
    assert abs(lv["rms_dbfs"] - (-24.0)) < 1.0
    assert lv["peak_dbfs"] <= -0.9  # soft ceiling at -1 dBFS


@pytest.mark.parametrize("layer", sorted(LAYERS))
def test_every_layer_is_finite_and_audible(layer):
    c = _Ctx(24000, 24000, np.random.default_rng(1))
    x = LAYERS[layer][0](c)
    assert x.shape == (24000, 2)
    assert np.all(np.isfinite(x))
    assert float(np.sqrt(np.mean(x ** 2))) > 0.05


def test_custom_layers_only(cfg):
    r = generate_ambient(cfg, layers=["wind", "pink_noise"], duration_sec=2, output_name="custom_mix")
    assert r["ok"] and r["preset"] == "custom"
    assert set(r["layers"]) == {"wind", "pink_noise"}
    assert Path(r["output_path"]).name == "custom_mix.wav"


def test_preset_plus_layers_combines():
    label, mix = resolve_layers("deep_brown", ["rain"])
    assert label == "deep_brown+rain"
    assert mix["brown_noise"] == 0.0 and mix["rain"] == -6.0 and "drone" in mix


def test_default_preset_and_csv_layers():
    assert resolve_layers(None, None)[0] == "rain_carriage"
    assert set(resolve_layers(None, "rain, drone")[1]) == {"rain", "drone"}


def test_unknown_preset_and_layer_rejected(cfg):
    with pytest.raises(StudioInputError):
        generate_ambient(cfg, preset="jungle", duration_sec=2)
    with pytest.raises(StudioInputError):
        generate_ambient(cfg, layers=["rain", "lasers"], duration_sec=2)


def test_seed_determinism(cfg):
    a = generate_ambient(cfg, preset="fireplace_rain", duration_sec=2, seed=123, output_name="a")
    b = generate_ambient(cfg, preset="fireplace_rain", duration_sec=2, seed=123, output_name="b")
    c = generate_ambient(cfg, preset="fireplace_rain", duration_sec=2, seed=124, output_name="c")
    assert _sha(a["output_path"]) == _sha(b["output_path"])
    assert _sha(a["output_path"]) != _sha(c["output_path"])


def test_layer_seeds_are_independent_of_mix():
    """Adding a layer must not change how the other layers sound (per-layer RNG streams)."""
    x1, _ = synthesize({"rain": 0.0}, 1.0, 16000, seed=5)
    x2, _ = synthesize({"rain": 0.0, "drone": -200.0}, 1.0, 16000, seed=5)
    assert np.allclose(x1, x2, atol=1e-4)


def test_seamless_loop_by_construction(cfg):
    r = generate_ambient(cfg, preset="midnight_train", duration_sec=4, sample_rate=24000)
    x, _ = _read_wav(r["output_path"])
    steps = np.max(np.abs(np.diff(x, axis=0)), axis=1)
    seam = float(np.max(np.abs(x[0] - x[-1])))
    # the wrap-around step is statistically indistinguishable from an ordinary sample step
    assert seam <= np.percentile(steps, 99.9)
    assert r["seamless_loop"]["by_construction"] is True


def test_long_render_is_tiled_exactly(cfg):
    r = generate_ambient(cfg, preset="deep_brown", duration_sec=150, sample_rate=16000)
    loop = r["seamless_loop"]
    assert loop["loop_count"] == 3 and loop["loop_samples"] * 3 == round(150 * 16000)
    x, _ = _read_wav(r["output_path"])
    n = loop["loop_samples"]
    assert np.array_equal(x[:n], x[n:2 * n])


def test_mp3_output(cfg):
    r = generate_ambient(cfg, preset="canal_night", duration_sec=3, output_format="mp3")
    assert r["ok"], r["verification"]
    probe = ffprobe_info(r["output_path"])
    assert probe["audio_codec"] == "mp3" and probe["channels"] == 2
    assert 2.9 < probe["duration_sec"] < 3.2
    lv = measure_audio_levels(r["output_path"])
    assert lv["method"] == "ffmpeg" and not lv["is_silent"]
    assert not list(cfg.output_dir.glob("*.src.wav")) and not list(cfg.output_dir.glob("*.part.*"))


def test_target_rms_and_sample_rate(cfg):
    r = generate_ambient(cfg, preset="deep_brown", duration_sec=2, sample_rate=44100, target_rms_dbfs=-30)
    assert r["sample_rate"] == 44100
    assert abs(r["verification"]["levels"]["rms_dbfs"] + 30) < 1.0


@pytest.mark.parametrize("kwargs", [
    {"duration_sec": 0.5}, {"duration_sec": 601}, {"output_format": "ogg"}, {"sample_rate": 12345},
    {"target_rms_dbfs": 0}, {"target_rms_dbfs": -90}, {"output_name": "../x"}, {"seed": "abc"},
    {"sample_rate": 96000, "output_format": "mp3"},
])
def test_invalid_arguments(cfg, kwargs):
    args = {"preset": "deep_brown", "duration_sec": 2, **kwargs}
    with pytest.raises(StudioInputError):
        generate_ambient(cfg, **args)


def test_duration_cap_follows_config(cfg):
    cfg.max_duration_sec = 5
    with pytest.raises(StudioInputError, match="cap"):
        generate_ambient(cfg, duration_sec=6)


def test_measure_levels_detects_silence(tmp_path):
    p = tmp_path / "silence.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000)
    lv = measure_audio_levels(p)
    assert lv["is_silent"] is True and lv["rms_dbfs"] == -120.0 and lv["method"] == "wave"
