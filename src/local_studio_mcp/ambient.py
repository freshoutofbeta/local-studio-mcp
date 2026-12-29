"""Procedural stereo ambience & SFX synthesizer (numpy + scipy, no downloads).

Every sound is built in the *circular* frequency domain: noise is drawn as a random complex
spectrum and inverse-FFT'd, filters are applied as spectral multiplications, transient events
(crackles, rail clacks, droplets, gurgles) are placed by circular convolution, and every
modulation uses an integer number of cycles per loop. The rendered loop is therefore exactly
periodic: the last sample flows into the first, so the file loops seamlessly by construction.

Long renders are built from a loop of at most ``MAX_LOOP_SEC`` that divides the requested length
exactly, then tiled - fast, low-memory, still seamless.
"""

from __future__ import annotations

import math
import time
import wave
import zlib
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import fft as sfft

from .config import StudioConfig, StudioInputError, resolve_output_path, validate_duration
from .media import encode_mp3, verify_audio

MAX_LOOP_SEC = 60.0
SOFT_CLIP_KNEE = 0.60
PEAK_CEILING = 0.891  # -1 dBFS true-ish peak ceiling
VALID_SAMPLE_RATES = (16000, 22050, 24000, 32000, 44100, 48000, 96000)

Array = np.ndarray


# =========================================================================== DSP primitives
class _Ctx:
    """Per-layer synthesis context: loop length, sample rate and a deterministic RNG."""

    def __init__(self, n: int, sr: int, rng: np.random.Generator) -> None:
        self.n, self.sr, self.rng = n, sr, rng
        self.T = n / sr
        self.freqs = sfft.rfftfreq(n, 1.0 / sr)

    def q(self, hz: float) -> float:
        """Quantise a modulation frequency to an integer number of cycles per loop (>= 1)."""
        return max(1, round(hz * self.T)) / self.T

    @property
    def t(self) -> Array:
        return np.arange(self.n, dtype=np.float64) / self.sr


def _band(f: Array, lo: float | None = None, hi: float | None = None, order: int = 2) -> Array:
    """Butterworth-like magnitude response (zero-phase, applied in the frequency domain)."""
    mag = np.ones_like(f)
    safe = np.maximum(f, 1e-6)
    if lo:
        mag *= 1.0 / np.sqrt(1.0 + (lo / safe) ** (2 * order))
    if hi:
        mag *= 1.0 / np.sqrt(1.0 + (safe / hi) ** (2 * order))
    return mag


def _tilt(f: Array, exponent: float) -> Array:
    """Power-law tilt: exponent -0.5 = pink (1/f power), -1.0 = brown (1/f^2 power)."""
    return np.maximum(f, 1.0) ** exponent


def _unit(x: Array) -> Array:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return x / r if r > 0 else x


def _noise(c: _Ctx, mag: Array, channels: int = 2, width: float = 0.85) -> Array:
    """Gaussian noise with spectral magnitude ``mag``; partially decorrelated stereo, unit RMS."""
    F = mag.size
    mag = mag.copy()
    mag[0] = 0.0

    def one() -> Array:
        spec = (c.rng.standard_normal(F) + 1j * c.rng.standard_normal(F)) * mag
        return sfft.irfft(spec, n=c.n)

    if channels == 1:
        return _unit(one())[:, None]
    common, left, right = one(), one(), one()
    a, b = math.sqrt(1.0 - width), math.sqrt(width)
    out = np.stack([a * common + b * left, a * common + b * right], axis=1)
    return _unit(out)


def _filter(c: _Ctx, x: Array, mag: Array) -> Array:
    """Circular zero-phase filter along axis 0."""
    return sfft.irfft(sfft.rfft(x, axis=0) * mag[:, None], n=c.n, axis=0)


def _slow_env(c: _Ctx, max_hz: float, depth: float, channels: int = 2, link: float = 0.7,
              floor: float = 0.02) -> Array:
    """Smooth, periodic random envelope around 1.0 (+/- depth), shape (n, channels)."""
    F = c.freqs.size
    k_max = max(1, int(max_hz * c.T))
    k_max = min(k_max, F - 1)

    def one() -> Array:
        spec = np.zeros(F, dtype=np.complex128)
        k = np.arange(1, k_max + 1)
        spec[1:k_max + 1] = (c.rng.standard_normal(k.size) + 1j * c.rng.standard_normal(k.size)) / np.sqrt(k)
        x = sfft.irfft(spec, n=c.n)
        m = float(np.max(np.abs(x)))
        return x / m if m > 0 else x

    common = one()
    chans = [link * common + (1 - link) * one() for _ in range(channels)]
    env = 1.0 + depth * np.stack(chans, axis=1)
    return np.maximum(env, floor)


def _impulses(c: _Ctx, rate_hz: float, amp: Callable[[int], Array], pan_spread: float = 1.0) -> Array:
    """Poisson impulse train, random amplitudes and per-event constant-power pan -> (n, 2)."""
    count = int(c.rng.poisson(max(rate_hz, 0.0) * c.T))
    out = np.zeros((c.n, 2), dtype=np.float64)
    if count == 0:
        return out
    pos = c.rng.integers(0, c.n, size=count)
    a = amp(count)
    theta = (0.5 + pan_spread * (c.rng.random(count) - 0.5)) * (math.pi / 2)
    np.add.at(out[:, 0], pos, a * np.cos(theta))
    np.add.at(out[:, 1], pos, a * np.sin(theta))
    return out


def _circ_conv(c: _Ctx, x: Array, kernel: Array) -> Array:
    """Circular convolution along axis 0: events near the loop end wrap round to the start."""
    k = np.zeros(c.n)
    m = min(kernel.size, c.n)
    k[:m] = kernel[:m]
    return sfft.irfft(sfft.rfft(x, axis=0) * sfft.rfft(k)[:, None], n=c.n, axis=0)


def _decay_kernel(c: _Ctx, length_s: float, tau_s: float, tone_hz: float | None = None,
                  noise_mix: float = 1.0) -> Array:
    m = max(8, int(length_s * c.sr))
    t = np.arange(m) / c.sr
    env = np.exp(-t / tau_s)
    body = noise_mix * c.rng.standard_normal(m)
    if tone_hz:
        body = body + (1.0 - noise_mix) * np.sin(2 * math.pi * tone_hz * t) * 2.0
    attack = min(m, max(2, int(0.0004 * c.sr)))
    env[:attack] *= np.linspace(0, 1, attack)
    return body * env


# =========================================================================== layers
def layer_rain(c: _Ctx) -> Array:
    f = c.freqs
    hiss = _noise(c, _band(f, 450, 9500, 2) * _tilt(f, -0.25)) * _slow_env(c, 0.08, 0.15)
    drops = _impulses(c, 1400.0, lambda k: c.rng.lognormal(0.0, 0.6, k) * c.rng.choice([-1.0, 1.0], k))
    drops = _circ_conv(c, drops, _decay_kernel(c, 0.006, 0.0012))
    drops = _filter(c, drops, _band(f, 1800, 12000, 2))
    return _unit(hiss) + 0.45 * _unit(drops)


def layer_carriage(c: _Ctx) -> Array:
    f = c.freqs
    rumble = _noise(c, _band(f, 28, 320, 2) * _tilt(f, -0.6), width=0.4) * _slow_env(c, 0.15, 0.3)
    beat_target = 0.95  # seconds between rail joints
    beats = max(1, round(c.T / beat_target))
    period = c.n / beats
    clacks = np.zeros((c.n, 2))
    gap = int(0.115 * c.sr)
    jitter = int(0.006 * c.sr)
    for i in range(beats):
        base = int((i + 0.5) * period) + int(c.rng.integers(-jitter, jitter + 1))
        a = 0.8 + 0.4 * c.rng.random()
        for j, gain in ((0, 1.0), (gap, 0.78)):
            p = (base + j) % c.n
            clacks[p, 0] += a * gain
            clacks[p, 1] += a * gain * 0.9
    thump = _decay_kernel(c, 0.14, 0.035, tone_hz=72.0, noise_mix=0.25)
    metal = np.zeros_like(thump)
    hit = _decay_kernel(c, 0.05, 0.006)
    metal[: hit.size] = hit[: thump.size]
    clacks = _circ_conv(c, clacks, _unit(thump) + 0.35 * _unit(metal))
    clacks[:, 1] = np.roll(clacks[:, 1], int(0.005 * c.sr))  # tiny inter-aural delay = width
    clacks = _filter(c, clacks, _band(f, 35, 5000, 2))
    return _unit(rumble) + 0.55 * _unit(clacks)


def layer_fireplace(c: _Ctx) -> Array:
    f = c.freqs
    rumble = _noise(c, _band(f, 30, 420, 2) * _tilt(f, -0.7), width=0.5) * _slow_env(c, 0.2, 0.25)
    breath = _noise(c, _band(f, 900, 6000, 2)) * _slow_env(c, 0.35, 0.6)
    heavy = lambda k: np.minimum(c.rng.pareto(2.5, k) + 0.3, 4.0) * c.rng.choice([-1.0, 1.0], k)  # noqa: E731
    snaps = _circ_conv(c, _impulses(c, 4.5, heavy), _decay_kernel(c, 0.008, 0.0009))
    pops = _circ_conv(c, _impulses(c, 1.1, heavy), _decay_kernel(c, 0.04, 0.007, tone_hz=1400, noise_mix=0.7))
    crackle = _filter(c, _unit(snaps) + 0.6 * _unit(pops), _band(f, 650, 9000, 2))
    return _unit(rumble) + 0.12 * _unit(breath) + 0.55 * _unit(crackle)


def layer_wind(c: _Ctx) -> Array:
    f = c.freqs
    body = _noise(c, _band(f, 70, 650, 2) * _tilt(f, -0.3)) * _slow_env(c, 0.07, 0.6, link=0.6)
    whistle = _noise(c, _band(f, 650, 2400, 3)) * _slow_env(c, 0.05, 0.85, link=0.5, floor=0.05)
    return _unit(body) + 0.45 * _unit(whistle)


def layer_canal(c: _Ctx) -> Array:
    f = c.freqs
    t = c.t
    lap = np.zeros(c.n)
    for hz, w in ((0.33, 1.0), (0.52, 0.7), (0.81, 0.45)):
        lap += w * np.sin(2 * math.pi * c.q(hz) * t + c.rng.uniform(0, 2 * math.pi))
    lap = (0.55 + 0.45 * lap / np.max(np.abs(lap))) ** 2
    water = _noise(c, _band(f, 160, 1400, 2) * _tilt(f, -0.2)) * lap[:, None]
    gurgle = np.zeros((c.n, 2))
    for hz in (310.0, 470.0, 660.0):
        k = _decay_kernel(c, 0.09, 0.025, tone_hz=hz, noise_mix=0.35)
        gurgle += _circ_conv(c, _impulses(c, 0.9, lambda m: c.rng.lognormal(0, 0.4, m), 0.8), k)
    swell = _noise(c, _band(f, 18, 120, 2), width=0.3) * _slow_env(c, 0.1, 0.4)
    return _unit(water) + 0.35 * _unit(gurgle) + 0.3 * _unit(swell)


def layer_brown_noise(c: _Ctx) -> Array:
    return _noise(c, _band(c.freqs, 20, None, 2) * _tilt(c.freqs, -1.0))


def layer_pink_noise(c: _Ctx) -> Array:
    return _noise(c, _band(c.freqs, 20, 16000, 1) * _tilt(c.freqs, -0.5))


def layer_drone(c: _Ctx) -> Array:
    t = c.t
    out = np.zeros((c.n, 2))
    for hz, a in ((55.0, 1.0), (82.41, 0.5), (110.0, 0.6), (164.81, 0.25), (220.0, 0.14)):
        fq = c.q(hz)
        env = _slow_env(c, 0.03, 0.35, link=0.8)
        ph = c.rng.uniform(0, 2 * math.pi)
        for ch, off in ((0, 0.0), (1, 0.35)):
            out[:, ch] += a * env[:, ch] * np.sin(2 * math.pi * fq * t + ph + off)
    air = _noise(c, _band(c.freqs, 40, 400, 2) * _tilt(c.freqs, -0.5)) * 0.15
    return _unit(out) + air


LAYERS: dict[str, tuple[Callable[[_Ctx], Array], str]] = {
    "rain": (layer_rain, "steady rain: soft hiss plus dense fine droplets"),
    "carriage": (layer_carriage, "rhythmic rail-joint clacks over a swaying carriage rumble"),
    "fireplace": (layer_fireplace, "warm hearth rumble with probabilistic wood snaps and pops"),
    "wind": (layer_wind, "modulated wind body with slow whistling swells"),
    "canal": (layer_canal, "gentle lapping water with soft gurgles and low swell"),
    "brown_noise": (layer_brown_noise, "deep 1/f^2 brown noise"),
    "pink_noise": (layer_pink_noise, "balanced 1/f pink noise"),
    "drone": (layer_drone, "subtle warm low harmonic bed (A1 / E2 / A2 partials)"),
}

PRESETS: dict[str, dict] = {
    "rain_carriage": {"description": "Rain on the windows of a gently rocking train carriage at night",
                      "layers": {"rain": 0.0, "carriage": -2.0, "drone": -14.0}},
    "canal_night": {"description": "Lapping canal water, distant night rain, hushed breeze",
                    "layers": {"canal": 0.0, "rain": -9.0, "wind": -12.0, "drone": -12.0}},
    "fireplace_rain": {"description": "Crackling hearth with steady rain on glass",
                       "layers": {"fireplace": 0.0, "rain": -4.0, "brown_noise": -14.0}},
    "alpine_wind": {"description": "High-altitude night wind swells with distant hearth warmth",
                    "layers": {"wind": 0.0, "fireplace": -12.0, "drone": -14.0}},
    "deep_brown": {"description": "Deep brown noise with a faint warm drone - pure focus/sleep",
                   "layers": {"brown_noise": 0.0, "drone": -18.0}},
    "midnight_train": {"description": "Midnight sleeper train: rail rhythm, faint rain, low wind",
                       "layers": {"carriage": 0.0, "rain": -10.0, "wind": -14.0, "drone": -10.0}},
}
DEFAULT_PRESET = "rain_carriage"


# =========================================================================== rendering
def _soft_clip(x: Array, knee: float = SOFT_CLIP_KNEE, ceiling: float = PEAK_CEILING) -> Array:
    """Identity below ``knee``, smooth tanh shoulder above it, never exceeding ``ceiling``."""
    a = np.abs(x)
    over = a > knee
    if not np.any(over):
        return x
    y = x.copy()
    head = ceiling - knee
    y[over] = np.sign(x[over]) * (knee + head * np.tanh((a[over] - knee) / head))
    return y


def _layer_seed(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(name.encode())])


def resolve_layers(preset: str | None, layers: list[str] | None) -> tuple[str, dict[str, float]]:
    """Return (label, {layer: gain_db}). preset+layers combine; layers alone = custom mix."""
    if isinstance(layers, str):
        layers = [s.strip() for s in layers.split(",") if s.strip()]
    layers = list(layers or [])
    unknown = [ly for ly in layers if ly not in LAYERS]
    if unknown:
        raise StudioInputError(f"unknown layer(s) {unknown}; choose from {sorted(LAYERS)}")
    if preset:
        if preset not in PRESETS:
            raise StudioInputError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        mix = dict(PRESETS[preset]["layers"])
        for ly in layers:
            mix.setdefault(ly, -6.0)
        label = preset if not layers else f"{preset}+{'+'.join(layers)}"
        return label, mix
    if layers:
        return "custom", {ly: 0.0 for ly in dict.fromkeys(layers)}
    return DEFAULT_PRESET, dict(PRESETS[DEFAULT_PRESET]["layers"])


def synthesize(mix: dict[str, float], duration_sec: float, sample_rate: int = 48000, seed: int = 42,
               target_rms_dbfs: float = -24.0) -> tuple[Array, dict]:
    """Render a stereo float32 array (n, 2) whose length divides into identical seamless loops."""
    n_total = int(round(duration_sec * sample_rate))
    k = max(1, math.ceil(duration_sec / MAX_LOOP_SEC))
    n_loop = max(1, int(round(n_total / k)))
    acc = np.zeros((n_loop, 2))
    for name, gain_db in mix.items():
        c = _Ctx(n_loop, sample_rate, _layer_seed(seed, name))
        acc += _unit(LAYERS[name][0](c)) * (10 ** (gain_db / 20.0))
    target = 10 ** (target_rms_dbfs / 20.0)
    acc = _unit(acc) * target
    acc = _soft_clip(acc)
    loop = acc.astype(np.float32)
    # Seam check: the wrap-around step (last -> first sample) should look like any other step.
    seam = float(np.max(np.abs(loop[0] - loop[-1])))
    steps = np.max(np.abs(np.diff(loop, axis=0)), axis=1)
    seam_pct = float(np.mean(steps < seam) * 100.0) if steps.size else 0.0
    out = np.tile(loop, (k, 1)) if k > 1 else loop
    meta = {"loop_samples": n_loop, "loop_count": k, "loop_sec": round(n_loop / sample_rate, 6),
            "seam_jump": round(seam, 6), "seam_step_percentile": round(seam_pct, 2)}
    return out, meta


def write_wav16(path: Path, x: Array, sample_rate: int) -> None:
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
    tmp = path.with_name(path.stem + ".part.wav")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    tmp.replace(path)


def generate_ambient(cfg: StudioConfig, *, preset: str | None = None, layers: list[str] | None = None,
                     duration_sec: float = 60.0, sample_rate: int = 48000, seed: int = 42,
                     output_format: str = "wav", target_rms_dbfs: float = -24.0,
                     output_name: str | None = None) -> dict:
    t0 = time.perf_counter()
    duration_sec = validate_duration(duration_sec, cfg.max_duration_sec, min_sec=1.0)
    fmt = (output_format or "wav").lower().lstrip(".")
    if fmt not in ("wav", "mp3"):
        raise StudioInputError("output_format must be 'wav' or 'mp3'")
    try:
        sample_rate = int(sample_rate)
    except (TypeError, ValueError):
        raise StudioInputError("sample_rate must be an integer") from None
    if sample_rate not in VALID_SAMPLE_RATES:
        raise StudioInputError(f"sample_rate must be one of {VALID_SAMPLE_RATES}")
    if fmt == "mp3" and sample_rate > 48000:
        raise StudioInputError("MP3 supports sample rates up to 48000 Hz")
    try:
        seed = int(seed)
        target_rms_dbfs = float(target_rms_dbfs)
    except (TypeError, ValueError):
        raise StudioInputError("seed must be an integer and target_rms_dbfs a number") from None
    if not -60.0 <= target_rms_dbfs <= -6.0:
        raise StudioInputError("target_rms_dbfs must be between -60 and -6 dBFS")

    label, mix = resolve_layers(preset, layers)
    default = f"ambient_{label.replace('+', '-')}_{duration_sec:g}s_seed{seed}"
    out = resolve_output_path(cfg.ensure_output_dir(), output_name, default, fmt)

    audio, loop_meta = synthesize(mix, duration_sec, sample_rate, seed, target_rms_dbfs)
    if fmt == "wav":
        write_wav16(out, audio, sample_rate)
    else:
        tmp = out.with_name(out.stem + ".src.wav")
        try:
            write_wav16(tmp, audio, sample_rate)
            encode_mp3(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)

    actual = audio.shape[0] / sample_rate
    verification = verify_audio(out, expect_duration=actual, tolerance=0.12 if fmt == "wav" else 0.3)
    return {
        "ok": verification["passed"],
        "tool": "generate_ambient",
        "output_path": str(out),
        "preset": label,
        "layers": {k: {"gain_db": v, "description": LAYERS[k][1]} for k, v in mix.items()},
        "duration_sec": round(actual, 6),
        "requested_duration_sec": duration_sec,
        "sample_rate": sample_rate,
        "channels": 2,
        "seed": seed,
        "output_format": fmt,
        "target_rms_dbfs": target_rms_dbfs,
        "seamless_loop": {**loop_meta, "by_construction": True,
                          **({"note": "MP3 encoder padding adds a few ms at the ends; use WAV for "
                                      "sample-exact gapless looping"} if fmt == "mp3" else {})},
        "verification": verification,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def describe() -> dict:
    return {"presets": {k: {"description": v["description"], "layers": v["layers"]} for k, v in PRESETS.items()},
            "layers": {k: v[1] for k, v in LAYERS.items()}}
