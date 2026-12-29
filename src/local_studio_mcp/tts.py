"""Local Kokoro-82M text-to-speech via an isolated subprocess (``KOKORO_PYTHON``)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .config import StudioConfig, StudioInputError, resolve_output_path
from .media import MediaError, encode_mp3, run_cmd, run_ffmpeg, verify_audio

WORKER = Path(__file__).with_name("_kokoro_worker.py")
MARK = "@@RESULT@@"
MAX_TEXT_CHARS = 20000
WORDS_PER_SEC = 2.6  # conservative narration pace at speed 1.0

KNOWN_VOICES = {
    "bm_george": "warm British male",
    "bf_emma": "calm British female",
    "am_michael": "American male",
    "am_fenrir": "deep American male",
    "am_puck": "light American male",
    "af_bella": "American female",
    "af_heart": "soft American female",
}
DEFAULT_VOICE = "bm_george"

# Warm narration master (same spirit as Sleep Story Studio's chain): rumble cut, low-shelf warmth,
# softened presence/sibilance, gentle compression and a limiter, resampled to 48 kHz.
WARM_CHAIN = ",".join([
    "highpass=f=65:poles=2",
    "bass=g=2.5:f=180:t=q:w=0.8",
    "equalizer=f=4500:t=q:w=1.2:g=-2.5",
    "equalizer=f=6500:t=q:w=2.0:g=-3",
    "deesser=i=0.35:m=0.5:f=0.5",
    "lowpass=f=8500:poles=2",
    "acompressor=threshold=-22dB:ratio=2.2:attack=18:release=260:knee=6:makeup=1.5",
    "alimiter=limit=0.84:attack=6:release=90:level=disabled",
    "aresample=48000",
])

SETUP_INSTRUCTIONS = [
    "python3 -m venv ~/.venvs/kokoro",
    "~/.venvs/kokoro/bin/pip install kokoro soundfile",
    "(Linux) sudo apt-get install espeak-ng   # phonemizer fallback used by Kokoro",
    "export KOKORO_PYTHON=~/.venvs/kokoro/bin/python   # or add it to the MCP server env",
    "The first run downloads the hexgrad/Kokoro-82M weights (~330 MB) from Hugging Face; later runs are offline.",
]


def cached_voices() -> list[str]:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return sorted({p.stem for p in root.glob("models--hexgrad--Kokoro-82M/snapshots/*/voices/*.pt")})


def kokoro_backend(cfg: StudioConfig) -> dict:
    """Cheap readiness probe: does ``KOKORO_PYTHON`` exist and can it import kokoro?"""
    py = cfg.kokoro_python
    status = {"python": py, "importable": False, "voices_cached": cached_voices(),
              "known_voices": KNOWN_VOICES}
    if not py:
        status["reason"] = "KOKORO_PYTHON not set and kokoro not importable from this interpreter"
        return status
    if not Path(py).is_file():
        status["reason"] = f"KOKORO_PYTHON does not exist: {py}"
        return status
    try:
        proc = run_cmd([py, "-I", "-c",
                        "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('kokoro') else 3)"],
                       timeout=60)
    except MediaError as exc:
        status["reason"] = str(exc)
        return status
    status["importable"] = proc.returncode == 0
    if not status["importable"]:
        status["reason"] = f"kokoro is not installed in {py}"
    return status


def _missing_backend(cfg: StudioConfig, reason: str) -> dict:
    return {
        "ok": False,
        "tool": "synthesize_tts",
        "error_type": "KokoroNotInstalled",
        "error": f"Local Kokoro TTS is not available: {reason}",
        "kokoro_python": cfg.kokoro_python,
        "setup": {"pip": "pip install kokoro soundfile", "steps": SETUP_INSTRUCTIONS,
                  "env_var": "KOKORO_PYTHON"},
    }


def synthesize_tts(cfg: StudioConfig, *, text: str, voice: str = DEFAULT_VOICE, speed: float = 1.0,
                   warm_master: bool = False, output_format: str = "wav", output_name: str | None = None,
                   timeout_sec: float = 900) -> dict:
    t0 = time.perf_counter()
    text = (text or "").strip()
    if not text:
        raise StudioInputError("text is required")
    if len(text) > MAX_TEXT_CHARS:
        raise StudioInputError(f"text is {len(text)} characters; the limit is {MAX_TEXT_CHARS}")
    voice = (voice or DEFAULT_VOICE).strip()
    if voice not in KNOWN_VOICES:
        raise StudioInputError(f"unknown voice {voice!r}; choose from {sorted(KNOWN_VOICES)}")
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        raise StudioInputError("speed must be a number") from None
    if not 0.5 <= speed <= 2.0:
        raise StudioInputError("speed must be between 0.5 and 2.0")
    fmt = (output_format or "wav").lower().lstrip(".")
    if fmt not in ("wav", "mp3"):
        raise StudioInputError("output_format must be 'wav' or 'mp3'")
    est = len(text.split()) / WORDS_PER_SEC / speed
    if est > cfg.max_duration_sec:
        raise StudioInputError(f"estimated narration length {est:.0f}s exceeds the cap of "
                               f"{cfg.max_duration_sec:g}s (LOCAL_STUDIO_MAX_DURATION_SEC)")

    backend = kokoro_backend(cfg)
    if not backend["importable"]:
        return _missing_backend(cfg, backend.get("reason", "unknown"))

    out = resolve_output_path(cfg.ensure_output_dir(), output_name, f"tts_{voice}_{int(time.time())}", fmt)
    raw = out.with_name(out.stem + ".raw.wav")
    mastered = out.with_name(out.stem + ".warm.wav")
    try:
        req = json.dumps({"text": text, "voice": voice, "speed": speed, "out_wav": str(raw)})
        try:
            proc = subprocess.run([cfg.kokoro_python, "-I", str(WORKER)], input=req, capture_output=True,
                                  text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return {"ok": False, "tool": "synthesize_tts", "error_type": "Timeout",
                    "error": f"Kokoro did not finish within {timeout_sec:g}s"}
        result = None
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith(MARK):
                result = json.loads(line[len(MARK):])
                break
        if proc.returncode == 3 or (result and result.get("error_type") == "KokoroNotInstalled"):
            return _missing_backend(cfg, (result or {}).get("error", "kokoro import failed"))
        if not result or not result.get("ok") or not raw.is_file():
            err = (result or {}).get("error") or (proc.stderr or "").strip()[-600:] or f"exit {proc.returncode}"
            return {"ok": False, "tool": "synthesize_tts", "error_type": (result or {}).get("error_type", "KokoroError"),
                    "error": err}

        src = raw
        if warm_master:
            run_ffmpeg(["-y", "-i", str(raw), "-af", WARM_CHAIN, "-ac", "1", "-c:a", "pcm_s16le", str(mastered)])
            src = mastered
        if fmt == "mp3":
            encode_mp3(src, out)
        else:
            src.replace(out)
    finally:
        raw.unlink(missing_ok=True)
        mastered.unlink(missing_ok=True)

    verification = verify_audio(out)
    return {
        "ok": verification["passed"],
        "tool": "synthesize_tts",
        "output_path": str(out),
        "engine": "kokoro-82m (local)",
        "voice": voice,
        "voice_description": KNOWN_VOICES[voice],
        "speed": speed,
        "warm_master": bool(warm_master),
        "output_format": fmt,
        "characters": len(text),
        "words": len(text.split()),
        "duration_sec": verification["ffprobe"]["duration_sec"],
        "kokoro": {k: result.get(k) for k in ("model_load_sec", "synth_sec", "voice_cached")},
        "verification": verification,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
