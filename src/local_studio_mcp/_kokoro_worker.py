"""Kokoro synthesis worker, executed as ``<KOKORO_PYTHON> -I _kokoro_worker.py`` (isolated mode).

It runs inside whichever interpreter has Kokoro installed (often a separate venv with torch),
so it only depends on the standard library, numpy and kokoro. Request JSON arrives on stdin;
the result is printed as one line prefixed with ``@@RESULT@@`` so library chatter on stdout
can never corrupt it. Exit code 3 means "kokoro is not importable".
"""

import json
import os
import sys
import time
import wave
from pathlib import Path

KOKORO_SR = 24000
KOKORO_REPO = "hexgrad/Kokoro-82M"
MARK = "@@RESULT@@"


def _emit(payload, code=0):
    sys.stdout.write("\n" + MARK + json.dumps(payload) + "\n")
    sys.stdout.flush()
    sys.exit(code)


def _voices_cached():
    root = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    return sorted({p.stem for p in root.glob("models--hexgrad--Kokoro-82M/snapshots/*/voices/*.pt")})


def main():
    req = json.loads(sys.stdin.read() or "{}")
    text, voice = req["text"], req["voice"]
    speed, out = float(req.get("speed", 1.0)), Path(req["out_wav"])
    cached = _voices_cached()
    if voice in cached:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import warnings
    warnings.filterwarnings("ignore")
    try:
        import numpy as np
        from kokoro import KPipeline
    except ImportError as exc:
        _emit({"ok": False, "error_type": "KokoroNotInstalled", "error": str(exc)}, 3)
    t0 = time.perf_counter()
    pipe = KPipeline(lang_code=voice[0].lower(), repo_id=KOKORO_REPO)
    load = time.perf_counter() - t0
    chunks = []
    pause = np.zeros(int(0.15 * KOKORO_SR), np.float32)
    for _, _, audio in pipe(text, voice=voice, speed=speed):
        if audio is None:
            continue
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        chunks.extend([arr.astype(np.float32).reshape(-1), pause])
    if not chunks:
        _emit({"ok": False, "error_type": "EmptyAudio", "error": "Kokoro returned no audio"}, 4)
    x = np.concatenate(chunks[:-1])
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(KOKORO_SR)
        w.writeframes(pcm.tobytes())
    _emit({"ok": True, "out_wav": str(out), "sample_rate": KOKORO_SR, "samples": int(x.size),
           "model_load_sec": round(load, 3), "synth_sec": round(time.perf_counter() - t0 - load, 3),
           "voice_cached": voice in cached})


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # report, never hang the parent
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:500]}, 1)
