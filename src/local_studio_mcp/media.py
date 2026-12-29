"""FFmpeg / ffprobe helpers and audio level measurement."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SILENCE_RMS_DBFS = -70.0
DBFS_FLOOR = -120.0
_CHUNK_FRAMES = 1 << 16


class MediaError(RuntimeError):
    """FFmpeg / ffprobe failure with a client-safe message."""


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    return shutil.which("ffprobe")


def run_cmd(cmd: list[str], *, timeout: float = 600, cwd: str | Path | None = None,
            env: dict | None = None) -> subprocess.CompletedProcess:
    """Run a command (never via a shell), capturing text output. Raises MediaError on timeout/missing binary."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env,
                              stdin=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise MediaError(f"executable not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"command timed out after {timeout:g}s: {Path(cmd[0]).name}") from exc


def run_ffmpeg(args: list[str], *, timeout: float = 600) -> None:
    exe = ffmpeg_path()
    if not exe:
        raise MediaError("ffmpeg is not installed or not on PATH")
    proc = run_cmd([exe, "-hide_banner", "-nostdin", "-v", "error", *args], timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-6:]
        raise MediaError("ffmpeg failed: " + (" | ".join(tail) or f"exit code {proc.returncode}"))


def _num(val, cast=float):
    try:
        return cast(val)
    except (TypeError, ValueError):
        return None


def ffprobe_info(path: str | Path) -> dict:
    """Structured summary of a media file (always returns a dict; ``error`` set on failure)."""
    p = Path(path)
    info: dict = {
        "path": str(p), "exists": p.is_file(), "file_size_bytes": p.stat().st_size if p.is_file() else 0,
        "format_name": None, "duration_sec": None, "bit_rate": None,
        "audio_codec": None, "sample_rate": None, "channels": None,
        "video_codec": None, "width": None, "height": None,
    }
    if not info["exists"]:
        info["error"] = "file does not exist"
        return info
    exe = ffprobe_path()
    if not exe:
        info["error"] = "ffprobe is not installed or not on PATH"
        return info
    try:
        proc = run_cmd([exe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(p)], timeout=60)
    except MediaError as exc:
        info["error"] = str(exc)
        return info
    if proc.returncode != 0:
        info["error"] = (proc.stderr or "ffprobe failed").strip()[:400]
        return info
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        info["error"] = "ffprobe returned invalid JSON"
        return info
    fmt = data.get("format", {})
    info["format_name"] = fmt.get("format_name")
    info["duration_sec"] = _num(fmt.get("duration"))
    info["bit_rate"] = _num(fmt.get("bit_rate"), int)
    for s in data.get("streams", []):
        kind = s.get("codec_type")
        if kind == "audio" and info["audio_codec"] is None:
            info["audio_codec"] = s.get("codec_name")
            info["sample_rate"] = _num(s.get("sample_rate"), int)
            info["channels"] = _num(s.get("channels"), int)
            if info["duration_sec"] is None:
                info["duration_sec"] = _num(s.get("duration"))
        elif kind == "video" and info["video_codec"] is None:
            disposition = s.get("disposition") or {}
            if disposition.get("attached_pic"):
                continue
            info["video_codec"] = s.get("codec_name")
            info["width"] = _num(s.get("width"), int)
            info["height"] = _num(s.get("height"), int)
            if info["duration_sec"] is None:
                info["duration_sec"] = _num(s.get("duration"))
    if info["duration_sec"] is not None:
        info["duration_sec"] = round(info["duration_sec"], 3)
    return info


def _to_dbfs(x: float) -> float:
    return round(20.0 * math.log10(x), 2) if x > 0 else DBFS_FLOOR


def _pcm_to_float(raw: bytes, sampwidth: int) -> np.ndarray:
    if sampwidth == 1:
        return (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    if sampwidth == 2:
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    if sampwidth == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        return v.astype(np.float32) / 8388608.0
    if sampwidth == 4:
        return (np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    raise ValueError(f"unsupported sample width {sampwidth}")


class _Acc:
    def __init__(self) -> None:
        self.sumsq = 0.0
        self.peak = 0.0
        self.n = 0

    def add(self, x: np.ndarray) -> None:
        if x.size:
            x64 = x.astype(np.float64)
            self.sumsq += float(np.dot(x64, x64))
            self.peak = max(self.peak, float(np.max(np.abs(x64))))
            self.n += x.size


def _levels_wave(p: Path, acc: _Acc) -> tuple[int, int]:
    with wave.open(str(p), "rb") as w:
        sw, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
        while True:
            raw = w.readframes(_CHUNK_FRAMES)
            if not raw:
                break
            acc.add(_pcm_to_float(raw, sw))
    return sr, ch


def _levels_ffmpeg(p: Path, acc: _Acc) -> None:
    exe = ffmpeg_path()
    if not exe:
        raise MediaError("ffmpeg is required to measure non-WAV audio")
    proc = subprocess.Popen([exe, "-hide_banner", "-nostdin", "-v", "error", "-i", str(p), "-vn",
                             "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    leftover = b""
    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(1 << 20)
            if not chunk:
                break
            chunk = leftover + chunk
            usable = len(chunk) - (len(chunk) % 4)
            leftover = chunk[usable:]
            acc.add(np.frombuffer(chunk[:usable], "<f4"))
        _, err = proc.communicate(timeout=120)
    except Exception:
        proc.kill()
        proc.wait()
        raise
    if proc.returncode != 0:
        raise MediaError("ffmpeg could not decode audio: " + (err or b"").decode(errors="replace").strip()[:300])


def measure_audio_levels(path: str | Path) -> dict:
    """RMS / peak dBFS over every sample of every channel; ``is_silent`` when RMS < -70 dBFS.

    PCM WAV is read directly with :mod:`wave` + numpy; anything else (MP3, float WAV, AAC ...) is
    decoded to float32 through an FFmpeg pipe. Both paths stream in chunks, so long files are fine.
    """
    p = Path(path)
    if not p.is_file():
        raise MediaError(f"audio file not found: {p}")
    acc = _Acc()
    method = "wave"
    sr = ch = None
    if p.suffix.lower() in (".wav", ".wave"):
        try:
            sr, ch = _levels_wave(p, acc)
        except (wave.Error, ValueError, EOFError):
            acc = _Acc()
            method = "ffmpeg"
    else:
        method = "ffmpeg"
    if method == "ffmpeg":
        _levels_ffmpeg(p, acc)
    if acc.n == 0:
        raise MediaError(f"no audio samples decoded from {p.name}")
    rms = math.sqrt(acc.sumsq / acc.n)
    rms_db = _to_dbfs(rms)
    out = {
        "rms_dbfs": rms_db,
        "peak_dbfs": _to_dbfs(acc.peak),
        "is_silent": rms_db < SILENCE_RMS_DBFS,
        "silence_threshold_dbfs": SILENCE_RMS_DBFS,
        "samples_measured": acc.n,
        "method": method,
    }
    if sr:
        out["sample_rate"] = sr
        out["channels"] = ch
    return out


def encode_mp3(src: Path, dst: Path, *, bitrate: str = "192k") -> None:
    tmp = dst.with_name(dst.stem + ".part.mp3")
    try:
        run_ffmpeg(["-y", "-i", str(src), "-codec:a", "libmp3lame", "-b:a", bitrate, str(tmp)])
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def verify_audio(path: Path, *, expect_duration: float | None = None, tolerance: float = 0.25) -> dict:
    """ffprobe + level check bundled as a verification block for tool results."""
    probe = ffprobe_info(path)
    levels = measure_audio_levels(path)
    checks = {
        "exists": probe["exists"],
        "non_empty": probe["file_size_bytes"] > 0,
        "has_audio_stream": probe["audio_codec"] is not None,
        "duration_positive": bool(probe["duration_sec"] and probe["duration_sec"] > 0),
        "not_silent": not levels["is_silent"],
    }
    if expect_duration is not None and probe["duration_sec"] is not None:
        checks["duration_matches"] = abs(probe["duration_sec"] - expect_duration) <= max(tolerance, 0.06)
    return {"passed": all(checks.values()), "checks": checks, "ffprobe": probe, "levels": levels}
