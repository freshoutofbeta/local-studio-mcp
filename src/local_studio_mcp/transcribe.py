"""Local speech-to-text with TinyASR (optional backend) via its CLI wrapper ``tinyasr-cli``.

TinyASR (https://github.com/dkaraush/tinyasr, Apache-2.0) is a small Rust ASR library with ~30-38 MiB int4 models,
tinylid language identification and tinypar paragraphing. It has no CLI of its own; the server talks to a
``tinyasr-cli`` binary built against its C API (see README "Transcription (optional TinyASR backend)").

The CLI prints word timestamps as JSON; everything else (plain text, SRT, VTT, paragraph Markdown) is formatted
here, so the formatting is testable without the backend.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .config import StudioConfig, StudioInputError, resolve_input_file, resolve_output_path
from .media import MediaError, ffprobe_info, run_cmd, run_ffmpeg

FORMATS = ("txt", "srt", "vtt", "md", "json")
DEFAULT_FORMATS = ("txt", "srt", "vtt", "md")
_LANG_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,12})?$")

# Subtitle cue rules (kept identical to tinyasr-cli's own SRT/VTT writer).
CUE_MAX_CHARS = 84  # two subtitle lines of ~42 characters
CUE_MAX_SEC = 7.0
CUE_GAP_SEC = 1.0  # a silence longer than this starts a new cue
CUE_SOFT_CHARS = 20  # a sentence end closes the cue once it has at least this many characters
_SENTENCE_END = (".", "?", "!", ";", ":", "\u3002", "\uff1f", "\uff01")

SETUP_INSTRUCTIONS = [
    "git clone https://github.com/dkaraush/tinyasr && cd tinyasr   # Apache-2.0",
    "cargo build --release --features c-api   # Rust >= 1.89 (older toolchains: see README for the feature flags)",
    "build the tinyasr-cli wrapper against target/release/libtinyasr.a (see README) and put it on PATH,",
    "  or export LOCAL_STUDIO_TINYASR_BIN=/path/to/tinyasr-cli",
    "gunzip a language pack (e.g. models/en-ru-uk.tzf.gz) plus silero_vad.onnx.gz, tinylid.bin.gz and "
    "tinypar.tpar.gz into one directory",
    "export LOCAL_STUDIO_TINYASR_MODELS_DIR=/path/to/that/dir   # or add both vars to the MCP server env",
]


# =========================================================================== formatting (pure functions)
def _is_break(w: dict) -> bool:
    return str(w.get("text", "")).startswith("\n")


def words_to_text(words: list[dict], keep_breaks: bool = True) -> str:
    """Join words with spaces (none before ``join`` words). tinypar's "\\n" / "\\n\\n" words become line /
    paragraph breaks when ``keep_breaks``; otherwise they are dropped."""
    out: list[str] = []
    line_start = True
    for w in words:
        t = str(w.get("text", ""))
        if _is_break(w):
            if keep_breaks:
                while out and out[-1] == " ":
                    out.pop()
                out.append("\n\n" if t.startswith("\n\n") else "\n")
                line_start = True
            continue
        if not t:
            continue
        if not line_start and not w.get("join"):
            out.append(" ")
        out.append(t)
        line_start = False
    return "".join(out).strip()


def build_cues(words: list[dict]) -> list[dict]:
    """Group timed words into subtitle cues ``{"start", "end", "text"}``.

    A new cue starts at a tinypar break, after a silence > CUE_GAP_SEC, or when the cue would exceed
    CUE_MAX_CHARS / CUE_MAX_SEC; a sentence end closes a cue once it has CUE_SOFT_CHARS characters."""
    cues: list[dict] = []
    cur: list[dict] = []
    chars = 0

    def flush() -> None:
        nonlocal cur, chars
        if cur:
            start = float(cur[0]["start"])
            end = max(float(cur[-1]["end"]), start)
            if end <= start:
                end = start + 0.5
            cues.append({"start": start, "end": end, "text": words_to_text(cur, keep_breaks=False)})
        cur, chars = [], 0

    for w in words:
        if _is_break(w):
            flush()
            continue
        t = str(w.get("text", ""))
        if not t:
            continue
        add = len(t) + (1 if cur and not w.get("join") else 0)
        if cur and (float(w["start"]) - float(cur[-1]["end"]) > CUE_GAP_SEC or chars + add > CUE_MAX_CHARS
                    or float(w["end"]) - float(cur[0]["start"]) > CUE_MAX_SEC):
            flush()
            add = len(t)
        cur.append(w)
        chars += add
        if t.rstrip("\"')").endswith(_SENTENCE_END) and chars >= CUE_SOFT_CHARS:
            flush()
    flush()
    return cues


def format_timestamp(seconds: float, sep: str = ",") -> str:
    ms = int(round(max(0.0, float(seconds)) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def to_srt(cues: list[dict]) -> str:
    return "".join(f"{i}\n{format_timestamp(c['start'])} --> {format_timestamp(c['end'])}\n{c['text']}\n\n"
                   for i, c in enumerate(cues, 1))


def to_vtt(cues: list[dict]) -> str:
    return "WEBVTT\n\n" + "".join(
        f"{format_timestamp(c['start'], '.')} --> {format_timestamp(c['end'], '.')}\n{c['text']}\n\n" for c in cues)


def to_markdown(words: list[dict], title: str | None = None) -> str:
    """Paragraphs from tinypar breaks (a line break inside a paragraph becomes a Markdown hard break)."""
    body = words_to_text(words, keep_breaks=True)
    paras = [p.strip().replace("\n", "  \n") for p in body.split("\n\n") if p.strip()]
    head = f"# {title}\n\n" if title else ""
    return head + "\n\n".join(paras) + "\n"


# =========================================================================== backend discovery
def _models_dir(cfg: StudioConfig) -> Path | None:
    if cfg.tinyasr_models_dir:
        return cfg.tinyasr_models_dir
    if cfg.tinyasr_bin:  # the CLI's own default: <bin dir>/../models-raw
        return (cfg.tinyasr_bin.parent / ".." / "models-raw").resolve()
    return None


def tinyasr_backend(cfg: StudioConfig) -> dict:
    """Cheap readiness probe: binary present and executable, models dir with a .tzf pack + silero_vad.onnx."""
    exe = cfg.tinyasr_bin
    mdir = _models_dir(cfg)
    status: dict = {"available": False, "bin": str(exe or ""), "models_dir": str(mdir or ""), "models": [],
                    "language_id": False, "paragraphs": False}
    if not exe:
        status["reason"] = "LOCAL_STUDIO_TINYASR_BIN not set and tinyasr-cli not found on PATH"
        return status
    if not exe.is_file() or not os.access(exe, os.X_OK):
        status["reason"] = f"TinyASR CLI is not an executable file: {exe}"
        return status
    if not mdir or not mdir.is_dir():
        status["reason"] = f"TinyASR models dir not found: {mdir or '(unset)'} (set LOCAL_STUDIO_TINYASR_MODELS_DIR)"
        return status
    status["models"] = sorted(p.stem for p in mdir.glob("*.tzf"))
    status["languages"] = sorted({code for m in status["models"] for code in m.split("-") if code})
    status["language_id"] = (mdir / "tinylid.bin").is_file()
    status["paragraphs"] = (mdir / "tinypar.tpar").is_file()
    if not status["models"]:
        status["reason"] = f"no uncompressed *.tzf model in {mdir} (gunzip a pack from tinyasr/models/)"
        return status
    if not (mdir / "silero_vad.onnx").is_file():
        status["reason"] = f"silero_vad.onnx missing in {mdir} (gunzip models/silero_vad.onnx.gz)"
        return status
    status["available"] = True
    return status


def _missing_backend(cfg: StudioConfig, reason: str) -> dict:
    return {
        "ok": False,
        "tool": "transcribe_media",
        "error_type": "TinyASRNotInstalled",
        "error": f"Local TinyASR transcription is not available: {reason}",
        "tinyasr_bin": str(cfg.tinyasr_bin or ""),
        "setup": {"steps": SETUP_INSTRUCTIONS,
                  "env_vars": ["LOCAL_STUDIO_TINYASR_BIN", "LOCAL_STUDIO_TINYASR_MODELS_DIR",
                               "LOCAL_STUDIO_TINYASR_THREADS (optional)"]},
    }


# =========================================================================== tool
def _norm_formats(formats) -> list[str]:
    if formats is None or formats == "" or formats == []:
        return list(DEFAULT_FORMATS)
    if isinstance(formats, str):
        formats = [f for f in re.split(r"[,\s]+", formats) if f]
    if not isinstance(formats, (list, tuple)):
        raise StudioInputError("formats must be a list such as ['txt', 'srt', 'vtt', 'md']")
    out: list[str] = []
    for f in formats:
        f = str(f).lower().lstrip(".")
        f = "md" if f in ("markdown", "paragraphs") else f
        if f not in FORMATS:
            raise StudioInputError(f"unknown output format {f!r}; choose from {list(FORMATS)}")
        if f not in out:
            out.append(f)
    return out


def _norm_language(language: str | None) -> str | None:
    lang = (language or "").strip()
    if not lang or lang.lower() == "auto":
        return None
    if not _LANG_RE.match(lang):
        raise StudioInputError(f"language must be a code such as 'en', 'es' or 'uz-Cyrl', or 'auto'; got {language!r}")
    return lang


def transcribe_media(cfg: StudioConfig, *, input_path: str, language: str | None = None,
                     formats: list[str] | None = None, output_name: str | None = None, paragraphs: bool = True,
                     threads: int | None = None) -> dict:
    t0 = time.perf_counter()
    src = resolve_input_file(input_path)
    lang = _norm_language(language)
    fmts = _norm_formats(formats)
    if threads is not None:
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 256:
            raise StudioInputError("threads must be an integer between 1 and 256")
    n_threads = threads or cfg.tinyasr_threads or max(1, min(4, os.cpu_count() or 1))

    backend = tinyasr_backend(cfg)
    if not backend["available"]:
        return _missing_backend(cfg, backend.get("reason", "unknown"))
    if lang is None and not backend["language_id"]:
        raise StudioInputError("language='auto' needs tinylid.bin in the models dir; pass a language code instead")

    probe = ffprobe_info(src)
    if probe.get("error"):
        raise MediaError(f"cannot read {src.name}: {probe['error']}")
    if not probe.get("audio_codec"):
        raise StudioInputError(f"{src.name} has no audio stream to transcribe")
    duration = probe.get("duration_sec") or 0.0

    out_dir = cfg.ensure_output_dir()
    base = resolve_output_path(out_dir, output_name, f"transcript_{src.stem}_{int(time.time())}", "txt")
    stem = base.with_suffix("")
    wav = stem.with_name(stem.name + ".tmp16k.wav")
    summary_json = stem.with_name(stem.name + ".tmp.json")
    try:
        t_ex = time.perf_counter()
        run_ffmpeg(["-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                   timeout=max(120.0, duration))
        extract_sec = time.perf_counter() - t_ex
        cmd = [str(cfg.tinyasr_bin), "-i", str(wav), "-l", lang or "auto", "-m", str(_models_dir(cfg)),
               "-t", str(n_threads), "--no-files", "--json", str(summary_json)]
        if not paragraphs:
            cmd.append("--no-para")
        proc = run_cmd(cmd, timeout=max(300.0, duration * 2.0))
        if proc.returncode != 0 or not summary_json.is_file():
            tail = " | ".join((proc.stderr or "").strip().splitlines()[-4:]) or f"exit code {proc.returncode}"
            return {"ok": False, "tool": "transcribe_media", "error_type": "TinyASRError", "error": tail}
        try:
            res = json.loads(summary_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {"ok": False, "tool": "transcribe_media", "error_type": "TinyASRError",
                    "error": f"tinyasr-cli wrote invalid JSON: {exc}"}
    finally:
        wav.unlink(missing_ok=True)
        summary_json.unlink(missing_ok=True)

    words = [w for w in res.get("words", []) if isinstance(w, dict) and "start" in w and "end" in w]
    cues = build_cues(words)
    text = words_to_text(words, keep_breaks=True)
    has_para = bool(res.get("paragraphs"))
    outputs: dict[str, str] = {}
    notes: list[str] = []
    for f in fmts:
        if f == "md" and not has_para:
            notes.append("md skipped: paragraphing (tinypar.tpar) is not available or paragraphs=false")
            continue
        path = stem.with_name(f"{stem.name}.{f}")
        if f == "txt":
            content = text + "\n"
        elif f == "srt":
            content = to_srt(cues)
        elif f == "vtt":
            content = to_vtt(cues)
        elif f == "md":
            content = to_markdown(words)
        else:  # json: word timestamps
            content = json.dumps({"language": res.get("language"), "words": words}, ensure_ascii=False, indent=1) + "\n"
        path.write_text(content, encoding="utf-8")
        outputs[f] = str(path)

    timing = res.get("timing_ms") or {}
    elapsed = time.perf_counter() - t0
    result = {
        "ok": True,
        "tool": "transcribe_media",
        "engine": "tinyasr (local)",
        "input_path": str(src),
        "output_paths": outputs,
        "language": res.get("language"),
        "language_auto": lang is None,
        "language_probability": res.get("language_probability"),
        "model": Path(str(res.get("model", ""))).stem,
        "paragraphs": has_para,
        "text": text,
        "word_count": len([w for w in words if not _is_break(w)]),
        "segment_count": len(cues),
        "audio_duration_sec": round(float(res.get("audio_seconds") or duration), 3),
        "threads": res.get("threads", n_threads),
        "timing": {
            "extract_audio_sec": round(extract_sec, 3),
            "language_id_sec": round(timing.get("lid", 0.0) / 1000, 3),
            "model_load_sec": round(timing.get("model_load", 0.0) / 1000, 3),
            "transcribe_sec": round(timing.get("transcribe", 0.0) / 1000, 3),
            "elapsed_sec": round(elapsed, 3),
        },
    }
    if result["audio_duration_sec"] > 0:
        result["timing"]["realtime_factor"] = round(elapsed / result["audio_duration_sec"], 4)
    if notes:
        result["notes"] = notes
    return result
