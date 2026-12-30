"""Local Studio MCP server: 7 tools + 7 slash-command prompts over stdio.

Nothing here writes to stdout (stdout *is* the MCP transport); subprocess output is always
captured. Every tool returns a JSON-serialisable dict and converts failures into
``{"ok": false, "error_type": ..., "error": ...}`` so one bad call never kills the server.
"""

from __future__ import annotations

import functools
import logging
import os
import platform
import shutil
import sys
import time
import traceback
from typing import Any, Callable

import anyio
from mcp.server.fastmcp import FastMCP

from . import __version__
from .ambient import DEFAULT_PRESET, LAYERS, PRESETS
from .ambient import describe as describe_ambient
from .ambient import generate_ambient as _generate_ambient
from .config import StudioConfig, StudioInputError
from .media import MediaError, run_cmd
from .pr_demo import example_spec
from .pr_demo import render_pr_demo as _render_pr_demo
from .sleep_story import list_specs
from .sleep_story import probe_backend as sleep_backend
from .sleep_story import render_sleep_story as _render_sleep_story
from .slicer import gemini_slice_available
from .slicer import slice_media as _slice_media
from .tts import DEFAULT_VOICE, KNOWN_VOICES, kokoro_backend
from .transcribe import DEFAULT_FORMATS, FORMATS, tinyasr_backend
from .transcribe import transcribe_media as _transcribe_media
from .tts import synthesize_tts as _synthesize_tts

log = logging.getLogger("local_studio_mcp")

INSTRUCTIONS = (
    "Local Studio MCP is a zero-subscription media studio that runs entirely on this machine. "
    "Use studio_status first to see which backends are ready. generate_ambient and slice_media "
    "work everywhere (numpy/scipy + FFmpeg). synthesize_tts needs local Kokoro; transcribe_media needs "
    "local TinyASR (optional). render_sleep_story "
    "and render_pr_demo default to dry_run=true: show the plan to the user before rendering. "
    "All outputs land in LOCAL_STUDIO_OUTPUT_DIR; every result includes ffprobe verification."
)

mcp = FastMCP("local-studio-mcp", instructions=INSTRUCTIONS)

TOOL_NAMES = ["studio_status", "generate_ambient", "synthesize_tts", "slice_media", "render_sleep_story",
              "render_pr_demo", "transcribe_media"]
PROMPT_NAMES = ["studio-status", "ambient", "tts", "slice", "sleep-story", "demo", "transcribe"]


def _config() -> StudioConfig:
    return StudioConfig.from_env()


def _error(tool: str, exc: BaseException) -> dict:
    if isinstance(exc, StudioInputError):
        kind = "InvalidInput"
    elif isinstance(exc, MediaError):
        kind = "MediaError"
    else:
        kind = type(exc).__name__
        log.error("tool %s crashed:\n%s", tool, traceback.format_exc())
    return {"ok": False, "tool": tool, "error_type": kind, "error": str(exc) or kind}


async def _run(tool: str, fn: Callable[..., dict], /, **kwargs: Any) -> dict:
    """Run a blocking studio function in a worker thread and convert every failure to a dict."""
    try:
        cfg = _config()
        return await anyio.to_thread.run_sync(functools.partial(fn, cfg, **kwargs))
    except Exception as exc:  # noqa: BLE001 - the server must survive anything a tool does
        return _error(tool, exc)


# =========================================================================== status
def _ffmpeg_version() -> str | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    try:
        first = (run_cmd([exe, "-version"], timeout=20).stdout or "").splitlines()
        return first[0] if first else None
    except MediaError:
        return None


def studio_status_impl(cfg: StudioConfig) -> dict:
    t0 = time.perf_counter()
    out_dir_ok = True
    try:
        cfg.ensure_output_dir()
        out_dir_ok = os.access(cfg.output_dir, os.W_OK)
    except OSError:
        out_dir_ok = False
    kokoro = kokoro_backend(cfg)
    sleep = sleep_backend(cfg)
    sleep_summary = {"available": bool(sleep.get("available")), "studio_dir": str(cfg.sleep_story_dir or ""),
                     "python": sleep.get("python"), "version": sleep.get("version"),
                     "ambient_presets": sorted((sleep.get("ambient_presets") or {}).keys()),
                     "episode_specs": list_specs(cfg)}
    if not sleep.get("available"):
        sleep_summary["reason"] = sleep.get("reason") or sleep.get("error")
    pr_ok = bool(cfg.pr_demo_dir and cfg.pr_demo_dir.is_dir())
    asr = tinyasr_backend(cfg)
    backends = {
        "ffmpeg": {"available": bool(shutil.which("ffmpeg")), "path": shutil.which("ffmpeg"),
                   "version": _ffmpeg_version()},
        "ffprobe": {"available": bool(shutil.which("ffprobe")), "path": shutil.which("ffprobe")},
        "ambient_synth": {"available": True, "engine": "numpy + scipy circular-FFT (built in)"},
        "kokoro_tts": {"available": kokoro["importable"], "python": kokoro["python"],
                       "voices_cached": kokoro["voices_cached"],
                       **({"reason": kokoro["reason"]} if kokoro.get("reason") else {})},
        "gemini_slice": {"available": gemini_slice_available(cfg), "path": str(cfg.gemini_slice_path or ""),
                         "python": cfg.gemini_slice_python,
                         "fallback": "standalone FFmpeg (segment/keyframes) + python CSV slicing"},
        "sleep_story_studio": sleep_summary,
        "pr_demo_studio": {"available": pr_ok, "studio_dir": str(cfg.pr_demo_dir or ""),
                           "example_spec": example_spec(cfg)},
        "tinyasr": asr,
    }
    return {
        "ok": True,
        "tool": "studio_status",
        "server": {"name": "local-studio-mcp", "version": __version__, "python": sys.version.split()[0],
                   "platform": platform.platform(), "transport": "stdio"},
        "config": {**cfg.to_dict(), "output_dir_writable": out_dir_ok},
        "backends": backends,
        "ready_tools": {
            "studio_status": True,
            "generate_ambient": backends["ffprobe"]["available"],  # synth is built in; ffprobe verifies
            "synthesize_tts": kokoro["importable"],
            "slice_media": backends["ffmpeg"]["available"],
            "render_sleep_story": sleep_summary["available"],
            "render_pr_demo": pr_ok,
            "transcribe_media": asr["available"] and backends["ffmpeg"]["available"],
        },
        "ambient": describe_ambient(),
        "voices": KNOWN_VOICES,
        "tools": TOOL_NAMES,
        "prompts": [f"/{p}" for p in PROMPT_NAMES],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =========================================================================== tools
@mcp.tool()
async def studio_status() -> dict:
    """Report server version, configuration, and which local backends are ready (FFmpeg, built-in
    ambient synth, Kokoro TTS, gemini_slice.py, Sleep Story Studio, PR Demo Studio, TinyASR), plus all
    ambient presets/layers and TTS voices. Call this first."""
    return await _run("studio_status", studio_status_impl)


@mcp.tool()
async def generate_ambient(
    preset: str | None = None,
    layers: list[str] | None = None,
    duration_sec: float = 60.0,
    sample_rate: int = 48000,
    seed: int = 42,
    output_format: str = "wav",
    target_rms_dbfs: float = -24.0,
    output_name: str | None = None,
) -> dict:
    """Synthesize a seamless-looping stereo ambient soundscape locally (no downloads).

    preset: rain_carriage | canal_night | fireplace_rain | alpine_wind | deep_brown | midnight_train
            (default rain_carriage when neither preset nor layers is given).
    layers: any of rain, carriage, fireplace, wind, canal, brown_noise, pink_noise, drone.
            With a preset they are added to it (at -6 dB); alone they form a custom mix.
    duration_sec: 1..LOCAL_STUDIO_MAX_DURATION_SEC (default cap 600). seed makes output reproducible.
    output_format: wav (16-bit PCM stereo, sample-exact loop) or mp3.
    Returns the file path plus ffprobe + RMS/peak verification."""
    return await _run("generate_ambient", _generate_ambient, preset=preset, layers=layers,
                      duration_sec=duration_sec, sample_rate=sample_rate, seed=seed, output_format=output_format,
                      target_rms_dbfs=target_rms_dbfs, output_name=output_name)


@mcp.tool()
async def synthesize_tts(
    text: str,
    voice: str = DEFAULT_VOICE,
    speed: float = 1.0,
    warm_master: bool = False,
    output_format: str = "wav",
    output_name: str | None = None,
) -> dict:
    """Narrate text with local Kokoro-82M TTS.

    voice: bm_george (default, warm British male), bf_emma, am_michael, am_fenrir, am_puck,
           af_bella, af_heart. speed: 0.5..2.0. warm_master: apply a warm EQ/de-ess/compression
           chain (48 kHz). output_format: wav or mp3. If Kokoro is missing, returns setup steps."""
    return await _run("synthesize_tts", _synthesize_tts, text=text, voice=voice, speed=speed,
                      warm_master=warm_master, output_format=output_format, output_name=output_name)


@mcp.tool()
async def slice_media(
    input_path: str,
    mode: str = "segment",
    start: str | None = None,
    end: str | None = None,
    reencode: bool = False,
    max_frames: int = 6,
    timestamps: list[str] | None = None,
    strategy: str = "interval",
    image_format: str = "png",
    pages: str | None = None,
    sheet: str | None = None,
    rows: str | None = None,
    backend: str = "auto",
    output_name: str | None = None,
) -> dict:
    """Slice media or documents into smaller pieces.

    mode="segment": cut video/audio between start and end (HH:MM:SS, MM:SS or seconds). Stream copy
      by default (via gemini_slice.py when available, else FFmpeg); reencode=true gives a
      frame-accurate FFmpeg cut. backend: auto | ffmpeg | gemini_slice.
    mode="keyframes": export still frames (png/jpg): max_frames evenly spaced (strategy="interval"),
      real keyframes (strategy="keyframes"), or explicit timestamps.
    mode="document": PDF pages ("1-3,7") or CSV/TSV/XLSX rows/sheet via gemini_slice.py
      (CSV/TSV also work without it).
    Returns output path(s), size savings and ffprobe info."""
    return await _run("slice_media", _slice_media, input_path=input_path, mode=mode, start=start, end=end,
                      reencode=reencode, max_frames=max_frames, timestamps=timestamps, strategy=strategy,
                      image_format=image_format, pages=pages, sheet=sheet, rows=rows, backend=backend,
                      output_name=output_name)


@mcp.tool()
async def render_sleep_story(
    spec: str | None = None,
    dry_run: bool = True,
    preview: bool = True,
    opening_clip: str | None = None,
    duration: float | None = None,
    voice: str | None = None,
    ambient: str | None = None,
    particles: str | None = None,
    offline: bool = True,
) -> dict:
    """Plan or render a long-form sleep story video with Sleep Story Studio.

    spec: episode .json/.md path or an episode id from the studio's episodes/ folder (omit with
      dry_run=true to list available specs). dry_run=true (default) inspects the spec, checks
      backend readiness and returns the exact command + expected outputs WITHOUT rendering.
    dry_run=false renders: preview=true makes a ~90 s 3-act preview (minutes); preview=false is the
      full ~2 h render (hours). offline=true uses the procedural painter instead of Gemini art."""
    return await _run("render_sleep_story", _render_sleep_story, spec=spec, dry_run=dry_run, preview=preview,
                      opening_clip=opening_clip, duration=duration, voice=voice, ambient=ambient,
                      particles=particles, offline=offline)


@mcp.tool()
async def render_pr_demo(
    spec: str | None = None,
    diff: str | None = None,
    git_range: str | None = None,
    repo_dir: str | None = None,
    title: str | None = None,
    pr_number: int | None = None,
    repo: str | None = None,
    headline: str | None = None,
    voice: str | None = None,
    mode: str | None = None,
    no_tts: bool = False,
    dry_run: bool = True,
    output_name: str | None = None,
) -> dict:
    """Plan or render a narrated 1080p pull-request demo video with PR Demo Studio.

    Provide a demo spec JSON (before/after UI), a unified diff file, and/or a git_range
    (e.g. main..feature, with repo_dir). dry_run=true (default) returns the storyboard scenes,
    narration, estimated duration and the exact CLI command. dry_run=false renders the MP4 plus
    keyframes, storyboard JSON and a PR comment. mode: split | wipe | both. no_tts: tone narration."""
    return await _run("render_pr_demo", _render_pr_demo, spec=spec, diff=diff, git_range=git_range,
                      repo_dir=repo_dir, title=title, pr_number=pr_number, repo=repo, headline=headline,
                      voice=voice, mode=mode, no_tts=no_tts, dry_run=dry_run, output_name=output_name)


@mcp.tool()
async def transcribe_media(
    input_path: str,
    language: str | None = None,
    formats: list[str] | None = None,
    output_name: str | None = None,
    paragraphs: bool = True,
    threads: int | None = None,
) -> dict:
    """Transcribe speech in an audio or video file locally with TinyASR (optional backend; audio is
    extracted with FFmpeg).

    language: a code such as en, es, ru, or "auto"/omitted to detect it with tinylid.
    formats: any of txt, srt, vtt, md (paragraph Markdown via tinypar), json (word timestamps);
      default txt, srt, vtt, md. output_name: base name inside LOCAL_STUDIO_OUTPUT_DIR.
    paragraphs: insert tinypar paragraph breaks. threads: CPU threads (default
      LOCAL_STUDIO_TINYASR_THREADS or 4). Returns output paths, detected language, text, segment
      (subtitle cue) count and timing. If TinyASR is missing, returns setup steps."""
    return await _run("transcribe_media", _transcribe_media, input_path=input_path, language=language,
                      formats=formats, output_name=output_name, paragraphs=paragraphs, threads=threads)


# =========================================================================== prompts (slash commands)
@mcp.prompt(name="studio-status", description="Check which local media backends are ready")
def prompt_studio_status() -> str:
    return ("Call the `studio_status` tool of local-studio-mcp. Then give me a compact readiness table: "
            "one row per backend (FFmpeg, ambient synth, Kokoro TTS, gemini_slice, Sleep Story Studio, "
            "PR Demo Studio, TinyASR) with ready/not ready and the one-line fix for anything missing. Finish with "
            "the output directory and the ambient presets I can use.")


@mcp.prompt(name="ambient", description="Generate a seamless procedural ambient soundscape")
def prompt_ambient(preset: str = DEFAULT_PRESET, duration_sec: str = "60", layers: str = "",
                   output_format: str = "wav", seed: str = "42") -> str:
    layer_list = [s.strip() for s in layers.split(",") if s.strip()]
    args = {"preset": preset or None, "duration_sec": duration_sec, "output_format": output_format,
            "seed": seed}
    if layer_list:
        args["layers"] = layer_list
    return (f"Use local-studio-mcp's `generate_ambient` tool with {args}. "
            f"Available presets: {', '.join(PRESETS)}; layers: {', '.join(LAYERS)}. "
            "After it finishes, report the output path, duration, RMS/peak dBFS and whether the "
            "verification passed. If anything fails, show the error and suggest a fix.")


@mcp.prompt(name="tts", description="Narrate text with local Kokoro TTS")
def prompt_tts(text: str, voice: str = DEFAULT_VOICE, speed: str = "1.0", warm_master: str = "true",
               output_format: str = "wav") -> str:
    return (f"Use local-studio-mcp's `synthesize_tts` tool to narrate the text below with voice={voice!r}, "
            f"speed={speed}, warm_master={warm_master}, output_format={output_format!r}. "
            f"Known voices: {', '.join(f'{k} ({v})' for k, v in KNOWN_VOICES.items())}. "
            "Report the output path, duration and level check. If Kokoro is not installed, show the "
            f"setup steps from the result.\n\nText:\n{text}")


@mcp.prompt(name="slice", description="Cut a clip, grab still frames, or slice a document")
def prompt_slice(input_path: str, mode: str = "segment", start: str = "", end: str = "",
                 extra: str = "") -> str:
    return (f"Use local-studio-mcp's `slice_media` tool on {input_path!r} with mode={mode!r}"
            + (f", start={start!r}" if start else "") + (f", end={end!r}" if end else "")
            + (f". Additional options: {extra}" if extra else "")
            + ". Modes: segment (start/end cut; reencode=true for frame accuracy), keyframes (still "
              "frames: max_frames, strategy=interval|keyframes, or timestamps), document (PDF pages / "
              "CSV-XLSX rows). Report every output path, the size reduction and the ffprobe summary.")


@mcp.prompt(name="sleep-story", description="Plan (dry run) or render a sleep-story episode")
def prompt_sleep_story(spec: str = "", preview: str = "true", voice: str = "", ambient: str = "") -> str:
    opts = ", ".join(f"{k}={v!r}" for k, v in (("spec", spec), ("voice", voice), ("ambient", ambient)) if v)
    return ("Use local-studio-mcp's `render_sleep_story` tool with dry_run=true"
            + (f", {opts}" if opts else "") + f", preview={preview}. "
            "Summarise the plan: episode title, chapters, word count, the exact render command, expected "
            "outputs and any readiness problems. If no spec was given, list the available specs. Do NOT "
            "start a real render (dry_run=false) until I explicitly confirm.")


@mcp.prompt(name="demo", description="Plan (dry run) or render a narrated PR demo video")
def prompt_demo(spec: str = "", diff: str = "", git_range: str = "", repo_dir: str = "", title: str = "") -> str:
    opts = ", ".join(f"{k}={v!r}" for k, v in (("spec", spec), ("diff", diff), ("git_range", git_range),
                                                ("repo_dir", repo_dir), ("title", title)) if v)
    return ("Use local-studio-mcp's `render_pr_demo` tool with dry_run=true"
            + (f", {opts}" if opts else "") + ". Show me the storyboard as a numbered scene list "
            "(kind, title, narration), the estimated duration and the exact CLI command. Ask me before "
            "rendering for real with dry_run=false.")


@mcp.prompt(name="transcribe", description="Transcribe audio or video locally to text, SRT and VTT")
def prompt_transcribe(input_path: str, language: str = "auto", formats: str = ",".join(DEFAULT_FORMATS),
                      output_name: str = "") -> str:
    fmt_list = [s.strip() for s in formats.split(",") if s.strip()]
    args = {"input_path": input_path, "language": language or "auto", "formats": fmt_list}
    if output_name:
        args["output_name"] = output_name
    return (f"Use local-studio-mcp's `transcribe_media` tool with {args}. "
            f"Formats available: {', '.join(FORMATS)} (md = paragraphs via tinypar). "
            "Report the detected language (and its probability when it was auto-detected), the output paths, "
            "the segment count, the audio duration and the transcription time / real-time factor, then show "
            "the first few lines of the transcript. If TinyASR is not installed, show the setup steps from the "
            "result.")


def main() -> None:
    """Console entry point: serve MCP over stdio."""
    if len(sys.argv) > 1 and sys.argv[1] in ("--version", "-V"):
        print(f"local-studio-mcp {__version__}")
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        print("local-studio-mcp: zero-subscription local media studio MCP server (stdio).\n"
              "Run without arguments from an MCP client, e.g.\n"
              "  claude mcp add --scope user local-studio-mcp -- local-studio-mcp\n"
              f"Tools: {', '.join(TOOL_NAMES)}\nPrompts: {', '.join('/' + p for p in PROMPT_NAMES)}")
        return
    logging.basicConfig(level=os.environ.get("LOCAL_STUDIO_LOG_LEVEL", "WARNING"), stream=sys.stderr,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
