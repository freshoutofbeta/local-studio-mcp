"""transcribe_media (optional TinyASR backend): formatting, graceful errors, a fake CLI, MCP protocol, real backend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from local_studio_mcp.config import StudioConfig, StudioInputError
from local_studio_mcp.media import MediaError
from local_studio_mcp.server import studio_status_impl
from local_studio_mcp.transcribe import (build_cues, format_timestamp, tinyasr_backend, to_markdown, to_srt, to_vtt,
                                         transcribe_media, words_to_text)

from .conftest import requires_ffmpeg

# Word timestamps exactly as tinyasr-cli / the TinyASR C API emit them (tinypar breaks are "\n" / "\n\n" words).
WORDS = [
    {"text": "Hello", "start": 0.04, "end": 0.40},
    {"text": "there.", "start": 0.40, "end": 0.92},
    {"text": "This", "start": 1.10, "end": 1.30},
    {"text": "is", "start": 1.30, "end": 1.42},
    {"text": "a", "start": 1.42, "end": 1.50},
    {"text": "local", "start": 1.50, "end": 1.90},
    {"text": "test.", "start": 1.90, "end": 2.40},
    {"text": "\n\n", "start": 2.40, "end": 2.40, "join": True},
    {"text": "After", "start": 4.00, "end": 4.30},
    {"text": "a", "start": 4.30, "end": 4.40},
    {"text": "pause,", "start": 4.40, "end": 4.90},
    {"text": "more", "start": 6.50, "end": 6.80},
    {"text": "words!", "start": 6.80, "end": 7.25},
]

EXPECTED_SRT = (
    "1\n00:00:00,040 --> 00:00:02,400\nHello there. This is a local test.\n\n"
    "2\n00:00:04,000 --> 00:00:04,900\nAfter a pause,\n\n"
    "3\n00:00:06,500 --> 00:00:07,250\nmore words!\n\n"
)


# =========================================================================== formatting
def test_words_to_text_with_paragraphs_and_join():
    assert words_to_text(WORDS) == "Hello there. This is a local test.\n\nAfter a pause, more words!"
    assert words_to_text(WORDS, keep_breaks=False) == "Hello there. This is a local test. After a pause, more words!"
    cjk = [{"text": "你", "start": 0, "end": 0.2}, {"text": "好", "start": 0.2, "end": 0.4, "join": True}]
    assert words_to_text(cjk) == "你好"


def test_cues_split_at_paragraph_gap_and_sentence():
    cues = build_cues(WORDS)
    assert [c["text"] for c in cues] == ["Hello there. This is a local test.", "After a pause,", "more words!"]
    assert cues[0]["start"] == 0.04 and cues[0]["end"] == 2.40


def test_cues_respect_max_length_and_duration():
    words = [{"text": f"word{i:02d}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(60)]
    cues = build_cues(words)
    assert len(cues) > 1
    assert all(len(c["text"]) <= 84 for c in cues)
    assert all(c["end"] - c["start"] <= 7.0 + 1e-9 for c in cues)
    assert " ".join(c["text"] for c in cues).split() == [w["text"] for w in words]


def test_srt_and_vtt_exact():
    cues = build_cues(WORDS)
    assert to_srt(cues) == EXPECTED_SRT
    vtt = to_vtt(cues)
    assert vtt.startswith("WEBVTT\n\n00:00:00.040 --> 00:00:02.400\nHello there.")
    assert "00:00:06.500 --> 00:00:07.250\nmore words!" in vtt
    assert to_srt([]) == "" and to_vtt([]) == "WEBVTT\n\n"


def test_timestamp_and_markdown():
    assert format_timestamp(3723.4567) == "01:02:03,457"
    assert format_timestamp(-1, ".") == "00:00:00.000"
    md = to_markdown(WORDS, title="Talk")
    assert md == "# Talk\n\nHello there. This is a local test.\n\nAfter a pause, more words!\n"


# =========================================================================== missing backend / invalid input
def _cfg(tmp_path: Path, **env) -> StudioConfig:
    base = {"PATH": "/usr/bin:/bin", "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out")}
    return StudioConfig.from_env({**base, **env})


def test_missing_backend_is_graceful(tmp_path, sample_audio):
    cfg = _cfg(tmp_path, LOCAL_STUDIO_TINYASR_BIN="off")
    assert cfg.tinyasr_bin is None
    res = transcribe_media(cfg, input_path=str(sample_audio))
    assert res["ok"] is False and res["error_type"] == "TinyASRNotInstalled"
    assert res["setup"]["steps"] and "LOCAL_STUDIO_TINYASR_BIN" in res["setup"]["env_vars"]
    status = studio_status_impl(cfg)
    assert status["backends"]["tinyasr"]["available"] is False
    assert status["ready_tools"]["transcribe_media"] is False


def test_backend_probe_reasons(tmp_path):
    not_exec = tmp_path / "tinyasr-cli"
    not_exec.write_text("x")
    st = tinyasr_backend(_cfg(tmp_path, LOCAL_STUDIO_TINYASR_BIN=str(not_exec)))
    assert not st["available"] and "not an executable" in st["reason"]
    not_exec.chmod(0o755)
    st = tinyasr_backend(_cfg(tmp_path, LOCAL_STUDIO_TINYASR_BIN=str(not_exec),
                              LOCAL_STUDIO_TINYASR_MODELS_DIR=str(tmp_path / "nope")))
    assert not st["available"] and "models dir not found" in st["reason"]
    (tmp_path / "m").mkdir()
    st = tinyasr_backend(_cfg(tmp_path, LOCAL_STUDIO_TINYASR_BIN=str(not_exec),
                              LOCAL_STUDIO_TINYASR_MODELS_DIR=str(tmp_path / "m")))
    assert not st["available"] and "no uncompressed *.tzf" in st["reason"]


def test_threads_env_validation(tmp_path):
    assert _cfg(tmp_path, LOCAL_STUDIO_TINYASR_THREADS="2").tinyasr_threads == 2
    with pytest.raises(StudioInputError):
        _cfg(tmp_path, LOCAL_STUDIO_TINYASR_THREADS="many")


# =========================================================================== fake CLI
FAKE_CLI = r'''#!{python}
import json, sys
a = sys.argv[1:]
opt, i = {{}}, 0
while i < len(a):
    if a[i] in ("--no-files", "--no-para"):
        opt[a[i]], i = True, i + 1
    else:
        opt[a[i]], i = a[i + 1], i + 2
log = {log!r}
open(log, "a").write(json.dumps(a) + "\n")
lang = opt.get("-l", "auto")
words = json.loads(open({words!r}).read())
if "--no-para" in a:
    words = [w for w in words if not w["text"].startswith("\n")]
res = {{"ok": True, "input": opt["-i"], "model": opt["-m"] + "/en-ru-uk.tzf",
        "language": "en" if lang == "auto" else lang, "language_auto": lang == "auto",
        "language_probability": 0.97 if lang == "auto" else 1.0, "paragraphs": "--no-para" not in a,
        "threads": int(opt.get("-t", 1)), "beam": 0, "audio_seconds": 6.0,
        "timing_ms": {{"audio_decode": 1.0, "lid": 2.0, "model_load": 3.0, "transcribe": 4.0, "total": 10.0}},
        "words": words}}
open(opt["--json"], "w").write(json.dumps(res))
'''


@pytest.fixture
def fake_backend(tmp_path: Path):
    models = tmp_path / "models"
    models.mkdir()
    for name in ("en-ru-uk.tzf", "silero_vad.onnx", "tinylid.bin", "tinypar.tpar"):
        (models / name).write_bytes(b"\0")
    words = tmp_path / "words.json"
    words.write_text(json.dumps(WORDS))
    log = tmp_path / "calls.log"
    cli = tmp_path / "bin" / "tinyasr-cli"
    cli.parent.mkdir()
    cli.write_text(FAKE_CLI.format(python=sys.executable, log=str(log), words=str(words)))
    cli.chmod(0o755)
    cfg = _cfg(tmp_path, LOCAL_STUDIO_TINYASR_BIN=str(cli), LOCAL_STUDIO_TINYASR_MODELS_DIR=str(models))
    return cfg, log


@requires_ffmpeg
def test_fake_cli_writes_all_formats(fake_backend, sample_audio):
    cfg, log = fake_backend
    st = tinyasr_backend(cfg)
    assert st["available"] and st["models"] == ["en-ru-uk"] and st["languages"] == ["en", "ru", "uk"]
    res = transcribe_media(cfg, input_path=str(sample_audio), output_name="talk", formats=["txt", "srt", "vtt", "md",
                                                                                            "json"], threads=2)
    assert res["ok"], res
    assert res["language"] == "en" and res["language_auto"] is True and res["language_probability"] == 0.97
    assert res["segment_count"] == 3 and res["word_count"] == 12 and res["threads"] == 2
    out = cfg.output_dir
    assert res["output_paths"] == {f: str(out / f"talk.{f}") for f in ("txt", "srt", "vtt", "md", "json")}
    assert (out / "talk.srt").read_text() == EXPECTED_SRT
    assert (out / "talk.txt").read_text() == "Hello there. This is a local test.\n\nAfter a pause, more words!\n"
    assert (out / "talk.vtt").read_text().startswith("WEBVTT\n\n")
    assert json.loads((out / "talk.json").read_text())["words"][0]["text"] == "Hello"
    assert not list(out.glob("*.tmp*")), "temporary files must be cleaned up"
    args = json.loads(log.read_text().splitlines()[-1])
    assert args[args.index("-l") + 1] == "auto" and args[args.index("-t") + 1] == "2"
    assert Path(args[args.index("-i") + 1]).suffix == ".wav"  # audio was extracted first


@requires_ffmpeg
def test_fake_cli_video_input_language_and_no_paragraphs(fake_backend, sample_video):
    cfg, log = fake_backend
    res = transcribe_media(cfg, input_path=str(sample_video), language="ES", paragraphs=False)
    assert res["ok"] and res["language"] == "ES" and res["language_auto"] is False
    assert set(res["output_paths"]) == {"txt", "srt", "vtt"} and "md skipped" in res["notes"][0]
    assert "\n" not in res["text"]
    assert "--no-para" in json.loads(log.read_text().splitlines()[-1])


@requires_ffmpeg
def test_invalid_inputs(fake_backend, sample_audio, media_dir):
    cfg, _ = fake_backend
    with pytest.raises(StudioInputError, match="not found"):
        transcribe_media(cfg, input_path="/definitely/missing.wav")
    with pytest.raises(StudioInputError, match="language"):
        transcribe_media(cfg, input_path=str(sample_audio), language="english please")
    with pytest.raises(StudioInputError, match="unknown output format"):
        transcribe_media(cfg, input_path=str(sample_audio), formats=["docx"])
    with pytest.raises(StudioInputError, match="threads"):
        transcribe_media(cfg, input_path=str(sample_audio), threads=0)
    with pytest.raises(StudioInputError, match="traversal"):
        transcribe_media(cfg, input_path=str(sample_audio), output_name="../escape")
    silent_video = media_dir / "noaudio.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5", "-t", "1",
                    "-pix_fmt", "yuv420p", str(silent_video)], check=True, timeout=60)
    with pytest.raises(StudioInputError, match="no audio stream"):
        transcribe_media(cfg, input_path=str(silent_video))
    junk = media_dir / "junk.wav"
    junk.write_bytes(b"not audio at all")
    with pytest.raises((MediaError, StudioInputError)):
        transcribe_media(cfg, input_path=str(junk))


# =========================================================================== MCP protocol
@asynccontextmanager
async def session(out_dir: Path, **extra_env):
    env = {**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(out_dir), "PYTHONUNBUFFERED": "1", **extra_env}
    params = StdioServerParameters(command=sys.executable, args=["-m", "local_studio_mcp"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            yield s


def payload(result) -> dict:
    assert not result.isError, result.content
    sc = getattr(result, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


@requires_ffmpeg
async def test_mcp_tool_and_prompt_registered_and_graceful(tmp_path, sample_audio):
    async with session(tmp_path, LOCAL_STUDIO_TINYASR_BIN="off") as s:
        tools = {t.name: t for t in (await s.list_tools()).tools}
        assert "transcribe_media" in tools
        schema = tools["transcribe_media"].inputSchema
        assert schema["required"] == ["input_path"]
        assert {"input_path", "language", "formats", "output_name", "paragraphs", "threads"} <= set(schema["properties"])

        prompts = {p.name: p for p in (await s.list_prompts()).prompts}
        assert "transcribe" in prompts
        assert any(a.name == "input_path" and a.required for a in prompts["transcribe"].arguments)
        r = await s.get_prompt("transcribe", {"input_path": "/talk.mp4", "language": "en", "formats": "srt,vtt"})
        text = r.messages[0].content.text
        assert "transcribe_media" in text and "/talk.mp4" in text and "'formats': ['srt', 'vtt']" in text

        res = payload(await s.call_tool("transcribe_media", {"input_path": str(sample_audio)}))
        assert res["ok"] is False and res["error_type"] == "TinyASRNotInstalled" and res["setup"]["steps"]
        bad = payload(await s.call_tool("transcribe_media", {"input_path": "/definitely/missing.wav"}))
        assert bad["ok"] is False and bad["error_type"] == "InvalidInput"

        status = payload(await s.call_tool("studio_status", {}))
        assert status["ok"] and status["backends"]["tinyasr"]["available"] is False
        assert status["ready_tools"]["transcribe_media"] is False and "/transcribe" in status["prompts"]


# =========================================================================== real backend (optional)
def _real_cfg() -> StudioConfig | None:
    cfg = StudioConfig.from_env()
    return cfg if tinyasr_backend(cfg)["available"] else None


real_tinyasr = pytest.mark.skipif(_real_cfg() is None,
                                  reason="TinyASR not configured (LOCAL_STUDIO_TINYASR_BIN / _MODELS_DIR)")


@requires_ffmpeg
@real_tinyasr
@pytest.mark.tinyasr
async def test_real_tinyasr_over_mcp(tmp_path, sample_audio):
    """Real backend through the stdio server. Speech: LOCAL_STUDIO_TINYASR_TEST_AUDIO (an English recording) when
    set; otherwise only a tone, which must transcribe cleanly to (almost) nothing without errors."""
    speech = os.environ.get("LOCAL_STUDIO_TINYASR_TEST_AUDIO")
    src = speech if speech and Path(speech).is_file() else str(sample_audio)
    args = {"input_path": src, "output_name": "real", "formats": ["txt", "srt", "vtt", "md", "json"]}
    if speech:
        args["language"] = "auto"
    async with session(tmp_path) as s:
        status = payload(await s.call_tool("studio_status", {}))
        assert status["ready_tools"]["transcribe_media"] is True
        res = payload(await s.call_tool("transcribe_media", args))
    assert res["ok"], res
    for f, p in res["output_paths"].items():
        assert Path(p).is_file(), f
    assert res["timing"]["transcribe_sec"] >= 0 and res["audio_duration_sec"] > 0
    if speech:
        assert res["language"] == "en" and res["word_count"] >= 10 and res["segment_count"] >= 1
        srt = Path(res["output_paths"]["srt"]).read_text()
        assert srt.startswith("1\n00:") and " --> " in srt
