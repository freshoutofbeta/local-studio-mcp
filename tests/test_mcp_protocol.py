"""End-to-end: spawn the real server over stdio and drive it with the official MCP client."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from local_studio_mcp.media import ffprobe_info, measure_audio_levels

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg

EXPECTED_TOOLS = {"studio_status", "generate_ambient", "synthesize_tts", "slice_media", "render_sleep_story",
                  "render_pr_demo", "transcribe_media"}
EXPECTED_PROMPTS = {"studio-status", "ambient", "tts", "slice", "sleep-story", "demo", "transcribe"}


@asynccontextmanager
async def session(out_dir: Path):
    env = {**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(out_dir), "PYTHONUNBUFFERED": "1"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "local_studio_mcp"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            init = await s.initialize()
            assert init.serverInfo.name == "local-studio-mcp"
            yield s


def payload(result) -> dict:
    assert not result.isError, result.content
    if getattr(result, "structuredContent", None):
        sc = result.structuredContent
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


async def test_lists_tools_and_prompts(tmp_path):
    async with session(tmp_path) as s:
        tools = {t.name: t for t in (await s.list_tools()).tools}
        assert set(tools) == EXPECTED_TOOLS
        props = tools["generate_ambient"].inputSchema["properties"]
        assert {"preset", "layers", "duration_sec", "seed", "output_format", "target_rms_dbfs"} <= set(props)
        assert "input_path" in tools["slice_media"].inputSchema["required"]
        assert all(t.description for t in tools.values())

        prompts = {p.name: p for p in (await s.list_prompts()).prompts}
        assert set(prompts) == EXPECTED_PROMPTS
        assert any(a.name == "text" and a.required for a in prompts["tts"].arguments)


async def test_get_prompts(tmp_path):
    async with session(tmp_path) as s:
        r = await s.get_prompt("ambient", {"preset": "canal_night", "duration_sec": "30", "layers": "drone"})
        text = r.messages[0].content.text
        assert r.messages[0].role == "user"
        assert "generate_ambient" in text and "canal_night" in text and "'layers': ['drone']" in text

        r = await s.get_prompt("tts", {"text": "Goodnight, little lighthouse."})
        assert "Goodnight, little lighthouse." in r.messages[0].content.text

        r = await s.get_prompt("studio-status")
        assert "studio_status" in r.messages[0].content.text

        for name, args in (("slice", {"input_path": "/x.mp4"}), ("sleep-story", {}), ("demo", {"diff": "a.diff"})):
            r = await s.get_prompt(name, args)
            assert "dry_run=true" in r.messages[0].content.text or "slice_media" in r.messages[0].content.text


async def test_call_studio_status(tmp_path):
    async with session(tmp_path) as s:
        data = payload(await s.call_tool("studio_status", {}))
        assert data["ok"] and data["server"]["version"] == "0.1.0"
        assert data["config"]["output_dir"] == str(tmp_path.resolve())
        assert data["backends"]["ambient_synth"]["available"] is True
        assert set(data["tools"]) == EXPECTED_TOOLS


async def test_call_generate_ambient_real_file(tmp_path):
    async with session(tmp_path) as s:
        data = payload(await s.call_tool("generate_ambient", {"preset": "rain_carriage", "duration_sec": 3,
                                                              "seed": 11, "output_name": "mcp_rain"}))
    assert data["ok"], data
    out = Path(data["output_path"])
    assert out == (tmp_path / "mcp_rain.wav").resolve() and out.is_file()
    probe = ffprobe_info(out)
    assert probe["channels"] == 2 and abs(probe["duration_sec"] - 3.0) < 0.01
    assert not measure_audio_levels(out)["is_silent"]


async def test_call_generate_ambient_mp3_custom_layers(tmp_path):
    async with session(tmp_path) as s:
        data = payload(await s.call_tool("generate_ambient", {"layers": ["canal", "drone"], "duration_sec": 2,
                                                              "output_format": "mp3"}))
    assert data["ok"] and data["output_format"] == "mp3"
    assert ffprobe_info(data["output_path"])["audio_codec"] == "mp3"


async def test_call_slice_media_real_files(tmp_path, sample_video):
    async with session(tmp_path) as s:
        seg = payload(await s.call_tool("slice_media", {"input_path": str(sample_video), "start": "00:00:01",
                                                        "end": "00:00:03", "backend": "ffmpeg", "reencode": True}))
        frames = payload(await s.call_tool("slice_media", {"input_path": str(sample_video), "mode": "keyframes",
                                                           "max_frames": 3}))
    assert seg["ok"] and Path(seg["output_path"]).is_file()
    assert ffprobe_info(seg["output_path"])["duration_sec"] == pytest.approx(2.0, abs=0.12)
    assert frames["ok"] and frames["frame_count"] == 3
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in frames["output_paths"])


async def test_errors_do_not_crash_server(tmp_path):
    async with session(tmp_path) as s:
        bad = payload(await s.call_tool("generate_ambient", {"preset": "nope", "duration_sec": 2}))
        assert bad["ok"] is False and bad["error_type"] == "InvalidInput"
        bad = payload(await s.call_tool("slice_media", {"input_path": "/definitely/missing.mp4"}))
        assert bad["ok"] is False and "not found" in bad["error"]
        bad = payload(await s.call_tool("generate_ambient", {"duration_sec": 5, "output_name": "../../escape"}))
        assert bad["ok"] is False and "traversal" in bad["error"]
        # the same session still works afterwards
        ok = payload(await s.call_tool("studio_status", {}))
        assert ok["ok"] is True
