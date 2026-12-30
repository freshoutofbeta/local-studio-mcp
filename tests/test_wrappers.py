from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from local_studio_mcp import server
from local_studio_mcp.config import StudioConfig, StudioInputError
from local_studio_mcp.pr_demo import render_pr_demo
from local_studio_mcp.sleep_story import render_sleep_story, summarize_spec
from local_studio_mcp.tts import KNOWN_VOICES, kokoro_backend, synthesize_tts

from .conftest import requires_ffmpeg

ENV_CFG = StudioConfig.from_env()
needs_sleep = pytest.mark.skipif(not (ENV_CFG.sleep_story_dir and (ENV_CFG.sleep_story_dir / "episodes").is_dir()),
                                 reason="Sleep Story Studio not present")
needs_pr_demo = pytest.mark.skipif(
    not (ENV_CFG.pr_demo_dir and (ENV_CFG.pr_demo_dir / "examples/sample_dashboard/demo_spec.json").is_file()),
    reason="PR Demo Studio not present")
needs_kokoro = pytest.mark.skipif(not kokoro_backend(ENV_CFG)["importable"], reason="Kokoro not installed")


# ------------------------------------------------------------------ fake sleep studio (portable)
@pytest.fixture
def fake_sleep_studio(tmp_path: Path) -> Path:
    """A minimal stand-in package exposing the same probe surface as sleep_studio."""
    root = tmp_path / "fake-sleep-studio"
    pkg = root / "sleep_studio"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "9.9.9"\n')
    (pkg / "ambient.py").write_text('PRESET_DESCRIPTIONS = {"canal_night": "water", "alpine_wind": "wind"}\n')
    (pkg / "tts.py").write_text('KNOWN_VOICES = {"bm_george": "warm"}\ndef cached_voices():\n    return ["bm_george"]\n')
    (pkg / "__main__.py").write_text("import sys\nprint('Fake Studio info', ' '.join(sys.argv[1:]))\n")
    eps = root / "episodes"
    eps.mkdir()
    (eps / "test_ep.json").write_text(json.dumps({
        "id": "test_ep", "title": "Falling Asleep in a Test Suite",
        "narrator": {"voice": "bm_george", "speed": 0.84}, "ambient": {"preset": "canal_night"},
        "chapters": [{"title": "One", "segments": ["a b c d", {"text": "e f g"}]},
                     {"title": "Two", "segments": ["h i"]}],
        "conclusion": ["goodnight now"]}))
    (eps / "md_ep.md").write_text(textwrap.dedent("""\
        ---
        id: md_ep
        voice: bf_emma
        ambient_preset: alpine_wind
        ---
        # Markdown Episode

        ## First
        Some words here.

        ## Second
        More words.
        """))
    return root


def _cfg_with(tmp_path: Path, **env) -> StudioConfig:
    base = {"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out"), "KOKORO_PYTHON": sys.executable}
    return StudioConfig.from_env({**base, **env})


def test_sleep_dry_run_fake_studio(tmp_path, fake_sleep_studio):
    cfg = _cfg_with(tmp_path, SLEEP_STORY_STUDIO_DIR=str(fake_sleep_studio))
    r = render_sleep_story(cfg, spec="test_ep", voice="bm_george", ambient="alpine_wind", duration=120)
    assert r["ok"] and r["dry_run"] is True
    assert r["spec"]["title"] == "Falling Asleep in a Test Suite"
    assert r["spec"]["chapter_count"] == 2 and r["spec"]["word_count"] == 11
    cmd = r["command"]
    assert cmd[1:4] == ["-m", "sleep_studio", "render"]
    for flag in ("--preview", "--offline", "--out"):
        assert flag in cmd
    assert cmd[cmd.index("--voice") + 1] == "bm_george" and cmd[cmd.index("--duration") + 1] == "120"
    assert r["expected_outputs"]["video"].endswith("test_ep_preview/test_ep_preview.mp4")
    assert r["backend"]["version"] == "9.9.9" and "canal_night" in r["backend"]["ambient_presets"]
    assert any("Fake Studio info" in ln for ln in r["studio_info"])
    assert not (cfg.output_dir / "sleep-story").exists()  # dry run renders nothing


def test_sleep_dry_run_lists_specs_without_spec(tmp_path, fake_sleep_studio):
    cfg = _cfg_with(tmp_path, SLEEP_STORY_STUDIO_DIR=str(fake_sleep_studio))
    r = render_sleep_story(cfg)
    assert r["ok"] and len(r["available_specs"]) == 2


def test_sleep_full_mode_command(tmp_path, fake_sleep_studio):
    cfg = _cfg_with(tmp_path, SLEEP_STORY_STUDIO_DIR=str(fake_sleep_studio))
    r = render_sleep_story(cfg, spec=str(fake_sleep_studio / "episodes" / "md_ep.md"), preview=False, offline=False)
    assert "--preview" not in r["command"] and "--offline" not in r["command"]
    assert r["mode"] == "full" and r["spec"]["chapters"] == ["First", "Second"]
    assert r["spec"]["voice"] == "bf_emma"


def test_sleep_validation(tmp_path, fake_sleep_studio):
    cfg = _cfg_with(tmp_path, SLEEP_STORY_STUDIO_DIR=str(fake_sleep_studio))
    with pytest.raises(StudioInputError, match="voice"):
        render_sleep_story(cfg, spec="test_ep", voice="xx_nobody")
    with pytest.raises(StudioInputError, match="ambient"):
        render_sleep_story(cfg, spec="test_ep", ambient="volcano")
    with pytest.raises(StudioInputError, match="duration"):
        render_sleep_story(cfg, spec="test_ep", duration=5)
    with pytest.raises(StudioInputError, match="opening clip"):
        render_sleep_story(cfg, spec="test_ep", opening_clip=str(tmp_path / "nope.mp4"))
    with pytest.raises(StudioInputError, match="not found"):
        render_sleep_story(cfg, spec="no_such_episode")


def test_sleep_unavailable_is_structured(tmp_path):
    r = render_sleep_story(_cfg_with(tmp_path, SLEEP_STORY_STUDIO_DIR=""), spec="x")
    assert r["ok"] is False and r["error_type"] == "BackendUnavailable" and "setup" in r


@needs_sleep
def test_sleep_dry_run_real_studio(tmp_path):
    cfg = StudioConfig.from_env({**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out")})
    spec = sorted((cfg.sleep_story_dir / "episodes").glob("*.json"))[0]
    r = render_sleep_story(cfg, spec=str(spec))
    assert r["ok"], r.get("error")
    assert r["backend"]["available"] and r["backend"]["ambient_presets"]
    assert r["spec"]["chapter_count"] > 0 and r["spec"]["word_count"] > 100
    assert r["studio_info"] and r["studio_info"][0].startswith("Sleep Story Studio")
    assert not any("GEMINI_API_KEY" in ln for ln in r["studio_info"])
    assert r["expected_outputs"]["video"].startswith(str(cfg.output_dir))


def test_summarize_spec_json(fake_sleep_studio):
    s = summarize_spec(fake_sleep_studio / "episodes" / "test_ep.json")
    assert s["id"] == "test_ep" and s["ambient_preset"] == "canal_night" and s["speed"] == 0.84


# ------------------------------------------------------------------ PR demo
@needs_pr_demo
def test_pr_demo_dry_run_spec(tmp_path):
    cfg = StudioConfig.from_env({**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out")})
    spec = cfg.pr_demo_dir / "examples/sample_dashboard/demo_spec.json"
    r = render_pr_demo(cfg, spec=str(spec), voice="bm_george")
    assert r["ok"], r.get("error")
    kinds = [s["kind"] for s in r["scenes"]]
    assert kinds[0] == "title" and kinds[-1] == "outro" and "before" in kinds and "after" in kinds
    assert all(s["narration"] for s in r["scenes"])
    assert 15.0 <= r["estimated_duration_sec"] <= 30.0
    cmd = r["command"]
    assert cmd[1:4] == ["-m", "pr_demo_studio", "demo"] and cmd[cmd.index("--spec") + 1] == str(spec)
    assert r["expected_outputs"]["video"].endswith(".mp4")
    assert not Path(r["expected_outputs"]["video"]).exists()


@needs_pr_demo
def test_pr_demo_dry_run_diff_only(tmp_path):
    cfg = StudioConfig.from_env({**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out")})
    diff = cfg.pr_demo_dir / "examples/sample_dashboard/sample.diff"
    r = render_pr_demo(cfg, diff=str(diff), title="Speed up dashboard", pr_number=7, no_tts=True,
                       output_name="demos/pr7")
    assert r["ok"] and r["mode"] == "diff" and r["diff_summary"]["file_count"] > 0
    assert "--no-tts" in r["command"] and r["command"][r["command"].index("--pr-number") + 1] == "7"
    assert r["expected_outputs"]["video"] == str((cfg.output_dir / "demos" / "pr7.mp4").resolve())


def test_pr_demo_validation(tmp_path):
    cfg = _cfg_with(tmp_path, PR_DEMO_STUDIO_DIR=str(tmp_path))
    with pytest.raises(StudioInputError, match="at least one"):
        render_pr_demo(cfg)
    with pytest.raises(StudioInputError, match="mode"):
        render_pr_demo(cfg, diff="x.diff", mode="sideways")
    with pytest.raises(StudioInputError, match="git range"):
        render_pr_demo(cfg, git_range="main..x; rm -rf /")
    with pytest.raises(StudioInputError, match="not found"):
        render_pr_demo(cfg, diff=str(tmp_path / "missing.diff"))


def test_pr_demo_unavailable_is_structured(tmp_path):
    r = render_pr_demo(_cfg_with(tmp_path, PR_DEMO_STUDIO_DIR=""), diff="x.diff")
    assert r["ok"] is False and r["error_type"] == "BackendUnavailable"


# ------------------------------------------------------------------ TTS
def test_tts_missing_backend_graceful(tmp_path):
    # the test venv's own interpreter has no kokoro installed
    cfg = _cfg_with(tmp_path, KOKORO_PYTHON=sys.executable)
    if kokoro_backend(cfg)["importable"]:
        pytest.skip("kokoro is importable in the test interpreter")
    r = synthesize_tts(cfg, text="Hello there.")
    assert r["ok"] is False and r["error_type"] == "KokoroNotInstalled"
    assert r["setup"]["pip"] == "pip install kokoro soundfile"
    assert any("KOKORO_PYTHON" in s for s in r["setup"]["steps"])
    assert not list((cfg.output_dir).glob("*")) if cfg.output_dir.exists() else True


def test_tts_no_python_configured(tmp_path):
    r = synthesize_tts(_cfg_with(tmp_path, KOKORO_PYTHON=""), text="Hi")
    assert r["ok"] is False and r["error_type"] == "KokoroNotInstalled" and "not set" in r["error"]


def test_tts_nonexistent_python(tmp_path):
    r = synthesize_tts(_cfg_with(tmp_path, KOKORO_PYTHON=str(tmp_path / "bin/python")), text="Hi")
    assert r["ok"] is False and "does not exist" in r["error"]


@pytest.mark.parametrize("kwargs,match", [
    ({"text": ""}, "text"), ({"text": "hi", "voice": "zz_robot"}, "voice"), ({"text": "hi", "speed": 3}, "speed"),
    ({"text": "hi", "speed": 0.1}, "speed"), ({"text": "hi", "output_format": "flac"}, "output_format"),
    ({"text": "a " * 3000}, "cap"), ({"text": "x" * 20001}, "limit"),
])
def test_tts_validation(tmp_path, kwargs, match):
    with pytest.raises(StudioInputError, match=match):
        synthesize_tts(_cfg_with(tmp_path), **kwargs)


def test_known_voices():
    assert set(KNOWN_VOICES) == {"bm_george", "bf_emma", "am_michael", "am_fenrir", "am_puck", "af_bella",
                                 "af_heart"}


@pytest.mark.kokoro
@needs_kokoro
@requires_ffmpeg
def test_tts_real_kokoro_warm_mp3(tmp_path):
    cfg = StudioConfig.from_env({**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out")})
    r = synthesize_tts(cfg, text="The rain eased, and the lantern light settled on the water.", voice="bm_george",
                       warm_master=True, output_format="mp3", output_name="narration")
    assert r["ok"], r
    v = r["verification"]
    assert v["ffprobe"]["audio_codec"] == "mp3" and v["ffprobe"]["sample_rate"] == 48000
    assert 2.0 < r["duration_sec"] < 10.0 and not v["levels"]["is_silent"]
    assert sorted(p.name for p in cfg.output_dir.iterdir()) == ["narration.mp3"]  # temp files cleaned


# ------------------------------------------------------------------ studio_status
def test_studio_status_structure(cfg):
    r = server.studio_status_impl(cfg)
    assert r["ok"] and r["server"]["name"] == "local-studio-mcp" and r["server"]["version"] == "0.1.0"
    assert set(r["backends"]) == {"ffmpeg", "ffprobe", "ambient_synth", "kokoro_tts", "gemini_slice",
                                  "sleep_story_studio", "pr_demo_studio", "tinyasr"}
    assert set(r["ready_tools"]) == set(server.TOOL_NAMES)
    assert r["tools"] == server.TOOL_NAMES and len(r["prompts"]) == 7
    assert set(r["ambient"]["presets"]) >= {"rain_carriage", "midnight_train"}
    assert r["config"]["output_dir_writable"] is True
    assert r["backends"]["ambient_synth"]["available"] is True
    json.dumps(r)  # fully JSON-serialisable


def test_studio_status_with_everything_disabled(tmp_path):
    cfg = _cfg_with(tmp_path, SLEEP_STORY_STUDIO_DIR="", PR_DEMO_STUDIO_DIR="", GEMINI_SLICE_PATH="",
                    KOKORO_PYTHON="", LOCAL_STUDIO_TINYASR_BIN="")
    r = server.studio_status_impl(cfg)
    assert r["ok"]
    assert r["ready_tools"]["transcribe_media"] is False and r["backends"]["tinyasr"]["available"] is False
    assert r["ready_tools"]["render_sleep_story"] is False and r["ready_tools"]["render_pr_demo"] is False
    assert r["ready_tools"]["synthesize_tts"] is False
    assert r["backends"]["gemini_slice"]["available"] is False


async def test_server_wraps_errors_as_dicts(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_STUDIO_OUTPUT_DIR", str(tmp_path))
    r = await server.generate_ambient(preset="nope", duration_sec=2)
    assert r == {"ok": False, "tool": "generate_ambient", "error_type": "InvalidInput",
                 "error": r["error"]} and "unknown preset" in r["error"]

    def boom(cfg, **kw):
        raise RuntimeError("kaboom")
    r = await server._run("x", boom)
    assert r["ok"] is False and r["error_type"] == "RuntimeError" and r["error"] == "kaboom"
