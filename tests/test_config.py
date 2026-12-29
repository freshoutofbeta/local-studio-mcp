from __future__ import annotations

import sys
from pathlib import Path

import pytest

from local_studio_mcp import config as config_mod
from local_studio_mcp.config import (StudioConfig, StudioInputError, resolve_input_file, resolve_output_path,
                                     sanitize_filename, validate_duration)


def test_env_overrides(tmp_path: Path):
    story, demo = tmp_path / "story", tmp_path / "demo"
    story.mkdir()
    demo.mkdir()
    gs = tmp_path / "gemini_slice.py"
    gs.write_text("# stub\n")
    cfg = StudioConfig.from_env({
        "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "o"),
        "SLEEP_STORY_STUDIO_DIR": str(story),
        "PR_DEMO_STUDIO_DIR": str(demo),
        "GEMINI_SLICE_PATH": str(gs),
        "GEMINI_SLICE_PYTHON": "/usr/bin/python3",
        "KOKORO_PYTHON": "/opt/kokoro/bin/python",
        "LOCAL_STUDIO_MAX_DURATION_SEC": "120",
    })
    assert cfg.output_dir == (tmp_path / "o").resolve()
    assert cfg.sleep_story_dir == story and cfg.pr_demo_dir == demo
    assert cfg.gemini_slice_path == gs
    assert cfg.gemini_slice_python == "/usr/bin/python3"
    assert cfg.kokoro_python == "/opt/kokoro/bin/python"
    assert cfg.max_duration_sec == 120.0
    d = cfg.to_dict()
    assert d["output_dir"] == str((tmp_path / "o").resolve()) and isinstance(d["max_duration_sec"], float)


def test_explicitly_disabled_backends(tmp_path: Path):
    cfg = StudioConfig.from_env({"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path), "SLEEP_STORY_STUDIO_DIR": "",
                                 "PR_DEMO_STUDIO_DIR": "none", "GEMINI_SLICE_PATH": "off", "KOKORO_PYTHON": ""})
    assert cfg.sleep_story_dir is None and cfg.pr_demo_dir is None
    assert cfg.gemini_slice_path is None and cfg.kokoro_python is None


def test_defaults_without_optional_backends(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config_mod, "_module_importable", lambda name: False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    cfg = StudioConfig.from_env({"PATH": str(tmp_path / "empty-bin")})
    assert cfg.output_dir == (tmp_path / "local-studio-output").resolve()
    assert cfg.sleep_story_dir is None and cfg.pr_demo_dir is None and cfg.gemini_slice_path is None
    assert cfg.gemini_slice_python == sys.executable
    assert cfg.kokoro_python is None
    assert cfg.max_duration_sec == 600.0


def test_kokoro_falls_back_to_current_interpreter(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config_mod, "_module_importable", lambda name: name == "kokoro")
    assert StudioConfig.from_env({"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path)}).kokoro_python == sys.executable


def test_no_hardcoded_internal_paths():
    """Regression: optional backends must never be auto-detected from fixed machine-specific locations."""
    src = Path(config_mod.__file__).read_text()
    for needle in ("/work" + "space", "/ho" + "me/", "kokoro" + "-venv", "gemini-slice" + "-venv"):
        assert needle not in src
    assert not [n for n in dir(config_mod) if n.startswith("DEFAULT_") and n.endswith(("_DIR", "_PATH", "_PYTHON"))]


def test_unset_env_does_not_enable_dir_backends(tmp_path: Path, monkeypatch):
    """Even if a directory exists in the cwd, nothing is picked up without the env variable."""
    (tmp_path / ("sleep-story" + "-studio")).mkdir()
    (tmp_path / "pr-demo-studio").mkdir()
    monkeypatch.chdir(tmp_path)
    cfg = StudioConfig.from_env({"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "o")})
    assert cfg.sleep_story_dir is None and cfg.pr_demo_dir is None


def test_gemini_slice_found_on_path(tmp_path: Path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gs = bindir / "gemini_slice.py"
    gs.write_text("# stub\n")
    gs.chmod(0o755)
    env = {"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "o"), "PATH": str(bindir)}
    assert StudioConfig.from_env(env).gemini_slice_path == gs
    assert StudioConfig.from_env({**env, "GEMINI_SLICE_PATH": "off"}).gemini_slice_path is None
    other = tmp_path / "other.py"
    assert StudioConfig.from_env({**env, "GEMINI_SLICE_PATH": str(other)}).gemini_slice_path == other


def test_empty_kokoro_env_disables_even_if_importable(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config_mod, "_module_importable", lambda name: True)
    assert StudioConfig.from_env({"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path), "KOKORO_PYTHON": "off"}).kokoro_python is None


def test_install_hints_do_not_reference_unpublished_repos(cfg):
    from local_studio_mcp.pr_demo import render_pr_demo
    from local_studio_mcp.sleep_story import render_sleep_story
    cfg.pr_demo_dir = None
    cfg.sleep_story_dir = None
    r = render_pr_demo(cfg, spec="x.json")
    assert r["error_type"] == "BackendUnavailable" and "github.com" not in r["setup"] and "unpublished" in r["setup"]
    r2 = render_sleep_story(cfg, spec="x")
    assert "github.com" not in str(r2) and "unpublished" in str(r2)


def test_unwritable_cwd_falls_back_to_tmp(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config_mod.os, "access", lambda p, mode: False)
    out = config_mod._default_output_dir()
    assert out.name == "local-studio-output" and str(out).startswith(config_mod.tempfile.gettempdir())


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "inf", "nan"])
def test_bad_max_duration_env(tmp_path: Path, bad: str):
    with pytest.raises(StudioInputError):
        StudioConfig.from_env({"LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path), "LOCAL_STUDIO_MAX_DURATION_SEC": bad})


# ------------------------------------------------------------------ resolve_output_path
@pytest.mark.parametrize("evil", ["../escape.wav", "a/../../b.wav", "..", "sub/../../../etc/passwd",
                                  "..\\..\\win.wav", "ok/..//x.wav"])
def test_path_traversal_rejected(tmp_path: Path, evil: str):
    with pytest.raises(StudioInputError, match="traversal"):
        resolve_output_path(tmp_path, evil, "default", "wav")


def test_absolute_outside_rejected(tmp_path: Path):
    with pytest.raises(StudioInputError, match="inside the output directory"):
        resolve_output_path(tmp_path / "out", "/etc/passwd", "default", "wav")
    with pytest.raises(StudioInputError):
        resolve_output_path(tmp_path / "out", str(tmp_path / "sibling.wav"), "default", "wav")


def test_absolute_inside_allowed(tmp_path: Path):
    root = tmp_path / "out"
    p = resolve_output_path(root, str(root / "nested" / "song.wav"), "default", "wav")
    assert p == (root / "nested" / "song.wav").resolve()
    assert p.parent.is_dir()


def test_absolute_output_dir_itself_rejected(tmp_path: Path):
    with pytest.raises(StudioInputError):
        resolve_output_path(tmp_path, str(tmp_path), "d", "wav")


def test_default_name_and_extension(tmp_path: Path):
    assert resolve_output_path(tmp_path, None, "ambient_rain", "wav").name == "ambient_rain.wav"
    assert resolve_output_path(tmp_path, "", "x", ".mp3").name == "x.mp3"
    assert resolve_output_path(tmp_path, "take.mp3", "x", "wav").name == "take.wav"   # media ext swapped
    assert resolve_output_path(tmp_path, "v1.2", "x", "wav").name == "v1.2.wav"       # unknown ext kept


def test_symlink_escape_rejected(tmp_path: Path):
    root = tmp_path / "out"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(StudioInputError, match="escapes"):
        resolve_output_path(root, "link/file.wav", "d", "wav")


def test_nul_byte_rejected(tmp_path: Path):
    with pytest.raises(StudioInputError):
        resolve_output_path(tmp_path, "a\x00b.wav", "d", "wav")


@pytest.mark.parametrize("raw,expected", [
    ("my song (final).wav", "my_song_final_.wav"),
    ("rain; rm -rf ~", "rain_rm_-rf"),
    (".hidden", "hidden"),
    ("$(whoami)`id`", "whoami_id"),
    ("café ☕ night", "caf_night"),
    ("   ", "fallback"),
    ("...", "fallback"),
])
def test_sanitize_filename(raw: str, expected: str):
    assert sanitize_filename(raw, default="fallback") == expected


def test_sanitize_length_cap():
    assert len(sanitize_filename("a" * 500)) == config_mod.MAX_FILENAME_LEN


def test_sanitized_output_stays_inside(tmp_path: Path):
    p = resolve_output_path(tmp_path, "weird name/<sub>/x|y?.wav", "d", "wav")
    assert p.is_relative_to(tmp_path.resolve())
    assert all(ch not in p.name for ch in "<>|? ")


# ------------------------------------------------------------------ durations
@pytest.mark.parametrize("val,expected", [(1, 1.0), ("30", 30.0), (600, 600.0), (12.5, 12.5)])
def test_validate_duration_ok(val, expected):
    assert validate_duration(val, 600) == expected


@pytest.mark.parametrize("val", [0, 0.5, -3, 601, 10_000, "abc", None, True, float("nan"), float("inf")])
def test_validate_duration_rejects(val):
    with pytest.raises(StudioInputError):
        validate_duration(val, 600)


def test_duration_cap_message_mentions_env():
    with pytest.raises(StudioInputError, match="LOCAL_STUDIO_MAX_DURATION_SEC"):
        validate_duration(61, 60)


def test_resolve_input_file(tmp_path: Path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    assert resolve_input_file(str(f)) == f.resolve()
    with pytest.raises(StudioInputError):
        resolve_input_file(str(tmp_path / "missing.mp4"))
    with pytest.raises(StudioInputError):
        resolve_input_file(str(tmp_path))
    with pytest.raises(StudioInputError):
        resolve_input_file("")
