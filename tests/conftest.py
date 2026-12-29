"""Shared fixtures: isolated output dirs and tiny synthetic media made with FFmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from local_studio_mcp.config import StudioConfig

requires_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                     reason="ffmpeg/ffprobe not installed")


@pytest.fixture
def cfg(tmp_path: Path) -> StudioConfig:
    """Config with an isolated output dir; optional backends come from the environment (none by default)."""
    c = StudioConfig.from_env({**os.environ, "LOCAL_STUDIO_OUTPUT_DIR": str(tmp_path / "out")})
    c.ensure_output_dir()
    return c


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-v", "error", *args], check=True, timeout=120)


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def sample_video(media_dir: Path) -> Path:
    """8 s 320x240 H.264 + AAC test pattern with a keyframe every second."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out = media_dir / "sample.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=25", "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000",
            "-t", "8", "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out))
    assert out.stat().st_size > 0
    return out


@pytest.fixture(scope="session")
def sample_audio(media_dir: Path) -> Path:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out = media_dir / "tone.mp3"
    _ffmpeg("-f", "lavfi", "-i", "sine=f=330:sample_rate=44100", "-t", "6", "-c:a", "libmp3lame", "-b:a", "128k",
            str(out))
    return out


@pytest.fixture(scope="session")
def sample_csv(media_dir: Path) -> Path:
    out = media_dir / "table.csv"
    out.write_text("id,name,score\n" + "".join(f"{i},row{i},{i * 3}\n" for i in range(1, 51)))
    return out
