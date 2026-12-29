from __future__ import annotations

from pathlib import Path

import pytest

from local_studio_mcp.config import StudioConfig, StudioInputError
from local_studio_mcp.media import ffprobe_info, measure_audio_levels
from local_studio_mcp.slicer import gemini_slice_available, parse_timecode, slice_media

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


@pytest.mark.parametrize("raw,expected", [
    ("00:01:30", 90.0), ("1:30", 90.0), ("90", 90.0), (90, 90.0), (2.5, 2.5), ("01:02:03.250", 3723.25),
    ("0:05", 5.0), ("12.75", 12.75),
])
def test_parse_timecode(raw, expected):
    assert parse_timecode(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["abc", "1:2:3:4", "-5", -1, "1:75", "1:61:00", "", True])
def test_parse_timecode_rejects(raw):
    with pytest.raises(StudioInputError):
        parse_timecode(raw)


def test_ffmpeg_segment_stream_copy(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), start="00:00:02", end="5", backend="ffmpeg")
    assert r["ok"] and r["backend"] == "ffmpeg" and r["mode"] == "segment"
    out = Path(r["output_path"])
    assert out.is_file() and out.is_relative_to(cfg.output_dir)
    info = ffprobe_info(out)
    assert info["video_codec"] == "h264" and info["audio_codec"] == "aac"
    assert 2.9 <= info["duration_sec"] <= 4.2  # stream copy snaps to keyframes (1 s GOP)
    assert r["size"]["output_bytes"] < r["size"]["input_bytes"] and r["size"]["byte_savings_pct"] > 0
    assert r["ffprobe"]["width"] == 320


def test_ffmpeg_segment_reencode_is_frame_accurate(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), start="1.5", end="4.0", reencode=True, backend="ffmpeg",
                    output_name="clips/exact")
    assert r["ok"] and r["reencode"] is True
    assert Path(r["output_path"]).name == "exact.mp4"
    assert r["actual_duration_sec"] == pytest.approx(2.5, abs=0.12)


def test_audio_segment_mp3(cfg, sample_audio):
    r = slice_media(cfg, input_path=str(sample_audio), start="1", end="3", backend="ffmpeg", reencode=True)
    assert r["ok"]
    info = ffprobe_info(r["output_path"])
    assert info["audio_codec"] == "mp3" and info["video_codec"] is None
    assert info["duration_sec"] == pytest.approx(2.0, abs=0.15)
    assert not measure_audio_levels(r["output_path"])["is_silent"]


def test_end_defaults_to_media_end(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), start=6, backend="ffmpeg", reencode=True)
    assert r["end_sec"] == pytest.approx(8.0, abs=0.1)
    assert r["actual_duration_sec"] == pytest.approx(2.0, abs=0.15)


@pytest.mark.parametrize("kwargs,match", [
    ({"start": 5, "end": 2}, "after start"),
    ({"start": 30}, "past the end"),
    ({"mode": "explode"}, "mode"),
    ({"backend": "cloud"}, "backend"),
    ({"output_name": "../../etc/x"}, "traversal"),
])
def test_segment_validation(cfg, sample_video, kwargs, match):
    with pytest.raises(StudioInputError, match=match):
        slice_media(cfg, input_path=str(sample_video), **{"backend": "ffmpeg", **kwargs})


def test_missing_input(cfg, tmp_path):
    with pytest.raises(StudioInputError, match="not found"):
        slice_media(cfg, input_path=str(tmp_path / "missing.mp4"))


def test_keyframes_interval_png(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), mode="keyframes")
    assert r["ok"] and r["frame_count"] == 6 and r["strategy"] == "interval"
    for f in r["frames"]:
        p = Path(f["path"])
        assert p.is_file() and p.suffix == ".png" and p.stat().st_size > 0
        assert (f["width"], f["height"]) == (320, 240)
    ts = [f["timestamp_sec"] for f in r["frames"]]
    assert ts == sorted(ts) and 0 < ts[0] < ts[-1] < 8


def test_keyframes_true_keyframes_jpg(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), mode="keyframes", strategy="keyframes", max_frames=4,
                    image_format="jpg")
    assert r["strategy"] == "keyframes" and r["frame_count"] == 4
    assert all(Path(p).suffix == ".jpg" for p in r["output_paths"])
    assert all(float(f["timestamp_sec"]).is_integer() for f in r["frames"])  # GOP = 1 s


def test_keyframes_explicit_timestamps(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), mode="keyframes", timestamps=["00:01", "3.5", "0:07"],
                    output_name="stills")
    assert r["strategy"] == "timestamps"
    assert [f["timestamp_sec"] for f in r["frames"]] == [1.0, 3.5, 7.0]
    assert Path(r["output_dir"]).name == "stills"


def test_keyframes_validation(cfg, sample_video, sample_audio):
    with pytest.raises(StudioInputError, match="video stream"):
        slice_media(cfg, input_path=str(sample_audio), mode="keyframes")
    with pytest.raises(StudioInputError):
        slice_media(cfg, input_path=str(sample_video), mode="keyframes", max_frames=0)
    with pytest.raises(StudioInputError):
        slice_media(cfg, input_path=str(sample_video), mode="keyframes", image_format="gif")
    with pytest.raises(StudioInputError, match="past the end"):
        slice_media(cfg, input_path=str(sample_video), mode="keyframes", timestamps=["99"])


def test_document_csv_fallback_without_gemini_slice(cfg, sample_csv):
    cfg.gemini_slice_path = None
    r = slice_media(cfg, input_path=str(sample_csv), mode="document", rows="5-7")
    assert r["ok"] and r["backend"] == "python-csv" and r["gemini_slice_available"] is False
    lines = Path(r["output_path"]).read_text().splitlines()
    assert lines == ["id,name,score", "4,row4,12", "5,row5,15", "6,row6,18"]


def test_document_validation(cfg, sample_csv, tmp_path):
    cfg.gemini_slice_path = None
    with pytest.raises(StudioInputError, match="rows"):
        slice_media(cfg, input_path=str(sample_csv), mode="document")
    with pytest.raises(StudioInputError, match="invalid range"):
        slice_media(cfg, input_path=str(sample_csv), mode="document", rows="1;rm")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    with pytest.raises(StudioInputError, match="gemini_slice"):
        slice_media(cfg, input_path=str(pdf), mode="document", pages="1")
    with pytest.raises(StudioInputError, match="pages"):
        slice_media(cfg, input_path=str(pdf), mode="document")


def test_forced_gemini_backend_unavailable(cfg, sample_video):
    cfg.gemini_slice_path = None
    with pytest.raises(StudioInputError, match="GEMINI_SLICE_PATH"):
        slice_media(cfg, input_path=str(sample_video), start=1, end=2, backend="gemini_slice")


# ------------------------------------------------------------------ gemini_slice.py integration (needs a user-supplied gemini_slice.py)
needs_gs = pytest.mark.skipif(not gemini_slice_available(StudioConfig.from_env()),
                              reason="gemini_slice.py not available on this machine")


@needs_gs
def test_gemini_slice_segment(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), start="00:00:02", end="00:00:04")
    assert r["backend"] == "gemini_slice" and r["ok"]
    rep = r["gemini_slice_report"]
    assert rep["kind"] == "video" and "--dry-run" in rep["command"]
    assert rep["slice_bytes"] < rep["input_bytes"] and rep["token_savings_est"] > 0
    assert Path(r["output_path"]).is_file() and Path(r["output_path"]).is_relative_to(cfg.output_dir)
    assert r["ffprobe"]["video_codec"] == "h264"


@needs_gs
def test_gemini_slice_segment_custom_name(cfg, sample_video):
    r = slice_media(cfg, input_path=str(sample_video), start=1, end=3, output_name="gs/named")
    assert Path(r["output_path"]) == (cfg.output_dir / "gs" / "named.mp4").resolve()
    assert Path(r["output_path"]).is_file()


@needs_gs
def test_gemini_slice_csv_document(cfg, sample_csv):
    r = slice_media(cfg, input_path=str(sample_csv), mode="document", rows="2-11")
    assert r["backend"] == "gemini_slice" and r["ok"]
    assert r["gemini_slice_report"]["row_count"] == 11  # header kept
    assert len(Path(r["output_path"]).read_text().splitlines()) == 11


@needs_gs
def test_gemini_slice_rejects_reencode(cfg, sample_video):
    with pytest.raises(StudioInputError, match="stream-copies"):
        slice_media(cfg, input_path=str(sample_video), start=1, end=2, reencode=True, backend="gemini_slice")
