"""Media & document slicing: gemini_slice.py integration with a standalone FFmpeg fallback."""

from __future__ import annotations

import csv
import json
import re
import shutil
import time
from pathlib import Path

from .config import StudioConfig, StudioInputError, resolve_input_file, resolve_output_path, sanitize_filename
from .media import MediaError, ffprobe_info, run_cmd, run_ffmpeg

MEDIA_VIDEO = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".3gp", ".flv", ".wmv"}
MEDIA_AUDIO = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aiff", ".aif"}
DOC_EXTS = {".pdf", ".csv", ".tsv", ".xlsx"}
MAX_FRAMES = 60
_TC = re.compile(r"^(?:(\d+):)?(?:(\d+):)?(\d+(?:\.\d+)?)$")
_RANGE = re.compile(r"^\s*\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*\s*$")


def parse_timecode(value) -> float:
    """``HH:MM:SS[.ms]``, ``MM:SS`` or plain seconds -> float seconds (>= 0)."""
    if isinstance(value, bool):
        raise StudioInputError("timecode must be a number or HH:MM:SS")
    if isinstance(value, (int, float)):
        if value < 0:
            raise StudioInputError("timecode must not be negative")
        return float(value)
    s = str(value).strip()
    m = _TC.match(s)
    if not m:
        raise StudioInputError(f"invalid timecode {value!r}; use HH:MM:SS, MM:SS or seconds")
    a, b, sec = m.groups()
    if b is not None:      # HH:MM:SS
        h, mnt = int(a), int(b)
    elif a is not None:    # MM:SS
        h, mnt = 0, int(a)
    else:
        h, mnt = 0, 0
    secs = float(sec)
    if (a is not None and secs >= 60) or (b is not None and mnt >= 60):
        raise StudioInputError(f"invalid timecode {value!r}: minutes/seconds fields must be < 60")
    return h * 3600 + mnt * 60 + secs


def _fmt_tc(sec: float) -> str:
    return f"{sec:.3f}"


def gemini_slice_available(cfg: StudioConfig) -> bool:
    return bool(cfg.gemini_slice_path and Path(cfg.gemini_slice_path).is_file())


def _run_gemini_slice(cfg: StudioConfig, args: list[str], timeout: float = 600) -> dict:
    cmd = [cfg.gemini_slice_python, str(cfg.gemini_slice_path), *args, "--dry-run"]
    proc = run_cmd(cmd, timeout=timeout)
    if proc.returncode != 0:
        msg = (proc.stderr or "").strip().splitlines()
        raise MediaError(msg[-1] if msg else f"gemini_slice.py exited {proc.returncode}")
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError("gemini_slice.py did not return a JSON report") from exc
    warning = [ln for ln in (proc.stderr or "").splitlines() if "warning" in ln]
    if warning and "warning" not in report:
        report["warning"] = warning[-1]
    report["command"] = cmd
    return report


def _savings(src: Path, dst: Path) -> dict:
    ib, ob = src.stat().st_size, dst.stat().st_size
    return {"input_bytes": ib, "output_bytes": ob,
            "byte_savings_pct": round(100.0 * (ib - ob) / ib, 2) + 0.0 if ib else 0.0}


def _move_to(src: Path, dst: Path) -> Path:
    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    return dst


# --------------------------------------------------------------------------- segment
def _reencode_args(ext: str, has_video: bool) -> list[str]:
    if has_video:
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-b:a", "160k", "-movflags", "+faststart"]
    return {".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"], ".wav": ["-c:a", "pcm_s16le"],
            ".flac": ["-c:a", "flac"], ".ogg": ["-c:a", "libvorbis"], ".opus": ["-c:a", "libopus"]}.get(
        ext, ["-c:a", "aac", "-b:a", "192k"])


def slice_segment(cfg: StudioConfig, src: Path, start, end, *, reencode: bool, backend: str,
                  output_name: str | None) -> dict:
    ext = src.suffix.lower()
    if ext not in MEDIA_VIDEO | MEDIA_AUDIO:
        raise StudioInputError(f"segment mode needs a video/audio file, got {ext or 'no extension'}")
    probe = ffprobe_info(src)
    if probe.get("error") or not probe["duration_sec"]:
        raise StudioInputError(f"could not read media duration: {probe.get('error', 'no duration')}")
    total = probe["duration_sec"]
    s = parse_timecode(start) if start not in (None, "") else 0.0
    e = parse_timecode(end) if end not in (None, "") else total
    e = min(e, total)
    if s >= total:
        raise StudioInputError(f"start {s:g}s is past the end of the media ({total:g}s)")
    if e <= s:
        raise StudioInputError(f"end ({e:g}s) must be after start ({s:g}s)")

    use_gs = backend == "gemini_slice" or (backend == "auto" and gemini_slice_available(cfg) and not reencode)
    if backend == "gemini_slice" and not gemini_slice_available(cfg):
        raise StudioInputError("backend='gemini_slice' requested but GEMINI_SLICE_PATH is not available")
    if use_gs and reencode:
        raise StudioInputError("gemini_slice.py always stream-copies; use backend='ffmpeg' with reencode=True")

    out_dir = cfg.ensure_output_dir() / "slices"
    default = f"{sanitize_filename(src.stem)}.t{s:g}-{e:g}"
    target = resolve_output_path(cfg.output_dir, output_name, f"slices/{default}", ext)
    result: dict = {"mode": "segment", "input_path": str(src), "start_sec": s, "end_sec": e,
                    "requested_duration_sec": round(e - s, 3), "input_duration_sec": total}
    if use_gs:
        out_dir.mkdir(parents=True, exist_ok=True)
        rep = _run_gemini_slice(cfg, [str(src), "--start", _fmt_tc(s), "--end", _fmt_tc(e), "-o", str(out_dir)])
        out = _move_to(Path(rep["output"]), target)
        result.update(backend="gemini_slice", gemini_slice_report={**rep, "output": str(out)})
        if rep.get("warning"):
            result["warning"] = rep["warning"]
    else:
        tmp = target.with_name(target.stem + ".part" + ext)
        try:
            args = ["-y", "-ss", _fmt_tc(s), "-to", _fmt_tc(e), "-i", str(src), "-map", "0:v:0?", "-map", "0:a:0?"]
            if reencode:
                args += _reencode_args(ext, probe["video_codec"] is not None)
            else:
                args += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
            run_ffmpeg([*args, str(tmp)])
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        out = target
        result.update(backend="ffmpeg", reencode=bool(reencode))
    info = ffprobe_info(out)
    result.update(output_path=str(out), output_paths=[str(out)], size=_savings(src, out), ffprobe=info,
                  actual_duration_sec=info["duration_sec"])
    if not reencode and info["duration_sec"] and info["duration_sec"] > (e - s) + 1 and "warning" not in result:
        result["warning"] = ("stream copy starts at the keyframe before 'start'; pass reencode=True "
                             "with backend='ffmpeg' for a frame-accurate cut")
    result["ok"] = bool(info["exists"] and info["file_size_bytes"] > 0 and info["duration_sec"])
    return result


# --------------------------------------------------------------------------- keyframes
def _keyframe_times(src: Path) -> list[float]:
    exe = shutil.which("ffprobe")
    if not exe:
        raise MediaError("ffprobe is not installed")
    proc = run_cmd([exe, "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-show_entries",
                    "frame=pts_time,best_effort_timestamp_time", "-of", "json", str(src)], timeout=300)
    times = []
    for fr in json.loads(proc.stdout or "{}").get("frames", []):
        t = fr.get("pts_time") or fr.get("best_effort_timestamp_time")
        try:
            times.append(float(t))
        except (TypeError, ValueError):
            pass
    return sorted(set(times))


def _pick_evenly(items: list[float], k: int) -> list[float]:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step + step / 2)] for i in range(k)]


def extract_frames(cfg: StudioConfig, src: Path, *, max_frames: int = 6, timestamps=None, strategy: str = "interval",
                   image_format: str = "png", start=None, end=None, output_name: str | None = None) -> dict:
    probe = ffprobe_info(src)
    if not probe["video_codec"]:
        raise StudioInputError("keyframes mode needs a file with a video stream")
    total = probe["duration_sec"] or 0.0
    fmt = (image_format or "png").lower().lstrip(".")
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in ("png", "jpg"):
        raise StudioInputError("image_format must be 'png' or 'jpg'")
    try:
        max_frames = int(max_frames)
    except (TypeError, ValueError):
        raise StudioInputError("max_frames must be an integer") from None
    if not 1 <= max_frames <= MAX_FRAMES:
        raise StudioInputError(f"max_frames must be between 1 and {MAX_FRAMES}")
    lo = parse_timecode(start) if start not in (None, "") else 0.0
    hi = min(parse_timecode(end), total) if end not in (None, "") else total
    if hi <= lo:
        raise StudioInputError("end must be after start")

    if timestamps:
        if isinstance(timestamps, str):
            timestamps = [t for t in re.split(r"[,\s]+", timestamps) if t]
        times = [parse_timecode(t) for t in timestamps][:MAX_FRAMES]
        bad = [t for t in times if t >= total]
        if bad:
            raise StudioInputError(f"timestamps past the end of the media ({total:g}s): {bad}")
        used = "timestamps"
    elif strategy == "keyframes":
        kf = [t for t in _keyframe_times(src) if lo <= t < hi]
        times = _pick_evenly(kf, max_frames)
        used = "keyframes"
        if not times:
            raise StudioInputError("no keyframes found in the requested range")
    elif strategy == "interval":
        span = hi - lo
        times = [lo + span * (i + 0.5) / max_frames for i in range(max_frames)]
        used = "interval"
    else:
        raise StudioInputError("strategy must be 'interval' or 'keyframes'")

    folder_default = f"frames/{sanitize_filename(src.stem)}_{used}_{int(time.time() * 1000) % 10_000_000}"
    folder = resolve_output_path(cfg.ensure_output_dir(), output_name, folder_default, "")
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, t in enumerate(times, 1):
        out = folder / f"frame_{i:02d}_{t:.3f}s.{fmt}"
        q = ["-q:v", "2"] if fmt == "jpg" else []
        run_ffmpeg(["-y", "-ss", _fmt_tc(t), "-i", str(src), "-frames:v", "1", "-an", *q, str(out)])
        if not out.is_file() or out.stat().st_size == 0:
            raise MediaError(f"ffmpeg produced no frame at {t:.3f}s")
        info = ffprobe_info(out)
        frames.append({"index": i, "timestamp_sec": round(t, 3), "path": str(out),
                       "file_size_bytes": info["file_size_bytes"], "width": info["width"], "height": info["height"]})
    return {"ok": True, "mode": "keyframes", "backend": "ffmpeg", "strategy": used, "input_path": str(src),
            "input_duration_sec": total, "output_dir": str(folder), "output_paths": [f["path"] for f in frames],
            "frames": frames, "frame_count": len(frames),
            "size": {"input_bytes": src.stat().st_size, "output_bytes": sum(f["file_size_bytes"] for f in frames)},
            "ffprobe": probe}


# --------------------------------------------------------------------------- documents
def _parse_ranges(spec: str) -> list[int]:
    if not _RANGE.match(spec or ""):
        raise StudioInputError(f"invalid range {spec!r}; use e.g. '1-3,7'")
    out: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        if lo < 1 or hi < lo:
            raise StudioInputError(f"invalid range part {part!r} (1-based, ascending)")
        out.update(range(lo, hi + 1))
    return sorted(out)


def _csv_fallback(src: Path, rows: str, target: Path) -> dict:
    wanted = _parse_ranges(rows)
    delim = "\t" if src.suffix.lower() == ".tsv" else ","
    with src.open(newline="", encoding="utf-8-sig") as fh:
        records = list(csv.reader(fh, delimiter=delim))
    if wanted[-1] > len(records):
        raise StudioInputError(f"row {wanted[-1]} is past the end ({len(records)} rows)")
    keep = sorted(set(wanted) | {1})
    with target.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter=delim).writerows(records[i - 1] for i in keep)
    return {"kind": "csv", "rows": ",".join(map(str, keep)), "row_count": len(keep)}


def slice_document(cfg: StudioConfig, src: Path, *, pages=None, sheet=None, rows=None,
                   output_name: str | None = None) -> dict:
    ext = src.suffix.lower()
    if ext not in DOC_EXTS:
        raise StudioInputError(f"document mode supports {sorted(DOC_EXTS)}, got {ext or 'no extension'}")
    if ext == ".pdf" and not pages:
        raise StudioInputError("PDF slicing needs 'pages', e.g. '1-3,7'")
    if ext != ".pdf" and pages:
        raise StudioInputError("'pages' only applies to PDFs; use 'rows' / 'sheet' for spreadsheets")
    if ext in (".csv", ".tsv") and not rows:
        raise StudioInputError("CSV/TSV slicing needs 'rows', e.g. '1-100'")
    if ext == ".xlsx" and not (rows or sheet):
        raise StudioInputError("XLSX slicing needs 'sheet' and/or 'rows'")
    for label, val in (("pages", pages), ("rows", rows)):
        if val:
            _parse_ranges(str(val))
    out_dir = cfg.ensure_output_dir() / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"ok": True, "mode": "document", "input_path": str(src)}
    if gemini_slice_available(cfg):
        args = [str(src), "-o", str(out_dir)]
        if pages:
            args += ["--pages", str(pages)]
        if sheet:
            args += ["--sheet", str(sheet)]
        if rows:
            args += ["--rows", str(rows)]
        rep = _run_gemini_slice(cfg, args)
        out = Path(rep["output"])
        if output_name:
            out = _move_to(out, resolve_output_path(cfg.output_dir, output_name, out.stem, ext))
            rep["output"] = str(out)
        result.update(backend="gemini_slice", gemini_slice_report=rep)
    elif ext in (".csv", ".tsv"):
        target = resolve_output_path(cfg.output_dir, output_name, f"slices/{sanitize_filename(src.stem)}.r{rows}", ext)
        result.update(backend="python-csv", slice=_csv_fallback(src, str(rows), target))
        out = target
    else:
        raise StudioInputError(
            f"{ext} slicing needs gemini_slice.py (set GEMINI_SLICE_PATH; it uses pypdf/openpyxl). "
            "CSV/TSV and all audio/video modes work without it.")
    result.update(output_path=str(out), output_paths=[str(out)], size=_savings(src, out))
    return result


# --------------------------------------------------------------------------- entry point
def slice_media(cfg: StudioConfig, *, input_path: str, mode: str = "segment", start=None, end=None,
                reencode: bool = False, max_frames: int = 6, timestamps=None, strategy: str = "interval",
                image_format: str = "png", pages=None, sheet=None, rows=None, backend: str = "auto",
                output_name: str | None = None) -> dict:
    t0 = time.perf_counter()
    src = resolve_input_file(input_path)
    mode = (mode or "segment").lower()
    backend = (backend or "auto").lower()
    if backend not in ("auto", "ffmpeg", "gemini_slice"):
        raise StudioInputError("backend must be 'auto', 'ffmpeg' or 'gemini_slice'")
    if mode == "segment":
        res = slice_segment(cfg, src, start, end, reencode=reencode, backend=backend, output_name=output_name)
    elif mode == "keyframes":
        res = extract_frames(cfg, src, max_frames=max_frames, timestamps=timestamps, strategy=strategy,
                             image_format=image_format, start=start, end=end, output_name=output_name)
    elif mode == "document":
        res = slice_document(cfg, src, pages=pages, sheet=sheet, rows=rows, output_name=output_name)
    else:
        raise StudioInputError("mode must be 'segment', 'keyframes' or 'document'")
    res["tool"] = "slice_media"
    res["gemini_slice_available"] = gemini_slice_available(cfg)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return res
