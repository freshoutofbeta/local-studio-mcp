"""Wrapper for PR Demo Studio (``python -m pr_demo_studio demo ...``).

``dry_run=True`` (default) builds the real storyboard (scenes, narration, timing estimates) from
the spec / diff using pr-demo-studio's own planner, without capturing or rendering anything.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import StudioConfig, StudioInputError, resolve_input_file, resolve_output_path
from .media import MediaError, ffprobe_info, run_cmd

MODES = ("split", "wipe", "both")

_PLAN = r"""
import json, sys
req = json.loads(sys.stdin.read())
out = {}
try:
    import pr_demo_studio
    from pr_demo_studio.diff_parser import PRMeta
    from pr_demo_studio.spec import DemoSpec, load_spec
    from pr_demo_studio.pipeline import load_summary
    from pr_demo_studio.script_gen import build_storyboard, estimate_speech
    spec = load_spec(req["spec"]) if req.get("spec") else DemoSpec()
    for k in ("title", "repo", "headline"):
        if req.get(k):
            setattr(spec, k, req[k])
    if req.get("pr_number"):
        spec.pr_number = int(req["pr_number"])
    meta = PRMeta(title=req.get("title") or "", number=req.get("pr_number"), repo=req.get("repo") or "")
    summary = load_summary(spec, diff=req.get("diff"), git_range=req.get("git_range"),
                           repo_dir=req.get("repo_dir") or ".", meta=meta)
    sb = build_storyboard(summary, spec, req.get("mode"))
    d = sb.to_dict()
    for c in d["chapters"]:
        c["estimated_speech_sec"] = round(estimate_speech(c["narration"]), 2)
    out = {"version": getattr(pr_demo_studio, "__version__", "?"), "has_ui": spec.has_ui,
           "viewport": list(spec.viewport), "voice": spec.voice, "storyboard": d,
           "diff_summary": {"file_count": summary.file_count, "additions": summary.additions,
                            "deletions": summary.deletions, "primary_category": summary.primary_category,
                            "risk_level": summary.risk_level, "files": [f.path for f in summary.files][:50],
                            "highlights": [h.text for h in summary.highlights],
                            "risks": [{"level": r.level, "text": r.text} for r in summary.risks]}}
    try:
        from pr_demo_studio import capture
        out["capture_backend"] = capture.backend()
    except Exception as exc:
        out["capture_backend"] = f"unavailable ({type(exc).__name__})"
except SystemExit as exc:
    out = {"error": f"exit {exc.code}"}
except Exception as exc:
    out = {"error": f"{type(exc).__name__}: {exc}"}
import importlib.util
out["kokoro_importable"] = importlib.util.find_spec("kokoro") is not None
print("@@RESULT@@" + json.dumps(out, default=str))
"""


def studio_python(cfg: StudioConfig) -> str:
    return cfg.kokoro_python if cfg.kokoro_python and Path(cfg.kokoro_python).is_file() else sys.executable


def _env(cfg: StudioConfig) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(cfg.pr_demo_dir), env.get("PYTHONPATH", "")) if p)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _parse_marked(stdout: str) -> dict | None:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    return None


def _q(s: str) -> str:
    return s if re.fullmatch(r"[A-Za-z0-9_./:=+-]+", s) else "'" + s.replace("'", "'\\''") + "'"


def example_spec(cfg: StudioConfig) -> str | None:
    if not cfg.pr_demo_dir:
        return None
    p = Path(cfg.pr_demo_dir) / "examples" / "sample_dashboard" / "demo_spec.json"
    return str(p) if p.is_file() else None


def render_pr_demo(cfg: StudioConfig, *, spec: str | None = None, diff: str | None = None,
                   git_range: str | None = None, repo_dir: str | None = None, title: str | None = None,
                   pr_number: int | None = None, repo: str | None = None, headline: str | None = None,
                   voice: str | None = None, mode: str | None = None, no_tts: bool = False,
                   dry_run: bool = True, output_name: str | None = None, timeout_sec: float = 1800) -> dict:
    t0 = time.perf_counter()
    base: dict = {"tool": "render_pr_demo", "dry_run": bool(dry_run)}
    if not cfg.pr_demo_dir or not Path(cfg.pr_demo_dir).is_dir():
        return {**base, "ok": False, "error_type": "BackendUnavailable",
                "error": "PR Demo Studio is not available (PR_DEMO_STUDIO_DIR not set / not found)",
                "setup": "PR Demo Studio is a separate, currently unpublished companion tool. If you have a "
                         "checkout, set PR_DEMO_STUDIO_DIR to it (its deps: numpy scipy Pillow soundfile "
                         "playwright; optional kokoro). Without it, render_pr_demo stays unavailable."}
    if not (spec or diff or git_range):
        raise StudioInputError("provide at least one of: spec, diff, git_range "
                               f"(example spec: {example_spec(cfg) or 'n/a'})")
    if mode and mode not in MODES:
        raise StudioInputError(f"mode must be one of {MODES}")
    if pr_number is not None:
        try:
            pr_number = int(pr_number)
        except (TypeError, ValueError):
            raise StudioInputError("pr_number must be an integer") from None
    if voice and not re.fullmatch(r"[a-z]{2}_[a-z]+", voice):
        raise StudioInputError(f"invalid Kokoro voice name {voice!r} (e.g. bm_george)")
    if git_range and not re.fullmatch(r"[\w./~^@{}-]+(\.\.\.?[\w./~^@{}-]+)?", git_range):
        raise StudioInputError(f"invalid git range {git_range!r}")
    spec_p = str(resolve_input_file(spec, what="demo spec")) if spec else None
    diff_p = str(resolve_input_file(diff, what="diff")) if diff else None
    repo_p = None
    if repo_dir:
        rp = Path(repo_dir).expanduser().resolve()
        if not rp.is_dir():
            raise StudioInputError(f"repo_dir not found: {rp}")
        repo_p = str(rp)

    py = studio_python(cfg)
    req = {"spec": spec_p, "diff": diff_p, "git_range": git_range, "repo_dir": repo_p, "title": title,
           "pr_number": pr_number, "repo": repo, "headline": headline, "mode": mode}
    try:
        proc = subprocess.run([py, "-c", _PLAN], input=json.dumps(req), capture_output=True, text=True,
                              timeout=120, cwd=cfg.pr_demo_dir, env=_env(cfg))
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        return {**base, "ok": False, "error_type": "PlannerFailed", "error": str(exc)}
    plan = _parse_marked(proc.stdout) or {"error": (proc.stderr or "planner failed").strip()[-500:]}
    if "error" in plan:
        return {**base, "ok": False, "error_type": "PlannerFailed", "error": plan["error"], "python": py}

    stem = Path(spec_p or diff_p or "pr_demo").stem.replace("demo_spec", "pr_demo")
    out = resolve_output_path(cfg.ensure_output_dir(), output_name, f"pr-demo/{stem}", "mp4")
    kf_dir = out.with_name(out.stem + "_keyframes")
    extras = {"comment": str(out.with_suffix(".comment.md")), "storyboard": str(out.with_suffix(".storyboard.json")),
              "keyframes_dir": str(kf_dir)}
    cmd = [py, "-m", "pr_demo_studio", "demo", "--output", str(out), "--comment-out", extras["comment"],
           "--storyboard-out", extras["storyboard"], "--keyframes-dir", extras["keyframes_dir"], "--quiet"]
    for flag, val in (("--spec", spec_p), ("--diff", diff_p), ("--git-range", git_range), ("--repo-dir", repo_p),
                      ("--title", title), ("--repo", repo), ("--headline", headline), ("--voice", voice),
                      ("--mode", mode)):
        if val:
            cmd += [flag, str(val)]
    if pr_number:
        cmd += ["--pr-number", str(pr_number)]
    if no_tts:
        cmd.append("--no-tts")

    sb = plan["storyboard"]
    scenes = [{"id": c["id"], "kind": c["kind"], "title": c["title"], "narration": c["narration"],
               "min_duration_sec": c["min_duration"], "estimated_speech_sec": c["estimated_speech_sec"]}
              for c in sb["chapters"]]
    est = sum(max(s["min_duration_sec"], s["estimated_speech_sec"] + 0.9) for s in scenes)
    result = {**base, "python": py, "studio_dir": str(cfg.pr_demo_dir), "studio_version": plan.get("version"),
              "mode": sb["mode"], "headline": sb.get("headline"), "meta": sb.get("meta"), "scenes": scenes,
              "scene_count": len(scenes), "estimated_duration_sec": round(min(max(est, 15.0), 30.0), 1),
              "diff_summary": plan.get("diff_summary"), "has_ui": plan.get("has_ui"),
              "readiness": {"ffmpeg": bool(shutil.which("ffmpeg")), "capture_backend": plan.get("capture_backend"),
                            "kokoro_importable": plan.get("kokoro_importable"),
                            "narration": "synthetic tone (--no-tts)" if no_tts else "Kokoro"},
              "command": cmd, "command_shell": " ".join(_q(c) for c in cmd), "cwd": str(cfg.pr_demo_dir),
              "expected_outputs": {"video": str(out), **extras}}
    if dry_run:
        return {**result, "ok": True, "note": "dry run: nothing was captured or rendered.",
                "elapsed_sec": round(time.perf_counter() - t0, 3)}

    try:
        proc = run_cmd(cmd, timeout=timeout_sec, cwd=cfg.pr_demo_dir, env=_env(cfg))
    except MediaError as exc:
        return {**result, "ok": False, "error_type": "RenderFailed", "error": str(exc)}
    info = ffprobe_info(out)
    keyframes = sorted(str(p) for p in kf_dir.glob("*.png")) if kf_dir.is_dir() else []
    ok = proc.returncode == 0 and info["exists"] and bool(info["duration_sec"])
    return {**result, "ok": ok, "returncode": proc.returncode, "output_path": str(out), "ffprobe": info,
            "keyframes": keyframes, "qa_passed": proc.returncode == 0,
            **({"stderr_tail": (proc.stderr or "").strip()[-800:]} if proc.returncode else {}),
            "elapsed_sec": round(time.perf_counter() - t0, 3)}
