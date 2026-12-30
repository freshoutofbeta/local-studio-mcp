# Local Studio MCP

**A zero-subscription media studio for Claude and any other MCP client. It runs on your own machine.**

Ambient soundscapes, narration, transcription, clip cutting, frame grabs, long-form sleep-story videos and narrated PR demos, all from slash commands in your MCP client. There are no API keys, no credits, no uploads and no monthly bill.

The slash-command UX is inspired by [Higgsfield MCP 3.0](https://higgsfield.ai): type `/ambient`, `/tts` or `/slice` and get a finished file. The difference is that every render here happens locally with numpy, scipy, FFmpeg and open-weight models.

```text
/ambient preset=midnight_train duration_sec=300
→ local-studio-output/ambient_midnight_train_300s_seed42.wav   (stereo · 48 kHz · seamless loop · -24 dBFS RMS · verified)
```

- **Works out of the box.** A fresh `pip install` already has a procedural stereo ambience/SFX synthesizer and FFmpeg media slicing. It downloads no stock audio.
- **Seamless by construction.** Ambience is synthesized in the circular frequency domain, so every file loops with no click.
- **Verified outputs.** Every result includes an `ffprobe` summary and RMS/peak dBFS levels, so the assistant can show that the file is real and not silent.
- **Safe by default.** Paths are sandboxed to the output directory, durations are capped, and long renders default to a `dry_run` plan.
- **Optional backends, reported honestly.** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) TTS is installable from PyPI. [TinyASR](https://github.com/dkaraush/tinyasr) (Apache-2.0, ~30–38 MiB int4 models) adds local transcription. `gemini_slice.py`, Sleep Story Studio and PR Demo Studio are separate tools that are **not published yet** and are not included here. The server uses them only if you point it at your own copy, and otherwise reports clearly that they are unavailable.

---

## Architecture

```text
 ┌──────────────────────────────┐   stdio (JSON-RPC)   ┌───────────────────────────────────────────────┐
 │ Claude Code / Desktop / any  │ ───────────────────▶ │  local-studio-mcp  (FastMCP server)           │
 │ MCP client                   │ ◀─────────────────── │                                               │
 │  /studio-status  /ambient    │   structured JSON    │  7 tools ─────────────── 7 slash prompts      │
 │  /tts  /slice  /sleep-story  │                      │     │                                         │
 │  /demo  /transcribe          │                      │     ├─ config.py   env + PATH discovery,      │
 └──────────────────────────────┘                      │     │              path sandbox, caps         │
                                                       │     ├─ media.py    ffprobe_info · dBFS meter  │
                                                       │     │                                         │
                                                       │     ├─ ambient.py ──▶ numpy/scipy circular FFT│  built in
                                                       │     ├─ slicer.py  ──▶ FFmpeg ─┬─▶ gemini_slice│  built in / optional
                                                       │     ├─ tts.py     ──▶ KOKORO_PYTHON subprocess│  optional
                                                       │     ├─ transcribe.py ─▶ tinyasr-cli (TinyASR) │  optional
                                                       │     ├─ sleep_story.py ─▶ sleep_studio CLI     │  optional
                                                       │     └─ pr_demo.py ──▶ pr_demo_studio CLI      │  optional
                                                       └───────────────┬───────────────────────────────┘
                                                                       ▼
                                                     LOCAL_STUDIO_OUTPUT_DIR/  (.wav .mp3 .mp4 .png …)
```

Heavy backends (torch for Kokoro, Playwright for PR demos) live in their **own** virtualenvs and are invoked as subprocesses. The MCP server itself depends only on `mcp`, `numpy` and `scipy`.

## Local Studio MCP vs cloud media MCPs

| | **Local Studio MCP** | Typical cloud media MCP |
|---|---|---|
| Cost | **$0**, no subscription or credits | Subscription + per-generation credits |
| API keys | **None** | Required |
| Privacy | **Files never leave your machine** | Prompts and media uploaded |
| Offline | **Yes** (once Kokoro weights are cached) | No |
| Ambient / SFX beds | Procedural, seamless-loop, seedable, unlimited | Stock libraries or per-clip generation |
| Narration | Kokoro-82M, 7 curated voices, warm mastering chain | High-quality hosted voices |
| Transcription | TinyASR on CPU: txt / SRT / VTT / paragraphs, 75 languages, auto language ID | Hosted speech-to-text |
| Video generation (text-to-video) | ✗ Not a goal. Use your favourite generator and slice/cut its output here | ✓ Their core strength |
| Reproducibility | Same `seed` gives byte-identical audio | Usually non-deterministic |
| Output verification | ffprobe + RMS/peak dBFS in every result | Varies |
| Rate limits / queues | None (your CPU) | Yes |

## Quickstart

**Prerequisites:** Python ≥ 3.10 and [FFmpeg](https://ffmpeg.org/download.html) on `PATH` (`ffmpeg` + `ffprobe`).

```bash
# 1. install
pip install "git+https://github.com/freshoutofbeta/local-studio-mcp"
#    or from a clone:  pip install -e ".[dev]"

# 2. register with Claude Code (user scope = available in every project)
claude mcp add --scope user local-studio-mcp -- local-studio-mcp

#    with an explicit output folder / interpreter:
claude mcp add --scope user local-studio-mcp \
  -e LOCAL_STUDIO_OUTPUT_DIR="$HOME/Music/local-studio" \
  -- /path/to/venv/bin/python -m local_studio_mcp
```

Then type `/` in Claude Code and pick `local-studio-mcp:studio-status`. The exact menu labels depend on your client.

<details>
<summary>Claude Desktop / other clients (<code>mcpServers</code> JSON)</summary>

```json
{
  "mcpServers": {
    "local-studio-mcp": {
      "command": "local-studio-mcp",
      "env": { "LOCAL_STUDIO_OUTPUT_DIR": "/Users/me/Music/local-studio" }
    }
  }
}
```
</details>

### Optional backends at a glance

| Backend | Needed for | Status | How to enable |
|---|---|---|---|
| FFmpeg + ffprobe | slicing, MP3, TTS mastering, output verification | public | install on `PATH` |
| Kokoro-82M | `/tts` | public (PyPI) | see below, then set `KOKORO_PYTHON` (or install it in the same environment) |
| TinyASR | `/transcribe` | public (Apache-2.0, build from source) | see below, then set `LOCAL_STUDIO_TINYASR_BIN` + `LOCAL_STUDIO_TINYASR_MODELS_DIR` (or put `tinyasr-cli` on `PATH`) |
| `gemini_slice.py` | stream-copy segments and PDF/XLSX slicing | **not published**; CSV/TSV and FFmpeg slicing work without it | bring your own script, set `GEMINI_SLICE_PATH` or put it on `PATH` |
| Sleep Story Studio | `/sleep-story` | **not published** | bring your own checkout, set `SLEEP_STORY_STUDIO_DIR` |
| PR Demo Studio | `/demo` | **not published** | bring your own checkout, set `PR_DEMO_STUDIO_DIR` |

Without the last three, `/sleep-story` and `/demo` return a structured `BackendUnavailable` error. The other tools are unaffected.

### Optional: local narration with Kokoro

```bash
python3 -m venv ~/.venvs/kokoro
~/.venvs/kokoro/bin/pip install kokoro soundfile
sudo apt-get install espeak-ng          # Linux; macOS: brew install espeak-ng
export KOKORO_PYTHON=~/.venvs/kokoro/bin/python
```

The first synthesis downloads the Kokoro-82M weights (~330 MB). After that it works offline. If Kokoro is missing, `synthesize_tts` returns these steps as a structured error and does not crash.

### Optional: local transcription with TinyASR

[TinyASR](https://github.com/dkaraush/tinyasr) is a Rust speech-recognition library (Apache-2.0) with int4 models of ~30–38 MiB per language pack, built-in Silero VAD, `tinylid` language identification and `tinypar` paragraphing. It ships no command-line tool, so this repo includes a small C wrapper, [`contrib/tinyasr-cli`](contrib/tinyasr-cli), built against TinyASR's C API. You need Rust (cargo), a C compiler and FFmpeg.

```bash
git clone https://github.com/dkaraush/tinyasr ~/src/tinyasr
contrib/tinyasr-cli/build.sh ~/src/tinyasr             # -> ~/src/tinyasr/cli/tinyasr-cli
mkdir -p ~/src/tinyasr/models-raw && cd ~/src/tinyasr
for f in en-ru-uk.tzf silero_vad.onnx tinylid.bin tinypar.tpar; do gunzip -c models/$f.gz > models-raw/$f; done
export LOCAL_STUDIO_TINYASR_BIN=~/src/tinyasr/cli/tinyasr-cli
export LOCAL_STUDIO_TINYASR_MODELS_DIR=~/src/tinyasr/models-raw
```

Unzip one `.tzf` pack per language group you need (`en-ru-uk` carries English; `fr-de`, `ja`, `zh` and others are listed in the TinyASR README). `language=auto` picks among the languages of the packs in the directory (from their file names). Rust ≥ 1.89 should build TinyASR on stable. On older toolchains `build.sh` enables the AVX-512 feature gates with `RUSTC_BOOTSTRAP` (tested with rustc 1.85.1).

```text
/transcribe input_path=~/Movies/talk.mp4
→ local-studio-output/transcript_talk_<time>.txt / .srt / .vtt / .md   (language, segment count, timing in the result)
```

If TinyASR is missing, `transcribe_media` returns `{"ok": false, "error_type": "TinyASRNotInstalled", "setup": …}` and the server keeps running.

## Tools & slash-command prompts

| Slash prompt | Tool | What it does | Key arguments |
|---|---|---|---|
| `/studio-status` | `studio_status` | Version, config, readiness of every backend, presets, voices | none |
| `/ambient` | `generate_ambient` | Procedural stereo ambience / SFX bed, seamless loop, WAV or MP3, verified | `preset`, `layers[]`, `duration_sec` (1–cap), `sample_rate` (48000), `seed` (42), `output_format` (`wav`/`mp3`), `target_rms_dbfs` (-24), `output_name` |
| `/tts` | `synthesize_tts` | Local Kokoro-82M narration, optional warm mastering | `text`, `voice` (`bm_george`), `speed` (0.5–2.0), `warm_master`, `output_format`, `output_name` |
| `/slice` | `slice_media` | Cut segments, grab frames, slice PDFs/sheets | `input_path`, `mode` (`segment`/`keyframes`/`document`), `start`, `end`, `reencode`, `max_frames` (6), `timestamps[]`, `strategy` (`interval`/`keyframes`), `image_format`, `pages`, `sheet`, `rows`, `backend` (`auto`/`ffmpeg`/`gemini_slice`), `output_name` |
| `/sleep-story` | `render_sleep_story` | Plan (default) or render a long-form sleep-story video | `spec` (path or episode id), `dry_run` (true), `preview` (true), `opening_clip`, `duration`, `voice`, `ambient`, `particles`, `offline` (true) |
| `/demo` | `render_pr_demo` | Plan (default) or render a narrated 1080p PR demo video | `spec`, `diff`, `git_range` + `repo_dir`, `title`, `pr_number`, `repo`, `headline`, `voice`, `mode`, `no_tts`, `dry_run` (true), `output_name` |
| `/transcribe` | `transcribe_media` | Local speech-to-text of audio or video (TinyASR): text, SRT, VTT, paragraph Markdown, word-timestamp JSON | `input_path`, `language` (code or `auto`), `formats[]` (`txt`, `srt`, `vtt`, `md`; also `json`), `output_name`, `paragraphs` (true), `threads` |

Every tool returns structured JSON. Failures come back as `{"ok": false, "error_type": "InvalidInput" | "MediaError" | "KokoroNotInstalled" | "TinyASRNotInstalled" | "BackendUnavailable" | …, "error": "…"}`, and the stdio server keeps running.

### Ambient presets & layers

| Preset | Layers (gain dB) | Mood |
|---|---|---|
| `rain_carriage` *(default)* | rain 0 · carriage -2 · drone -14 | Rain on the windows of a gently rocking train carriage at night |
| `canal_night` | canal 0 · rain -9 · wind -12 · drone -12 | Lapping canal water, distant night rain, hushed breeze |
| `fireplace_rain` | fireplace 0 · rain -4 · brown_noise -14 | Crackling hearth with steady rain on glass |
| `alpine_wind` | wind 0 · fireplace -12 · drone -14 | High-altitude night wind swells, distant hearth warmth |
| `deep_brown` | brown_noise 0 · drone -18 | Deep brown noise for focus/sleep |
| `midnight_train` | carriage 0 · rain -10 · wind -14 · drone -10 | Sleeper train: rail rhythm, faint rain, low wind |

Layers: `rain`, `carriage` (rail-joint clacks + sway rumble), `fireplace` (hearth rumble + probabilistic snaps/pops), `wind`, `canal`, `brown_noise`, `pink_noise`, `drone`.
`layers` alone builds a custom mix. `preset` + `layers` adds the extra layers to the preset at -6 dB.

**How the loop stays seamless.** Noise is drawn as a random complex spectrum and inverse-FFT'd. Filters are spectral multiplications. Transients such as crackles, clacks, droplets and gurgles are placed by circular convolution, so an event near the end wraps around to the start. Every LFO completes a whole number of cycles per loop. Renders longer than 60 s are built from a sub-loop that divides the length exactly and is then tiled. Each result reports `seamless_loop.seam_step_percentile`, which shows that the wrap-around step looks like any other sample step.

### TTS voices

`bm_george` (warm British male, default) · `bf_emma` (calm British female) · `am_michael` · `am_fenrir` (deep) · `am_puck` (light) · `af_bella` · `af_heart` (soft).
`warm_master=true` applies an FFmpeg chain: 65 Hz high-pass, low-shelf warmth, softened presence and sibilance, de-esser, gentle 2.2:1 compression, limiter, 48 kHz output.

## Configuration

All settings are optional environment variables. Nothing is auto-detected from fixed locations. Optional backends turn on only through the variables below, the current interpreter, or `PATH`. Set a backend variable to an empty string, `none` or `off` to disable that backend.

| Variable | Default | Purpose |
|---|---|---|
| `LOCAL_STUDIO_OUTPUT_DIR` | `./local-studio-output` (or `$TMPDIR/local-studio-output` if the cwd is read-only) | Every output is written inside this directory. |
| `LOCAL_STUDIO_MAX_DURATION_SEC` | `600` | Cap for generated ambience and TTS length. |
| `KOKORO_PYTHON` | the current interpreter if `kokoro` is importable, otherwise unset | Interpreter used for Kokoro TTS and the studio wrappers. |
| `GEMINI_SLICE_PATH` | a `gemini_slice.py` found on `PATH`, otherwise unset | Optional user-supplied slicer script (not included in this repo) for stream-copy segments and PDF/XLSX. |
| `GEMINI_SLICE_PYTHON` | the current interpreter | Interpreter for `gemini_slice.py`. |
| `SLEEP_STORY_STUDIO_DIR` | unset (backend off) | Checkout of Sleep Story Studio, an unpublished companion tool. |
| `PR_DEMO_STUDIO_DIR` | unset (backend off) | Checkout of PR Demo Studio, an unpublished companion tool. |
| `LOCAL_STUDIO_TINYASR_BIN` | a `tinyasr-cli` found on `PATH`, otherwise unset | TinyASR CLI wrapper used by `transcribe_media`. |
| `LOCAL_STUDIO_TINYASR_MODELS_DIR` | `<bin dir>/../models-raw` | Directory with uncompressed `*.tzf` packs and `silero_vad.onnx`, plus optional `tinylid.bin` (auto language) and `tinypar.tpar` (paragraphs). |
| `LOCAL_STUDIO_TINYASR_THREADS` | `min(4, CPU count)` | CPU threads for TinyASR. |
| `LOCAL_STUDIO_LOG_LEVEL` | `WARNING` | Server log level (logs go to stderr, never stdout). |

**Safety rules applied to every call:**
- Output names are sanitised to `[A-Za-z0-9._-]`.
- `..` is rejected.
- Absolute paths must already be inside the output directory.
- A symlink that points outside the output directory is rejected.
- Subprocesses never use a shell.
- `gemini_slice.py` always runs with `--dry-run`, so it never calls an API.

## Example workflows

**Cozy study-stream bed, then a 30-second teaser**
```text
/ambient preset=fireplace_rain duration_sec=600 output_format=mp3
/slice input_path=local-studio-output/ambient_fireplace_rain_600s_seed42.mp3 start=0 end=30 reencode=true
```

**Narrated intro with a sound bed**
```text
/tts text="Welcome back. Tonight we take the slow train north." voice=bm_george warm_master=true
/ambient preset=midnight_train duration_sec=120 target_rms_dbfs=-30
```
Then ask Claude to mix the two with FFmpeg (`amix`, `sidechaincompress`). Both files are already in the output directory.

**Storyboard a video from generated footage**
```text
/slice input_path=~/Movies/veo_take3.mp4 mode=keyframes max_frames=8
/slice input_path=~/Movies/veo_take3.mp4 start=00:00:04 end=00:00:09 reencode=true
```

**Subtitles for a screen recording, then a clip around one line** (needs TinyASR)
```text
/transcribe input_path=~/Movies/demo.mp4 formats=srt,vtt
/slice input_path=~/Movies/demo.mp4 start=00:01:12 end=00:01:30 reencode=true
```

**Send Gemini only the part of a document you need** (with `gemini_slice.py`)
```text
/slice input_path=report.pdf mode=document pages=1-3,7
```

**Plan, then render, a narrated PR demo** (needs PR Demo Studio, not yet published)
```text
/demo spec=examples/sample_dashboard/demo_spec.json      # dry run: scenes, narration, exact command
→ "looks good, render it" → render_pr_demo(dry_run=false)
```

**Sleep-story preview** (needs Sleep Story Studio, not yet published)
```text
/sleep-story spec=venice_1742                           # dry run: chapters, words, command, readiness
→ render_sleep_story(spec="venice_1742", dry_run=false, preview=true)   # ~90 s preview MP4
```

## Development & testing

```bash
git clone https://github.com/freshoutofbeta/local-studio-mcp && cd local-studio-mcp
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v                       # full suite (FFmpeg required)
.venv/bin/pytest -v -m "not kokoro"       # skip the real Kokoro synthesis test
LOCAL_STUDIO_TINYASR_TEST_AUDIO=speech.wav .venv/bin/pytest tests/test_transcribe.py   # real TinyASR (when configured)
.venv/bin/python -m local_studio_mcp --help
npx @modelcontextprotocol/inspector .venv/bin/local-studio-mcp   # poke the server interactively
```

The suite covers:
- Config and path-sandbox rules.
- Every ambient preset and layer, seed determinism, seamless-loop and tiling proofs, WAV + MP3 verification.
- FFmpeg segment, keyframe and document slicing.
- Wrapper dry runs, using a fake studio that works on any machine.
- Graceful missing-backend errors.
- Transcript formatting (text, SRT, VTT, paragraphs) from word timestamps, and `transcribe_media` end to end with a fake TinyASR CLI.
- A **real stdio MCP client-server session** that lists the tools and prompts, gets prompts, and calls tools that write and verify real files.

Tests that need optional backends (`gemini_slice.py`, Sleep Story Studio, PR Demo Studio, Kokoro, TinyASR) skip automatically unless the matching environment variable points at them.

## Project layout

```text
src/local_studio_mcp/
  server.py         FastMCP server: 7 tools + 7 prompts, stdio transport
  config.py         StudioConfig (env + PATH discovery), path sandbox, duration caps
  media.py          ffprobe_info, measure_audio_levels, FFmpeg helpers
  ambient.py        procedural circular-FFT ambience synthesizer + presets
  tts.py            Kokoro wrapper (+ _kokoro_worker.py, run isolated in KOKORO_PYTHON)
  slicer.py         segment / keyframes / document slicing (gemini_slice.py or FFmpeg)
  sleep_story.py    Sleep Story Studio wrapper (dry-run planner + renderer)
  pr_demo.py        PR Demo Studio wrapper (storyboard planner + renderer)
  transcribe.py     TinyASR wrapper (tinyasr-cli) + txt/SRT/VTT/Markdown formatting
contrib/tinyasr-cli/  C wrapper around TinyASR's C API (file API, tinylid, tinypar) + build script
tests/              pytest suite incl. a real MCP stdio protocol test
```

## License

MIT © 2026 Fresh Out of Beta. Kokoro-82M is Apache-2.0 (hexgrad). TinyASR and its models are Apache-2.0 (Silero VAD: MIT); they are not bundled. FFmpeg is licensed separately under LGPL/GPL.
Higgsfield is a trademark of its owner. This project is independent and not affiliated with Higgsfield.
