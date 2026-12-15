# photo-picker

**Local GPU photo culler.** Keeps the best frame from each burst, drops blur and blinks, captions keepers, and learns your taste.

[![self-check](https://github.com/ddofer/photo-picker/actions/workflows/selfcheck.yml/badge.svg)](https://github.com/ddofer/photo-picker/actions/workflows/selfcheck.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## TL;DR

Point `photo-picker` at a shoot folder. A few minutes later you get a new folder on your Desktop with ranked, captioned keepers and a local review page for final tweaks. Everything runs on your own NVIDIA GPU, so nothing is uploaded and your originals stay untouched.

```bash
git clone https://github.com/ddofer/photo-picker
cd photo-picker
uv run picker.py "D:\Photos\Weekend Trip" --no-tag-originals
```

On an RTX 4080, a 464-photo JPEG shoot finishes in about 5 minutes with full vision-model judging and captions, and re-runs take a few seconds from cache. In cross-validation on 62 held-out shoots I starred by hand, the trained pipeline ranks my stars at 0.77 mean within-shoot AUC (0.50 is chance) and beats unstarred burst neighbours 72% of the time (50% is chance). Without training a personal model, built-in quality and vision models still handle bursts, blinks, blur, variety, and captions.

Focus is measured on eyes and textured regions so shallow bokeh is not treated as blur, and long exposures or abstract motion shots skip the blur gate. Copies go outside your shoot folder so catalog apps never index duplicates, and RAW files, pixels, and file dates never change. See the [blog post](docs/blog-post.md) for the full benchmarks and what did not work.

## Examples

Top 15 ranked picks across travel, wildlife, and architecture, with generated captions:

![Top 15 ranked and captioned picks](docs/img/picks.jpg)

Three bursts showing the frame `photo-picker` kept (yellow border) beside weaker frames from the same moment:

![Three bursts: kept frame versus weaker alternates](docs/img/bursts.jpg)

The local review page (`127.0.0.1` only) for comparing bursts, starring keepers, and exporting resized sets:

![Local darkroom review page](docs/img/review.jpg)

## Install and usage

Recommended: Windows 10/11 or Linux/WSL with an NVIDIA GPU (12 GB+ VRAM, driver 580+ checked via `nvidia-smi`) and ~35 GB free disk space for the first run. Without an NVIDIA GPU, `photo-picker` falls back to slower CPU scoring without vision-language judging or captions.

1. Install [uv](https://docs.astral.sh/uv/) (and `git`, or download the repo ZIP). On Windows run `winget install astral-sh.uv` and open a new terminal. On Linux/WSL run `curl -LsSf https://astral.sh/uv/install.sh | sh` and `sudo apt install libgl1 libegl1 libgles2`.
2. Optional: install [ExifTool](https://exiftool.org/) if you want captions and stars written into JPEG metadata (`winget install OliverBetz.ExifTool` or `sudo apt install libimage-exiftool-perl`). Without it, captions are still saved in `captions.txt`.
3. Clone the repo and verify the install. The `--demo` check needs no GPU, downloads no vision models, and prints `ok`:
   ```bash
   git clone https://github.com/ddofer/photo-picker
   cd photo-picker
   uv run picker.py --demo
   ```
4. Run on a photo folder:
   ```bash
   uv run picker.py "D:\Photos\Weekend Trip" --no-tag-originals
   ```

By default, `photo-picker` uses ExifTool to write captions and keywords into empty metadata fields on non-RAW originals. Existing captions, pixels, file dates, and RAW files are never modified. Passing `--no-tag-originals` keeps your input folder strictly read-only, including on the review page; drop it once you trust the output.

The first real run downloads ~28 GB of models. When a run finishes, `photo-picker` writes copies to `<folder> (picker)` on your Desktop (or `--out DIR` on headless Linux), prints a local URL (`http://127.0.0.1:...`), and offers to open the review page:

```text
Desktop/Weekend Trip (picker)/
  001_DSC04512.JPG     ranked keepers, upright (Picasa crops applied if present)
  captions.txt         filename <tab> caption
  picker.json          saved run state and review edits
  picker_cache.npz     cached features (delete this file to clear)
```

Reads JPEG (fastest), HEIC, PNG, TIFF, WebP, BMP, and camera RAW via embedded JPEG previews.

### Common flags

A **scene** is one burst of similar frames shot within 30 seconds. Run `uv run picker.py --help` for every option:

| Flag | What it does |
|---|---|
| `--topk N` | Target picks (`50`), share of scenes (`25%`), or `0` for one per scene. Defaults to half the shoot up to 250 picks (growing slowly up to 450 on larger shoots), stopping early when remaining frames score far below average. |
| `--burst-ties` | Keep the runner-up (`007a_`, `007b_`) when two burst frames are nearly tied. |
| `--size PX` | Resize copies to a max long edge, such as `2160` for phone or web. |
| `--review` | Reopen the review page for a finished run (pass the same `--out` if used). |
| `--out DIR` | Write copies to a custom folder outside the input folder. |
| `--no-vlm` | Skip the vision-language model (VLM) for a faster pass without captions. |
| `--no-captions` | Keep VLM scoring and burst tie-breaking, but skip generating captions. |
| `--vlm-backend MODE` | `auto` uses a local `llama-server` (`llama.cpp`) with Qwen3.5-9B if installed, or falls back to Qwen3-VL-8B in PyTorch 4-bit. Also accepts `gguf`, `gguf-fast` (Qwen3.5-4B, ~7 GB VRAM), and `hf` (PyTorch 4-bit). |
| `--profile NAME` | Weight preset: `default`, `general` (no portrait bonus), `social` (favours portraits and smiles), or `landscape` (ignores faces). |
| `--watermark TEXT` | Bottom-right signature (`\n` for a second line), or set `PICKER_WATERMARK`. |

```bash
uv run picker.py "D:\Photos\Trip" --topk 50 --size 2160 --no-tag-originals
uv run picker.py "D:\Photos\Trip" --topk 25% --burst-ties --no-tag-originals
uv run picker.py --review "D:\Photos\Trip"
```

## Review page

Every edit saves in the background so browsing stays fast. Hover any card to toggle 5★, toggle whether the frame stays in the output folder (`Keep`), set it as the scene pick, open side-by-side comparison, or mark it rejected (`-1`, removed from output). Double-click an alternate thumbnail to set it as the pick.

Press `Space` for full view, click the photo or press `Z` for 2.8× zoom centered on the subject's eyes, and toggle **Auto-next (`A`)** to advance automatically after rating, rejecting, or setting a pick. Press `C` for side-by-side burst comparison with synced zoom and **Pick left / Pick right / Keep both** buttons. Use **Tune picks** to preview new pick counts or variety without re-running the GPU, **Export…** for resized subsets, and `?` for all shortcuts.

Ratings write back to an original only when ExifTool is installed, `--no-tag-originals` is off, and the file had no prior rating.

## Train on your own taste (optional)

In one overnight GPU run (~6 hours for 50k photos on an RTX 4080), you can train a personal model from photos you already kept, with no manual labelling. `train_taste.py` saves `taste_model.pkl` next to `picker.py`, and future runs load it automatically:

```bash
uv run train_taste.py all "D:\Photos" "E:\Old photos"
```

The `all` subcommand scans folders, embeds photos, and trains the model. You can also set the `PICKER_LIBRARY` environment variable (`;`-separated on Windows, `:` on Linux) and omit the folder paths. It reads labels only from folders that already contain at least one liked photo, ignoring uncurated folders. Picasa stars, 3–5 star embedded or `.xmp` ratings, and `Picks`/`Selects`/`best of` folders count as liked; `-1` ratings and Android `.trashed-*` files count as rejected; the rest count as not chosen.

In Lightroom, run *Metadata → Save Metadata to File* first so ratings leave the catalog. Later runs are incremental and process only new shoots and newly starred photos.

## Optional cloud second pass

Local models pick sharp frames well, but they miss social context (such as group moments or laughter) and can invent details in captions. On an already-processed folder, a second pass sends numbered contact sheets (~90 tokens per photo) to a cloud model to refine picks, order, and captions:

- With Claude Code CLI, run `/photo-roundup "D:\Photos\Trip" 120` in this folder, where `120` is your target pick count. Edit `.claude/skills/photo-roundup/SKILL.md` to change the selection instructions.
- Directly from the CLI, set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY`, then pass `--llm gemini`, `--llm claude`, or `--llm openai`:
  ```bash
  uv run picker.py "D:\Photos\Trip" --llm gemini --llm-brief "best travel highlights"
  ```

## Limits and troubleshooting

- Scores are relative within a folder, so a weak shoot still produces top picks.
- Bursts rely on capture timestamps, so unsynced multi-camera clocks scramble scenes.
- Tagging originals inside OneDrive, Dropbox, or Google Drive makes those clients re-upload each tagged photo.
- Generated captions are fast first drafts; read them before posting.
- On NVIDIA drivers older than 580, change `cu130` (CUDA 13.0) to `cu128` (CUDA 12.8) in `pyproject.toml`; the next `uv run` updates PyTorch.
- If you use the PyTorch 4-bit fallback (`--vlm-backend hf` or `auto` without `llama-server`), delete `models--Qwen--Qwen3-VL-8B-Instruct` from `~/.cache/huggingface/hub` (`%USERPROFILE%\.cache\huggingface\hub` on Windows) after the first run to reclaim ~17 GB while keeping the saved 4-bit copy. Set the `HF_HOME` environment variable before the first run to store models on another drive.

## Credits and licences

`photo-picker` is MIT-licensed. Models download at runtime; `pyiqa`'s licence makes the default pipeline non-commercial.

| Component | Role | Licence |
|---|---|---|
| [SigLIP so400m](https://huggingface.co/google/siglip-so400m-patch14-384) | embeddings, scenes, genres, variety | Apache-2.0 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) / [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | yes/no judging, burst ties, captions | Apache-2.0 |
| [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5) | aesthetic scoring | AGPL-3.0 |
| NIMA, MUSIQ-AVA via [pyiqa](https://github.com/chaofengc/IQA-PyTorch) | image quality scoring | PolyForm Noncommercial 1.0 |
| [FGAesQ](https://github.com/yzc-ippl/FG-IAA) | burst frame ranking | unspecified (pinned commit) |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) & [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | face detection, eye focus, blinks | MIT / Apache-2.0 |
