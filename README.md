# photo-picker

[![self-check](https://github.com/ddofer/photo-picker/actions/workflows/selfcheck.yml/badge.svg)](https://github.com/ddofer/photo-picker/actions/workflows/selfcheck.yml)

Point `photo-picker` at a shoot folder and get a folder of keepers a few minutes later: one sharp frame per burst, no blinks or near-duplicates, ranked and captioned.

It runs locally on an NVIDIA GPU with no uploads or accounts. Your originals stay where they are with their pixels and dates untouched.

- **Picks the best frame in each burst:** sharp eyes, open eyes, well-lit faces, and clean framing.
- **Drops junk without hurting creative shots:** removes accidental blur and pocket shots while keeping shallow bokeh and intentional motion blur.
- **Ranks with local quality and vision models:** combines image-quality scores, burst ranking, and yes/no checks from a local vision-language model (VLM).
- **Learns your taste (optional):** trains on stars, ratings, and "Picks" folders already in your photo library.
- **Builds a varied set:** avoids 12 near-copies of one subject and stops early instead of padding weak shots.
- **Includes a local review page:** hover actions, side-by-side burst comparison with synced eye zoom, live pick-count tuning, and resized export.

On an RTX 4080, a 464-photo shoot finishes in about 5 minutes. For the design trade-offs and benchmarks, see the [blog post](docs/blog-post.md).

## Examples

Top 15 ranked picks across travel, wildlife, and architecture, with generated captions:

![Top 15 ranked and captioned picks](docs/img/picks.jpg)

Three bursts showing the frame `photo-picker` kept (yellow border) alongside weaker frames from the same moment:

![Three bursts: kept frame versus weaker alternates](docs/img/bursts.jpg)

The local review page (`127.0.0.1` only) for comparing burst frames, starring keepers, and exporting resized sets:

![Local darkroom review page](docs/img/review.jpg)

## Quick start

Recommended: an NVIDIA GPU (12 GB+ VRAM, driver 580+ checked via `nvidia-smi`) on Windows 10/11 or Linux/WSL, plus ~35 GB free disk space for the first run. Without an NVIDIA GPU, it falls back to slower CPU-only scoring without VLM judging or captions.

1. Install [uv](https://docs.astral.sh/uv/) (and `git`, or download the repo ZIP from GitHub):
   - Windows: `winget install astral-sh.uv` (then open a new terminal)
   - Linux / WSL: `curl -LsSf https://astral.sh/uv/install.sh | sh` and `sudo apt install libgl1 libegl1 libgles2`
2. Optional, install [ExifTool](https://exiftool.org/) if you want captions and stars written into JPEG metadata (without it, captions still go into `captions.txt`):
   - Windows: `winget install OliverBetz.ExifTool`
   - Linux / WSL: `sudo apt install libimage-exiftool-perl`
3. Clone the repo and run the demo (fetches Python and packages into a local `.venv`, downloads no vision models, needs no GPU, and prints `ok`):
   ```bash
   git clone https://github.com/ddofer/photo-picker
   cd photo-picker
   uv run picker.py --demo
   ```
4. Run on a photo folder:
   ```bash
   uv run picker.py "D:\Photos\Weekend Trip" --no-tag-originals
   ```

By default, `photo-picker` uses ExifTool to write captions and keywords into **empty** metadata fields on non-RAW originals (existing captions, pixels, dates, and RAW files are never altered). Passing `--no-tag-originals` keeps your photo folder completely read-only, including on the review page; drop it once you are comfortable.

The first real run downloads the vision models (~28 GB). Later runs load from cache in seconds, and re-running the same folder reuses cached features. When a run finishes, `photo-picker` prints a local URL (`http://127.0.0.1:...`) and offers to open the review page in your browser.

## Output

Copies always go outside your photo folder (defaulting to `<folder> (picker)` on your Desktop, including the Windows Desktop from WSL; use `--out DIR` on headless Linux) so catalog apps (Lightroom, Picasa, digiKam) never index them as duplicates:

```text
Desktop/
  Weekend Trip (picker)/
    001_DSC04512.JPG     ranked keepers, upright (with Picasa crops applied if present)
    002_DSC04398.JPG
    captions.txt         filename <tab> caption
    picker.json          saved run state and review edits
    picker_cache.npz     cached features (delete this file to clear)
```

Supported formats: JPEG (fastest), HEIC, PNG, TIFF, WebP, BMP, and common camera RAW files (reads the embedded JPEG preview; uses the JPEG if you shoot RAW+JPEG).

## Common options

Run `uv run picker.py --help` for all flags. Here are the ones you will use most (a **scene** is one burst group of similar frames shot within 30 seconds):

| Flag | What it does |
|---|---|
| `--topk N` | Target pick count (`50`), share of scenes (`25%`), or `0` (one per scene). Defaults to half of shots up to 500, scaling up to 450, and stops early if only weak frames remain. |
| `--burst-ties` | Keep the runner-up (`007a_`, `007b_`) when two burst frames are nearly tied. |
| `--size PX` | Resize copies to a max long edge (`2160` works well for phone or web). |
| `--review` | Reopen the local review page for an existing run (pass the same `--out` if you used one). |
| `--out DIR` | Write copies to a custom folder (never inside the input folder). |
| `--no-vlm` | Skip the VLM for a fast pass without captions. |
| `--no-captions` | Keep VLM scoring and burst tie-breaking, skip writing captions. |
| `--vlm-backend MODE` | `auto` (uses local `llama-server` from `llama.cpp` with Qwen3.5-9B if installed, else downloads Qwen3-VL-8B in PyTorch 4-bit), `gguf`, `gguf-fast` (smaller 4B model, ~7 GB VRAM), or `hf` (PyTorch 4-bit). |
| `--profile NAME` | Weight preset: `default`, `general` (no portrait bonus), `social` (favours smiles and portraits), or `landscape` (favours sharpness and aesthetics, ignores faces). |
| `--watermark TEXT` | Bottom-right signature (`\n` for a second line), or set the `PICKER_WATERMARK` environment variable. |

```bash
uv run picker.py "D:\Photos\Trip" --topk 50 --size 2160 --no-tag-originals
uv run picker.py "D:\Photos\Trip" --topk 25% --burst-ties --no-tag-originals
uv run picker.py --review "D:\Photos\Trip"
```

## Review page

Most actions take one click or one keystroke, with background saving so navigation stays responsive:

- **Grid:** hover any photo to toggle 5★ (`★`), keep or drop, set as scene pick (`Set pick`), open burst comparison (`Compare`), or reject (`✕`). Double-click any alternate thumbnail to set it as the pick.
- **Full view (`Space`):** click the photo (or press `Z`) for 2.8× eye zoom, rate 1–5★, or toggle **Auto-next (`A`)** to advance automatically after rating, rejecting, or choosing a pick.
- **Side-by-side compare (`C`):** click either photo (or press `Z`) for synced 2.8× eye zoom, then click **Pick left**, **Pick right**, or **Keep both**.
- **Tune picks & Export:** preview new pick counts or variety settings without re-running the GPU, and export resized subsets from the **Export…** menu. Press `?` on the page for all shortcuts.

Stars and rejects write back to the original's rating only when ExifTool is installed, `--no-tag-originals` was not set, and that file had no prior rating.

## Train on your own taste (optional)

Train a personal model (`taste_model.pkl`, saved next to `picker.py` and loaded automatically on future runs) from photos you already kept, in one overnight GPU run with no manual labelling:

```bash
uv run train_taste.py all "D:\Photos" "E:\Old photos"
```

`all` scans your folders, embeds photos, and trains the model in one command. You can also set the `PICKER_LIBRARY` environment variable (`;`-separated on Windows, `:` on Linux) and omit the folder arguments. It reads existing signals from your library:

- **Liked:** Picasa stars, 3–5 star embedded or `.xmp` sidecar ratings, and folders or exports named like `Picks`, `Selects`, or `best of`.
- **Rejected:** `-1` (rejected) ratings or Android/Google Photos `.trashed-*` files.
- **Not chosen:** unstarred photos in folders that already contain liked shots (uncurated folders are ignored).

In Lightroom, run *Metadata → Save Metadata to File* first so ratings are written out of the catalog. Training is resumable and incremental: later runs process only new shoots and newly starred photos.

## Optional cloud second pass

Local models pick the sharpest frame well, but can miss social context (group shots, laughter, key event moments) or invent a caption detail. A second pass sends numbered contact sheets (~90 tokens per photo) to refine picks, ordering, and captions on an already-processed folder:

- **Claude Code CLI (optional):** run `/photo-roundup "D:\Photos\Trip" 120` in this folder, where `120` is your target pick count (edit `.claude/skills/photo-roundup/SKILL.md` to customize the brief).
- **Direct API:** set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY`, then pass `--llm gemini`, `--llm claude`, or `--llm openai`:
  ```bash
  uv run picker.py "D:\Photos\Trip" --llm gemini --llm-brief "best travel highlights"
  ```

## Limits and troubleshooting

- **Relative scores:** a folder of weak photos still produces top-ranked picks.
- **Clock sync:** bursts use capture timestamps, so unsynced multi-camera clocks scramble scenes.
- **Cloud-synced folders:** writing metadata into originals inside OneDrive, Dropbox, or Google Drive triggers re-uploads.
- **Draft captions:** captions are fast first drafts; check them before publishing.
- **Old NVIDIA driver (< 580):** change `cu130` (CUDA 13.0) to `cu128` (CUDA 12.8) in `pyproject.toml`; the next `uv run` updates PyTorch automatically.
- **Disk space:** if you use the PyTorch 4-bit fallback (`--vlm-backend hf` or `auto` without `llama-server`), delete `models--Qwen--Qwen3-VL-8B-Instruct` from `~/.cache/huggingface/hub` (`%USERPROFILE%\.cache\huggingface\hub` on Windows) after the first run to reclaim ~17 GB while keeping the saved 4-bit copy. Set the `HF_HOME` environment variable before the first run to store models on another drive.

## Credits and licences

`photo-picker` is MIT-licensed. It downloads the models below at runtime; `pyiqa`'s licence makes the full default pipeline non-commercial.

| Component | Role | Licence |
|---|---|---|
| [SigLIP so400m](https://huggingface.co/google/siglip-so400m-patch14-384) | embeddings, scenes, genres, variety | Apache-2.0 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) / [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | yes/no judging, burst ties, captions | Apache-2.0 |
| [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5) | aesthetic scoring | AGPL-3.0 |
| NIMA, MUSIQ-AVA via [pyiqa](https://github.com/chaofengc/IQA-PyTorch) | image quality scoring | PolyForm Noncommercial 1.0 |
| [FGAesQ](https://github.com/yzc-ippl/FG-IAA) | burst frame ranking | unspecified (fetched at pinned commit) |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) & [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | face detection, eye focus, blinks | MIT / Apache-2.0 |
