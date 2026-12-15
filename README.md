# photo-picker

[![self-check](https://github.com/ddofer/photo-picker/actions/workflows/selfcheck.yml/badge.svg)](https://github.com/ddofer/photo-picker/actions/workflows/selfcheck.yml)

Point it at a folder from a shoot and, a few minutes later, get a folder of keepers: one good frame per
moment, no blinks, no near-duplicates, ranked and captioned.

I built it for convention days, where I come home with 500 photos and five frames of every cosplayer. It
runs on your own GPU: no uploads, no accounts. Your originals stay where they are, pixels untouched.

- **Best frame of each burst:** sharp eyes, eyes open, a face you can see.
- **Drops the junk:** blur (but not bokeh or deliberate motion blur), pocket shots, blank frames.
- **Ranks** with three aesthetic models, a burst specialist (FGAesQ), a local vision-language model
  (Qwen3.5-9B GGUF via `llama-server` when installed, or Qwen3-VL-8B NF4 fallback) answering yes/no
  questions + multi-frame burst tie-breaking, and optionally a taste model trained on your own stars.
- **Picks a varied set**, not 12 shots of one costume, and stops early instead of padding.
- **Captions** the picks and gives you a review page for swapping frames and adding stars.
- **Optional cloud second pass** from contact sheets (Claude Code, Gemini, Claude, or OpenAI), at about 90 tokens a photo.

A 464-photo convention day takes about 5 minutes on an RTX 4080. The story behind it, with numbers and the
things that didn't work: [blog post](docs/blog-post.md).

## See it

The top 15 picks from a convention day, with the captions it wrote:

![The top 15 picks, captioned](docs/img/picks.jpg)

Which frame of a burst it keeps (yellow). A flagged frame says what it saw ("awkward", "dark subject"); the
rest just scored lower:

![Three bursts: the kept frame and the flagged ones](docs/img/bursts.jpg)

## What you get

```
Desktop/
  Icon day 3 (picker)/
    001_DSC04512.JPG     the picks, ranked, upright, with your Picasa crops applied
    002_DSC04398.JPG
    ...
    captions.txt         file name <tab> caption
    picker.json          everything the run knew (a re-run reuses it)
    picker_cache.npz     cached image features (deleted when you delete this folder)
```

The output always goes outside the photo folder, so Picasa or Lightroom won't index the copies as duplicates.
Nothing is cached outside this folder except the downloaded models.

By default each pick's original also gets its caption and keywords, through ExifTool and only in **empty**
fields. Pixels, file dates and anything you wrote stay as they were, and RAW files are never written to.
`--no-tag-originals` turns this off.

## Requirements

| | |
|---|---|
| GPU | NVIDIA, 12 GB or more. Tested on an RTX 4080 (16 GB); the 4-bit VLM peaks around 8–9 GB. Without one, it skips the VLM and runs the rest on the CPU: slowly (a minute for 12 photos), and with no captions. |
| Driver | 580 or newer (`nvidia-smi` shows yours). Older? Change `cu130` to `cu128` in `pyproject.toml`. |
| System | Windows 10/11, or Linux (WSL too) with `sudo apt install libgl1 libegl1 libgles2`. Not macOS. |
| Disk | ~35 GB free for the first run (28 GB of models plus Python). You can [free 17 GB](#troubleshooting) afterwards. |
| Photos | JPEG (fastest), HEIC, PNG, TIFF, WebP, BMP, and RAW (it reads the JPEG preview the camera embeds; if you shoot RAW+JPEG, it uses the JPEG). |
| Optional | [ExifTool](https://exiftool.org/) to write captions into files; [Claude Code](https://claude.com/claude-code) for the second pass. |

## Install

1. Install [uv](https://docs.astral.sh/uv/). It installs the right Python and the exact library versions in
   `uv.lock` into a `.venv` inside this folder, so nothing else on your machine changes:
   - Windows: `winget install astral-sh.uv`, then open a new terminal
   - Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Optional, ExifTool: `winget install OliverBetz.ExifTool` or `sudo apt install libimage-exiftool-perl`
3. Get the code: `git clone https://github.com/ddofer/photo-picker`, or *Code → Download ZIP* on GitHub.
4. Self-check, from that folder:
   ```bash
   cd photo-picker
   uv run picker.py --demo     # prints "ok"; the first time, uv fetches a few GB of Python and PyTorch
   ```
   Always run picker from this folder, where uv finds `pyproject.toml`.

## First run

```bash
uv run picker.py "D:\Photos\Some shoot" --no-tag-originals
```

`--no-tag-originals` keeps your photo folder completely untouched. Drop it once you trust the tool.

The first run downloads the models (~28 GB, with progress bars) and saves a 4-bit copy of the VLM; after that
they load in seconds. The log walks through each stage, then the output folder opens (on Windows) and it asks
whether you want the review page. On an RTX 4080 a 234-photo day then takes about 3 minutes.

## Use

| Flag | Default | |
|---|---|---|
| `--topk N` | half up to 500, slower growth up to 450 | Max picks: a number (`50`), a share of scenes (`25%`), or `0` (one per scene). Stops early if only weak shots or repeats are left. |
| `--burst-ties` | off | Also keep the runner-up (`007a_`, `007b_`) when two frames of a burst are too close to call. |
| `--size PX` | full size | Long edge of the copies. `2160` is plenty for Instagram or a phone, and a tenth of the bytes. |
| `--no-vlm` | | Much faster; no captions or yes/no questions. |
| `--no-captions` | off | Keep VLM scoring and burst tie-breaking, skip caption generation for picks. |
| `--vlm-backend MODE` | `auto` | Local VLM backend: `auto` (Qwen3.5-9B GGUF via `llama-server` if found, else PyTorch NF4), `gguf` (Qwen3.5-9B), `gguf-fast` (Qwen3.5-4B, ~7 GB VRAM), or `hf` (Qwen3-VL-8B NF4). |
| `--review` | | Reopen a run's review page (with the same `--out`, if you used one). |
| `--out DIR` | `<folder> (picker)` on the Desktop | Where the copies go (never inside the photo folder; finds the Windows Desktop from WSL too). |
| `--watermark TEXT` | `$PICKER_WATERMARK`, else none | Signature in the bottom-right corner; `\n` for a second line. |
| `--profile NAME` | `default` | Optional preset: `default` (tuned weights), `general` (turns the allure bonus off), `social`, or `landscape`. |
| `--diversity X` | 1.0 | How strongly repeats are penalised (`> 1` for more variety, `< 1` to allow more shots of one subject). |
| `--vlm-images N` | 800 | How many photos the VLM judges (~0.25 s each): each scene's best plus close burst alternates; the rest still compete on score alone. |
| `--blur X` | 0.04 | Focus gate. Lower keeps softer frames, `0` turns it off. Long exposures and ICM are never gated. |
| `--scene-sim X` | 0.90 | How alike two frames must be (0–1, SigLIP similarity) to count as one scene. |
| `--no-cache` | | Recompute image features instead of reusing `<out>/picker_cache.npz`. |
| `--no-tag-originals` | | Write nothing to the originals; that run's review page and second pass won't either. |
| `--sheets`, `--apply`, `--llm` | | The [optional second pass](#optional-a-second-pass-with-a-cloud-model) (Claude Code or direct API). |
| `--demo` | | Self-check, no GPU or models needed. |

```bash
uv run picker.py "<folder>" --topk 50     # about 50 picks
uv run picker.py "<folder>" --topk 25% --burst-ties   # a quarter of scenes, plus close burst pairs
uv run picker.py "<folder>" --topk 0      # one per scene; trim on the review page
uv run picker.py "<folder>" --no-vlm      # quick look
uv run picker.py "<folder>" --size 2160 --watermark "" --out "D:\insta\shoot"   # phone-sized, unsigned
uv run picker.py --review "<folder>"      # back to the review page
```

A re-run of the same folder reuses cached features (`picker_cache.npz`), VLM answers and captions, so
tweaking flags or adding a few new photos takes seconds. Your stars and rejects from the review page are kept
too. To sign every copy without the flag, set the variable once: `setx PICKER_WATERMARK "Your Name\n@you"` on
Windows, or `export PICKER_WATERMARK='Your Name\n@you'` on Linux.

### The review page

A local page (127.0.0.1 only) with the picks first, then the near-misses, each with its scene's other frames.
It includes a **Close calls** filter for hard bursts, a live Top-K and diversity preview bar (no GPU re-run),
and an **Export Top N** button for quick resized sets. Edits save in the background so keypresses stay instant.

| Key | |
|---|---|
| ← → | previous / next scene |
| ↑ ↓ | the scene's other frames |
| C | side-by-side burst comparison |
| Z | 100% zoom onto the subject's eyes (synced in side-by-side view) |
| H | make this frame the scene's main pick |
| K | keep or drop this frame (lets you keep two or more from one burst) |
| 1–5, 0 | stars / clear |
| X | reject (leaves the output folder) |
| I | show or hide score breakdown |
| Ctrl+Z / U | undo last edit |
| Space, Esc | full size / close |

Stars and rejects are saved into the original's rating, unless it already had one you set, so the next
taste-model training can learn from them.

## Train your own taste model (optional, recommended)

Picker gets noticeably better at finding *your* keepers once it has learned from what you already liked. I'm
not sharing mine (it's my taste); training yours is one command and an overnight run on the GPU:

```bash
uv run train_taste.py all "D:\Photos" "E:\Old photos"
```

Or set `PICKER_LIBRARY` to those folders once (`;`-separated on Windows, `:` on Linux) and skip the arguments.

You don't label anything. It reads what your library already says:

| Signal | Counts as |
|---|---|
| Picasa star, or a rating of 3–5 in the file (Lightroom, Bridge, digiKam, Explorer, the review page) | liked |
| A folder or file named like `Picks`, `Selects`, `best of`, or a Picasa export (`name DD-MM-YYYY HH-MM-SS`) | liked |
| Rating 1–2 | weak |
| Rating −1, or a `.trashed-*` file (Android / Google Photos bin) | rejected |
| Any other photo in a folder with liked photos, or one a picks folder came from | not chosen |

Folders with nothing liked are skipped: an unstarred photo there may never have been looked at. A picks
folder is matched to its source by capture times, so your exports label the shoot they came from.

- **Time:** my 52.7k photos from 358 shoots took about 6 hours on an RTX 4080. It's resumable, and a
  re-run of `all` only does what's new: new shoots, photos you've starred since, and the frames around them.
  It re-reads your stars once a day, or right after you rate photos on the review page.
- **Enough data:** picker's weights are re-tuned only with 10+ shoots that each have 5+ starred originals and
  10+ other photos. With less, you still get a taste model, with the hand-set weights.
- **Output:** `taste_model.pkl` next to `picker.py` (the old one becomes `taste_model.previous.pkl`).
- **Lightroom:** ratings that live only in the catalog are invisible. Run *Metadata → Save Metadata to File*
  first. Both embedded XMP and `.xmp` sidecars are read.

## Optional: a second pass with a cloud model

Picker is good at *which frame* and weaker at *which moments matter*: it under-picks group shots, kids, the
costume contest and laughter. A second pass from numbered contact sheets costs about 90 tokens a photo instead
of 1,500 for the full image, and catches captions that invent facts.

**With Claude Code:** open it in this folder and run the `photo-roundup` skill:

```
/photo-roundup "D:\Photos\Icon 2026 day 3" 120
```

The number is how many photos you want. Edit `.claude/skills/photo-roundup/SKILL.md` to change the brief.

**Directly from the command line** (Gemini, Claude, or OpenAI, using your own API key env var):

```bash
uv run picker.py "D:\Photos\Icon 2026 day 3" --llm gemini --llm-brief "best travel highlights"
```

Both paths apply changes through `picker.py --apply` under the same no-overwrite rules.

## How it works

```mermaid
flowchart LR
  A[Photos] --> B[Fast JPEG draft decode<br>focus, exposure, faces, eyes]
  B --> C[SigLIP embedding<br>genre, 3 aesthetic models, FGAesQ]
  C --> D[Drop junk and blur]
  D --> E[Scenes: ≤ 30 s apart<br>and cosine ≥ 0.90]
  E --> F[Score + taste model]
  F --> G[Qwen3-VL yes/no questions<br>on each scene's best frames]
  G --> H[A varied top-K<br>each outing gets its share]
  H --> I[Captions, share copies,<br>review page]
```

- **Focus where it matters:** Laplacian variance over local contrast, on the sharpest textured tile, so bokeh
  isn't blur. For people, it's also measured on the iris, which separates "focused on the eye" from "on the ear".
- **Blinks and dark faces:** in a portrait or pair the worst face counts; in a group, the worse of the main
  face and the group median, because someone in a group is always blinking.
- **VLM answers from token probabilities**, not text. Each image is read once and every question reuses that
  work: 0.25 s a photo instead of 1.07.
- **Time-aware diversity:** a near-copy from the same session costs a lot; the same cosplayer an hour later,
  half as much. Each outing (split at 2-hour gaps) gets its own share of picks.

## Tuning

Everything is a plain constant near the top of `picker.py`: the score weights `W`, the VLM questions
`PROBES`, the `GENRES` prompts, the rating and caption prompts `RATE_Q` and `CAPTION_Q`, the scene and
selection knobs (`SCENE_GAP`, `DUP_SIM`, `SESSION_SIM`, `STOP_SD` and friends), and `ALLURE`, a small bonus
for glamour portraits (set `W['allure'] = 0` to turn it off). A trained taste model brings its own tuned
weights; a weight you set to 0 stays off.

After a change, run `uv run picker.py --demo`. To measure one against a folder you've already culled,
`uv run replay.py` re-ranks it in seconds from cached features and stored VLM answers.
`eval_stars.py` compares rating prompts against your stars.

## Troubleshooting

| You see | Try |
|---|---|
| `CUDA driver version is insufficient` / `no kernel image` | Update the driver to 580+, or change `cu130` to `cu128` in `pyproject.toml`. |
| `CUDA out of memory` | Close other GPU apps and run again, or use `--no-vlm`. |
| `libGL.so.1`, `libEGL` or `libGLESv2.so.2` errors | Linux or WSL: `sudo apt install libgl1 libegl1 libgles2`. |
| `exiftool not on PATH` | Install it and open a new terminal. Until then, captions are only in `captions.txt`. |
| `Everything failed the blur threshold` | `--blur 0.02`, or `--blur 0`. |
| Fewer picks than `--topk` | On purpose: only weak shots or repeats were left. `--topk 0` gives one per scene. |
| Warnings about `HF_TOKEN` or `triton`, or MediaPipe `W0000` lines | Harmless. |
| No room for the models on C: | Before the first run, set `HF_HOME` to a folder on a bigger drive. |

To free 17 GB after the first run, delete `models--Qwen--Qwen3-VL-8B-Instruct` from the Hugging Face cache
(`~/.cache/huggingface/hub`). Picker keeps using its 4-bit copy. To uninstall, delete this folder (its
`.venv` goes with it), `~/.cache/picker-models` and the models in `~/.cache/huggingface`.

## Limits and gotchas

- It can't judge attractiveness, humour or "that's my friend's booth". That's the Claude pass, or you.
- Captions are a first draft. Read them before posting.
- Scores are relative within a run, so a folder of weak photos still gets "best" photos.
- Scenes use capture time. Two cameras with unsynced clocks will scramble them.
- Tagging originals in a OneDrive / Dropbox / Google Drive folder makes the sync client re-upload each pick.
- Mostly tested on conventions, travel, street and events. Wildlife and sports bursts should work, unmeasured.

## Credits and licences

Picker's own code is MIT, and everything it uses is free to download, with no accounts or API keys. It
downloads these models at run time; pyiqa's licence makes the full pipeline non-commercial. If FGAesQ ever
can't be fetched, picker runs without it.

| Model | Used for | Licence |
|---|---|---|
| [SigLIP so400m](https://huggingface.co/google/siglip-so400m-patch14-384) | embeddings, genres, scenes, diversity | Apache-2.0 |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | yes/no questions, rating, captions | Apache-2.0 |
| [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5) | aesthetic score | AGPL-3.0 |
| NIMA, MUSIQ-AVA via [pyiqa](https://github.com/chaofengc/IQA-PyTorch) | aesthetic scores | PolyForm Noncommercial 1.0 |
| [FGAesQ](https://github.com/yzc-ippl/FG-IAA) (CVPR 2026) | choosing between burst frames | none given; fetched at a pinned commit, not included here |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | finding faces | MIT |
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | eyes, smile, gaze | Apache-2.0 |
