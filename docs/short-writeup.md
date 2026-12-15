# Short writeup

**GitHub "About" line:**

> Local photo culler for NVIDIA GPUs. Groups bursts, drops blur and blinks, ranks with aesthetic models, a
> local VLM and a taste model trained on your own stars, then picks a varied set of keepers. Your originals
> stay put.

**Topics:** `photography` `photo-culling` `computer-vision` `vlm` `siglip` `qwen3-vl` `aesthetics` `local-first`

---

## photo-picker: I got tired of culling 500 con photos by hand

After a convention I come home with about 500 photos. Plenty are five frames of the same cosplayer, and
picking the best frame of each, then the best moments of the day, used to take me an evening.

photo-picker does the boring 80% in about five minutes, on my own GPU. It:

- groups bursts into scenes and keeps the best frame (sharp eyes, nobody mid-blink, face not lost in shadow)
- reads JPEG, HEIC and RAW (from the camera's embedded preview), and never touches a RAW file
- drops blurred shots without punishing bokeh, and leaves intentional motion blur alone
- ranks with three aesthetic models, FGAesQ (built for choosing between burst frames), and Qwen3-VL-8B
  answering yes/no questions, read straight from its token probabilities
- learns your taste from what your library already says: stars, ratings, "Picks" folders, deleted files
- picks a varied set instead of twelve shots of one costume, and stops early rather than padding
- writes captions into empty metadata fields only, and never moves, deletes or changes the pixels of an
  original

An optional Claude Code pass then reviews contact sheets for about 90 tokens a photo and catches what the
model misses: group shots, the costume contest, laughter.

Some numbers: 464 photos in 5 minutes on an RTX 4080. Reading each image once and reusing its KV cache for
every VLM question took the VLM from 1.07 to 0.25 s a photo. On shoots I'd starred myself, the full score
finds my picks with a within-shoot AUC of 0.72, and the burst frame I chose beats its neighbours 70% of the
time.

I'm not sharing my trained taste model (it's my taste), but you can train your own with one command and an
overnight run.

Code and install: [https://github.com/ddofer/photo-picker](https://github.com/ddofer/photo-picker). The long
version, with what worked and what didn't:
[blog post](https://github.com/ddofer/photo-picker/blob/main/docs/blog-post.md).

Image to attach: `docs/img/picks.jpg` (15 ranked and captioned picks across travel, wildlife, and architecture). Also set it as the repo's
social preview (GitHub: Settings → General → Social preview).

---

## Posts

**Short (X / Bluesky / Mastodon):**

> I got tired of culling 500 convention photos by hand, so my GPU does it now: best frame of each burst, no
> blinks, no repeats, captions, in about 5 minutes. Local, open source, originals untouched. It even learns
> your taste from your old stars. https://github.com/ddofer/photo-picker

**Reddit / Hacker News title:**

> Show HN: photo-picker – a local GPU culls a day of photos in 5 minutes (burst picking, blinks, VLM, your taste)

**First comment / Reddit body:**

> After a convention I have ~500 photos, many of them five frames of one cosplayer. This picks the sharp,
> open-eyed frame of each burst, drops the junk, and chooses a varied set, with captions. Qwen3-VL answers
> yes/no questions straight from its token probabilities (0.25 s a photo), FGAesQ ranks the burst frames, and
> an optional taste model learns from the stars and "Picks" folders already in your library. Nothing is
> uploaded and the originals are never changed. Blog post with the numbers, and what didn't work, is in the
> repo. NVIDIA GPU with 12 GB+ needed.
