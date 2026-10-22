# Teaching my GPU to cull my convention photos

A good convention day gives me 500 photos, many of them five frames of the same cosplayer because someone
blinked or the third pose was better. Culling that to the half I'd share used to take an evening.

So I built a tool. On my own GPU it takes about five minutes for a 460-photo day and hands back a folder of
ranked, captioned keepers. It never moves, deletes or edits the originals; at most it fills in empty caption and
keyword fields. The code is on GitHub ([photo-picker](https://github.com/ddofer/photo-picker)).

The short version:

- Cheap, old-school measurements (focus, exposure, faces, eyes) do more than you'd think, if taken in the
  right place.
- A local vision-language model (VLM) is a good judge if you read its token probabilities, not its text. It
  got 4× faster once it stopped re-reading the image for every question.
- Picking a set is a different problem from ranking a list. Most of my "it picked 12 photos of one guy"
  failures were set problems.
- My library already held years of implicit labels: stars, "Picks" folders, deleted files. Mining them was
  messy. Evaluating on them was messier.

## The pipeline

```
photos -> fast decode -> focus, exposure, faces, eyes            (CPU, all photos)
       -> SigLIP embedding, genre, 3 aesthetic models, FGAesQ     (GPU, all photos)
       -> drop junk and blur -> group bursts into scenes
       -> score (hand-set weights + a taste model trained on my library)
       -> Qwen3-VL-8B answers yes/no questions about the best ~800 frames
       -> pick a varied top-K -> captions -> share copies + review page
```

It's one main Python file plus a training script, run through `uv`.

## Part 1: cheap measurements, taken in the right place

### Focus that doesn't hate bokeh

The textbook blur metric, variance of the Laplacian, calls every shallow-depth-of-field portrait blurry, and
every foggy landscape. Two fixes:

1. Divide by the region's own contrast. Laplacian variance over contrast² has no units, so soft light and fog
   stop reading as blur.
2. Score the sharpest textured tile. I split the frame into a 6×8 grid, skip flat tiles like sky and bokeh,
   and take the 90th percentile.

On an 800px image, a sharp photo blurred with a σ=1.5 Gaussian scores about 0.03; real photos sit between 0.1
and 2. The gate is 0.04. My first try, 0.06, cut a usable soft portrait that scored 0.057.

The texture floor is 30% of the frame's standard deviation, clamped to 3–10 grey levels, so candle-lit scenes
still have tiles to measure.

### Focus on the eye, literally

With people, keeper versus reject often comes down to whether autofocus caught the eye or the ear. MediaPipe's
face landmarker gives iris centres and eye corners, so I crop about one eye-width around each iris and run the
same focus measure. That needs more than 800px, so each photo is decoded once at about 1500px with JPEG's DCT
scaling (Pillow's "draft mode"), which is nearly free.

One gotcha: draft mode only drops to a smaller scale if both requested dimensions fit. A square request on a
6000×4000 photo forced the half-scale decode (4× the pixels), costing an extra 27 seconds per 250 photos.
Requesting the photo's own aspect ratio fixed it.

A photo passes the blur gate if the sharpest tile, the eyes or the face box is sharp, or if nothing is
measurable, as in a dark, low-key frame. Long exposures (1/15 s and slower) and anything SigLIP calls
"abstract, intentional motion blur" skip the gate, since I shoot intentional camera movement (ICM) on purpose.

### Faces: two models, one rule

MediaPipe reads a face well (blink, smile, gaze, head turn) but misses small ones. On 60 test photos it found
faces in 22, against YuNet's 54. So YuNet finds the faces and MediaPipe reads an upscaled crop of each.

My first rule penalised any blink, and with it every group photo. In a group of eight, someone is always
mid-blink. The rule that stuck, for blinks and dark faces alike:

- Portrait or pair: the worst face counts. One blink ruins a couple shot.
- Group of 3+: whichever is worse, the main (largest) face or the group median.

Stage photos are dark frames with bright subjects, and candle-lit shots are dark everywhere, so the dark-face
penalty uses the face's brightness, not the frame's. Faces in the dark shots I'd deleted sat at 24–45 (out of
255), spot-lit performers at 110–160 and candle-lit faces at 60–120. The penalty starts below 70.

### Junk that isn't junk

Pocket shots and lens-cap frames have a mean brightness under 25 and a maximum under 120. The maximum matters.
A dark frame with one candle flame or lit window is a night photo, and it stays.

### Scenes: time and meaning

Bursts become scenes: consecutive frames at most 30 s apart with a SigLIP cosine similarity of at least 0.90.
Handheld reframing changes the pixels a lot but barely moves the embedding. A new subject moves it a lot.

A pure time rule ("anything within N seconds is one scene") made things worse every time. On a con day I'd
curated to 117 picks (later found biased), agreement fell from 93 to 92 (N = 2 s), 89 (3 s) and 88 (5 s).
Frames 1–3 seconds apart are often different keepers: a full-length shot and a close-up, a pose and a laugh.

## Part 2: a VLM as a fast, calibrated judge

The local VLM (Qwen3-VL-8B-Instruct, 4-bit) rates each photo 1–5, answers a handful of yes/no questions and
captions the picks.

### Read the logits, not the answer

I never generate text for a yes/no question. One forward pass gives P(yes) as the softmax over just the "Yes"
and "No" tokens; the 1–5 rating is the expected value over the five digit tokens. You get a
continuous score, not a coin flip.

Each question has its own bias, so I centre its answers over the photos it applies to. An early version also
z-scored them, and a question the model answered "no" for nearly every photo had its noise blown up into a −16
penalty. The 1–5 rating clumps around 4.0, so that one does get z-scored.

### Read the image once, ask everything

The image is about 380 tokens and a question a few dozen, so a pass per question re-reads the image every
time. Instead I:

1. Prefill the image (and the chat-template prefix) once, four same-sized photos at a time, so there's no
   padding.
2. Repeat that KV cache once per question and run all the question tails as one batch.

That's 0.25 s per photo instead of 1.07, and the answers match the slow path at r = 1.00. A 234-photo day went
from 5.6 minutes to 2.5 (3.4 now, after I added FGAesQ, more SigLIP prompts and two more questions). Avoiding
padding matters: batching mixed prompts with padding drifted further from one-at-a-time answers than the cache
trick did.

Two boring speed-ups helped too. Captions run 24 at a time, 1.4× faster than 8 with identical greedy output.
And picker saves the 4-bit model after the first load, so later runs read 6.7 GB instead of 17 GB and skip
quantisation.

What didn't work: all questions in one prompt, one parsed answer. It was 3.6× faster, but the rating then
correlated at only r = 0.19 with the same model asked separately.

### Which model, which prompt, which questions

- Qwen3.5-4B wrote slightly nicer captions but was badly calibrated. "Are this person's eyes closed?" got a
  median P(yes) of 0.78 on open-eyed portraits. Check this on faces before you swap VLMs.
- Qwen3-VL-8B in 4-bit peaks at 8.2 GB, runs 1.7× slower than the 4B, and spreads its ratings better.
- Of four rating prompts, scored on 108 folders by within-folder AUC on my stars (0.5 is chance), "You are the
  photographer culling this shoot…" won with 0.632. A magazine editor got 0.619, an anchored 1/3/5 rubric
  0.622 and "would this do well on social media?" 0.584. The code runs my own, still unmeasured tweak of the
  winner.
- "Would this stop you scrolling?" got a yes for every photo. "Well composed?" was nearly always yes and
  marked down crowd and high-energy shots. Both are gone.
- The vaguest questions worked best: "Is the light in this photo dramatic or beautiful?" (AUC 0.644 alone) and
  "Is this a striking, eye-catching photo that people would love?" (0.637). Both beat the 1–5 rating (0.627).
  "Photogenic", "confident pose", "laughing" and "pops" were at chance.
- "Awkwardly cut off" and "distracting background" flags hit my picks as often as my rejects (43/117 vs
  40/114). They stay as a small score term but no longer show as warnings, which would only prompt wrong
  drops.

## Part 3: picking a set, not a list

Take the top 150 by score and you get 12 frames of the most photogenic cosplayer and nothing from the quiet
afternoon. Selection is a greedy MMR (maximal marginal relevance) on SigLIP embeddings, with twists that each
fixed a failure:

- Only the nearest pick costs, plus same-session stacking. My first version charged for similarity to every
  earlier pick. At a con, red-carpet shots all look alike (cosine 0.65–0.75), so it stopped at 89 of 110 and
  left out a third of what was worth sharing. Now the nearest pick costs (sim − 0.65)/0.2, and only
  same-session picks (sim > 0.75) add to that, at (sim − 0.75)/0.3 each. I first had 0.1 there, and it was
  too strict: it left out a fire performer's sixth distinct move, scored far above average, while keeping an
  eggplant mascot scored far below. Four different shots of someone interesting beat two weaker shots of two
  people. At 0.3 that con day went from 170 to 198 picks, 14 of them the fire show instead of 8.
- Time-aware. A similar pick shot more than 10 minutes away costs half, since the same cosplayer met again at
  4pm is often a new keeper. This gained 2 picks of agreement, and any factor from 0.3 to 0.6 did the same.
- Per-outing quotas, proportional to √(outing size), so a busy morning can't crowd out a quiet evening. (An
  outing is a stretch with no 2-hour gap.)
- Stop short. Selection ends once the best remaining candidate, penalties included, is more than 1.5 standard
  deviations below the average. A small folder gets fewer picks, not repeats.

For reference, SigLIP so400m puts one person in one session at 0.75–0.9 cosine, and unrelated photos from the
same day around 0.5.

## Part 4: learning my taste from years of half-curated folders

Aesthetic models don't know I care more about a great expression than a clean background. So I trained a taste
model on my own library.

### Labels I already had

I labelled nothing new:

- Picasa stars, stored in each folder's `.picasa.ini` (never in the JPEG).
- File ratings: 3+ is liked, −1 rejected.
- Picks folders: anything named like "Picks", "Selects", "best of", or Picasa's date-stamped exports.
- Deleted files: the `.trashed-*` files Android and Google Photos leave behind. Free negatives.

The non-obvious parts:

- Negatives come only from curated folders. An unstarred photo in a folder I never curated may never have been
  looked at.
- Picks folders are matched to their source by capture time. Names linked 3 of 10 correctly; capture-time
  overlap linked 11 of 11.
- Burst neighbours make the best negatives. Frames within 30 s of a liked photo are the burst I chose from, so
  they stay in as hard negatives. Only exact duplicates go (at most 1 s apart and cosine ≥ 0.97, which is the
  original of an export).
- Regexes bite. My first "picks" pattern, `\bpick`, silently missed 3.8k files like `NYCC_picks`, because
  underscore counts as a word character. Fixing that and a few other label bugs took my liked photos from 8.4k
  to 16.1k.

The final training set was 52.7k photos from 358 shoots (folders, usually one day each), 34.7k of them
labelled. Features plus VLM answers took about 6 hours overnight; retraining from the cache takes 4 minutes.

### Evaluate the way you'll use it

The picker ranks within a shoot, so the metric is mean within-shoot AUC (liked vs the rest), cross-validated
over held-out shoots. A library-wide AUC would mostly reward "this shoot beat that one". I also track a burst
score: how often a liked photo beats a frame shot within 30 s of it.

### Noisy labels and backwards signs

Exports also hold coverage shots I'd never star: lecture audiences, booth signs, the venue. On export-labelled
shoots, every signal and model I tried sat at 0.54–0.57 AUC. "Clean" shoots, where the liked photos are
starred camera originals, looked much better. So the model trains on everything but weights clean shoots 3×.
That lifted clean AUC from 0.712 to 0.717 and the burst score from 0.684 to 0.703: my frame of a burst now
beats its neighbours 70% of the time. Picker's score weights are tuned on clean shoots only.

A logistic regression over all ~23 score terms learned that blinks are good. The terms tracked content, not
quality: shoots with people have more blinks and also more photos I kept. A small grid over the five weights
that matter, chosen on held-out clean shoots, was saner and scored better. It also beat my hand-set guesses:
0.714 vs 0.696 on stars, 0.674 vs 0.652 on bursts.

### What helped, what didn't

The model is gradient-boosted trees on a 64-dim PCA of the SigLIP embedding, zero-shot genre similarities,
similarity to a dozen "appeal" prompts ("a dramatic, beautifully lit photo", "an epic action shot", "a boring
snapshot"…), and scalars: aesthetic scores, focus, faces, exposure, focal length. On clean shoots it gets
about 0.71 alone.

| Tried | Result |
|---|---|
| SigLIP 2 instead of SigLIP 1 | worse (0.676–0.678 vs 0.696) |
| Adding DINOv2 / DINOv3 | noise level (+0.002), for ~9 s a run |
| Face features (eyes, smile, gaze) | nothing for the model, though liked photos *do* have more open eyes, so a direct blink penalty stays |
| A crop of the main person | +0.001 |
| LightGBM lambdarank vs a plain boosted classifier | the plain classifier won |
| Colour statistics | left out as a precaution: they could learn "was edited" instead of "is good" (the measured leak was tiny) |

## Part 5: aesthetic models, and the awkward one

Of the three generic aesthetic models, Aesthetic Predictor V2.5 alone swung from AUC 0.66 to 0.37 depending on
the folder. Averaged with NIMA and MUSIQ, it held 0.65–0.68 everywhere. All three love sunsets and punish
street clutter, so their scores are z-scored 70% within genre and 30% overall. A mediocre landscape shouldn't
outrank the best street shot. Q-ReAlign-mini, trained on expert ratings, scored 0.57 alone and made the mix
worse, so it's out.

FGAesQ, a CVPR 2026 model trained to rank near-identical frames, beat the ensemble on 11.6k of my photos:
0.606 vs 0.592 overall, 0.589 vs 0.570 on bursts. It scores random patches, so each photo gets the mean of
three draws seeded by its path, which keeps scores identical across runs. At full resolution, draw-to-draw
noise was nearly as large as the spread between photos. At 800px it's fine.

Allure. Some photos get shared more because the person in them looks great: striking, glamorous, beautifully
made up. Plain prompts like "an attractive person" sat at chance, as did an off-the-shelf classifier. SigLIP
similarity to a few glamour-portrait prompts did line up with my stars. Each scored 0.58–0.61 alone, on par
with the aesthetic models, and their mean lifted the mix (0.648 → 0.668, burst 0.628 → 0.675). The prompts
lean towards one kind of portrait, so the signal is skewed. I keep it small and bonus-only, on a fixed
library-wide scale, so a landscape shoot isn't reshuffled and a robot booth isn't penalised. At the default
weight it changes about 5 of 173 picks on one con, mostly which frame of a scene wins. Above a weight of about
1.5 it starts to hurt. One setting turns it off.

## Part 6: a second pass with Claude, for ~90 tokens a photo

The model is good at which frame and weak at which moments matter. On con days it under-picks group shots, the
costume contest, kids and laughter, and over-picks a striking cosplayer.

So there's an optional Claude Code pass. Picker writes a text manifest (one row per scene: time, score, faces,
smiles, flags, caption) and numbered 5×3 contact sheets, 1,560px wide, just under the size where Claude
downsamples. A 15-photo sheet costs about 1.3k tokens; one full photo costs about 1.5k. Claude reviews the
picks and the bench and writes an `edits.json` (drop, add, recaption, reorder) that picker applies.

On one 505-photo con, the shared set ended at 235 photos after a picker run, two Claude passes and my own
review. Today's default run picks 173 from that folder, and 122 of them are in the final 235. The pass also
catches captions that invent facts, like a year that was never in the photo.

## Things that bit me

- Anchored benchmarks. My favourite test set, the con day curated to 117 picks, was curated *starting from* an
  earlier version of the model's picks: 85 of the 117 were its own. An unanchored set (113 starred folders,
  11.6k photos) became the real benchmark.
- A refactor silently dropped two of the three aesthetic models, and two real runs went out scored by one. The
  embedding stage now asserts that every score is present.
- A dry run overwrote the trained model. Dry runs now save to the cache, and real runs keep the previous
  model.
- Metadata safety needs tests. "Only write empty fields" in ExifTool means `-if` conditions, and a regex on a
  missing tag silently fails the whole condition. The self-check writes to a real file and asserts that the
  pixels, file time and every existing field are unchanged. Non-ASCII paths (Hebrew, Japanese) go through a
  UTF-8 argfile, since the Windows command line mangles them.
- The localhost review page can write ratings into your files, so it checks the `Host` header (against DNS
  rebinding) and only accepts JSON POSTs, which forces a CORS preflight it never answers.

## Numbers in one place

| What | Number |
|---|---|
| Runtime, RTX 4080 | 464 photos in 5.1 min (0.66 s a photo); 234 in about 3 min |
| VLM | ~0.25 s a photo for all questions (was 1.07); 8.2 GB peak in 4-bit |
| Taste training | 52.7k photos, 358 shoots, ~6 h; retrain from cache ~4 min |
| Stars on clean shoots (within-shoot AUC) | full score 0.717; taste model alone ~0.71 |
| My frame of a burst | 0.703 |
| Tuned vs hand-set weights (same model) | 0.714 vs 0.696 on stars, 0.674 vs 0.652 on bursts |
| Best single VLM question | "is the light dramatic or beautiful?" 0.644 |
| Default picks in the final shared set (one con) | 122 of 173 |

An AUC of 0.72 sounds modest, and it is. Much of "which photos did I keep" depends on who's in them and what
was happening, not how good they look. The picker's job is to get the boring 80% right (blur, blinks, best
frame, no repeats), fast, so my evening goes to the 20% that needs me.

## Try it

The code is on GitHub: [photo-picker](https://github.com/ddofer/photo-picker). You'll want an NVIDIA GPU. I've
only tested it on a 16 GB card, though 12 GB should be enough. It works without a taste model, and the README
explains how to train one from your own stars, ratings and picks folders.

If you try it on something other than conventions (birds, sports, weddings), I'd love to hear how the burst
choice holds up.
