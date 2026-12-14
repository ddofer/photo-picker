---
name: photo-roundup
description: Optional Claude pass over a photo-picker run - drop repeats, add what the model misses, fix captions, reorder - working from picker's manifest and numbered contact sheets instead of the photos themselves. Use when the user asks to round up, curate, rerank, expand or diversify picker's picks for a folder, or invokes /photo-roundup <folder> [target count].
---

# Photo roundup

picker.py has already screened every photo (blur, junk, bursts grouped into scenes, aesthetics, taste
model, VLM probes, captions). Your job is the part it is bad at, using its output, never the full photos:

- **It under-picks:** group shots, the costume contest / stage / red carpet, kids, laughter and joyful
  moments, venue and signage shots that set the scene, quieter outings.
- **It over-picks:** several frames of one cosplayer or subject from the same session. Keep the best one
  or two of a session; the same person met again at another time can stay.
- **Its captions can invent facts:** numbers, years, names, brands, places, events.

Reading costs: a contact sheet is ~1.3k tokens for 15 photos (~90 each); one photo opened on its own is
~1.5k. `--sheets` prints what reading all of it costs. Be thorough with sheets and closer looks, since
they're cheap; open a single photo only when a sheet can't settle a caption or a blink.

## Commands

Run from the repo folder:

```bash
uv run picker.py "<photo folder>" [flags]
```

The output defaults to `<folder name> (picker)` on the Desktop.

| Step | Flags | Notes |
|---|---|---|
| Run | `--topk N` | a few minutes per 500 photos; run it in the background |
| Sheets | `--sheets` | `<out>/agent/`: `manifest.tsv`, `picks-dD-NN.jpg`, `bench-dD-NN.jpg`, plus `ties-NN.jpg` (close-call burst pairs); `--sheets-max-bench N` caps bench on huge shoots |
| Closer look | `--sheets 12,40,41` | 3-across sheet of just those ids (up to ~9): alternates, blinks, captions |
| Apply | `--apply "<out>/agent/edits.json"` | Renames moved picks, swaps alternates in place, exports new ones, writes changed captions |

## Procedure

1. **Target and brief.** Use the count the user gave. Otherwise ask; for reference, picker's default `--topk` is
   half the photos (the author kept 47-50% of a convention day).
   Note anything they want to be sure of (kids, the costume contest, a friend's booth): look for those on
   the bench sheets first. If `<out>/picker.json` exists, reuse that run; otherwise run picker.
   **Default brief, unless told otherwise: appeal** (edit this paragraph to your own taste). The user wants
   the shots that get likes and shares:
   attractive, striking people and cosplayers (looks, costume, makeup, a confident pose, eye contact),
   cool and epic moments, dramatic or beautiful light. Sharp where it matters. Picker already weighs light,
   striking moments, aesthetics and a coarse allure score (glamour and sensual portraits), but it can't
   judge how attractive someone is: that's your call here.
2. **Manifest first** (text, cheap): `<out>/agent/manifest.tsv`, one row per scene: its pick(s), or else its
   best frame (the bench). Columns that aren't obvious: `pick` is the rank; `rated` is the user's own
   rating (4+ means they liked it, so keep it; their rejects aren't listed); `faces` is the
   number of main faces, `smile` and `eyes` (open, worst-of-group) run 0-1; `alts` are the scene's other
   frames. Use it to plan: hours with few picks, groups (`faces` 3+) and smiles waiting on the bench.
3. **Picks sheets**, day by day, in shooting order (yellow labels = id and rank). Mark drops: same-session
   repeats (keep the best one or two), weak frames, `flags` you can see in the tile (eyes closed, awkward).
4. **Bench sheets**, all of them, best first. Mark adds, starting with the brief and the under-picked
   kinds above. Weaker-scored sheets still hold keepers the model misjudged (groups, moments, kids).
5. **Alternates.** For each pick whose row lists `alts`, look at them when the tile shows any doubt
   (blink, awkward, soft, cut off) or when the subject matters (a contest entrant, a group, the brief):
   `--sheets <pick>,<alts>`. Swap = drop the pick, add the alternate.
6. **Captions.** Check every pick's caption against its tile, starting with any that hold numbers, names,
   brands or places; rewrite wrong or invented ones. Write captions for every add, since bench photos
   have none: at most 10 words, plain and specific, no names, places or years unless written in the
   photo.
7. **Order** (optional): the ids the user should see first, e.g. the strongest dozen. The rest keep their
   order, adds last.
8. Write `<out>/agent/edits.json`, run `--apply`, then tell the user the counts, what you changed and why
   (grouped, not per photo), and any captions you weren't sure of.

```json
{"drop": [12, 40], "add": [77, 103], "swap": {"15": 16},
 "captions": {"77": "Two cosplayers laughing at the costume contest", "15": "Fixed caption"},
 "keywords": {"77": ["cosplay", "contest", "laughing"]},
 "order": [103, 5, 77]}
```

Ids are manifest ids; every key is optional. `swap` replaces a hero in-place (keeping its rank and caption). `keywords` are always saved in `picker.json` and written via ExifTool for added photos or photos whose caption also changed.

## Subagents (optional)

For a multi-day shoot or more than ~150 scenes, give each day to a subagent, so the main context never
loads the sheets. Brief each with this file's over- and under-pick lists, its day number, the day's target,
the manifest path and its sheet paths. Ask for JSON back (`drop`, `add`, `swap`, `captions`, `keywords`, `order`, plus up to 5 lines of
notes), not prose, and merge it.

## Rules

- Change things only through `--apply`. Never edit, move or delete files in the photo folder, and don't
  hand-edit `picker.json` or the copies.
- Captions go into the originals' empty fields only. `--apply` may replace a caption picker itself wrote
  there earlier, but never one the user wrote.
- `--apply` removes `agent/`. If the user stops before applying, delete `<out>/agent/` yourself.
