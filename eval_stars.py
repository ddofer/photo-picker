r"""Side eval: which VLM rating prompt best finds the photos you starred or exported as picks?

  uv run eval_stars.py [--per-folder 150] [library folders]   (default: $PICKER_LIBRARY)

Labels as in training (train_taste.harvest): Picasa star / 'picks'-'select' names = liked; the rest of the
folder = not, minus near-duplicates of a liked photo. Folders with >= 5 liked and >= 10 others, up to
--per-folder photos each. Reports the mean within-folder AUC of each prompt's expected 1-5 rating.
"""
import argparse, os, sys, time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picker as P
import train_taste as T

TAIL = ' Answer with a single digit.'
PROMPTS = {
    'current': P.RATE_Q,  # my edit of 'keeper': run this to measure it
    'editor': ('You are a magazine picture editor. Rate this photograph from 1 (reject) to 5 (portfolio) '
               'for composition, light, moment and impact.' + TAIL),
    'keeper': ('You are the photographer culling this shoot. How likely is this frame to be one of the few '
               'you keep and share? Weigh the moment, expression, emotion, story, subject, light and '
               'composition over technical perfection. Rate from 1 (delete) to 5 (a favourite).' + TAIL),
    'social': ('Would this photo do well on social media: would people stop, smile, like or share it? Think '
               'of faces, emotion, fun, colour and a clear subject. Rate from 1 (no) to 5 (definitely).' + TAIL),
    'anchored': ('Rate this photo as an experienced event and portrait photographer would, from 1 to 5. '
                 '1 = flawed or dull: blur, closed eyes, bad crop, clutter, nothing happening. '
                 '3 = a decent record shot. 5 = a standout image: clear subject, a strong moment or '
                 'expression, good light, clean composition.' + TAIL),
}


def main():
    sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-folder', type=int, default=150)
    ap.add_argument('roots', nargs='*', help='photo library folders (default: $PICKER_LIBRARY)')
    a = ap.parse_args()
    folders, stars, ratings, group, sources, liked = T.scan_library(T.library_roots(a.roots))
    todo = []
    for d, imgs in sorted(folders.items()):
        pos = [p for p in imgs if liked(p) and not T.is_trashed(p)]
        rest = [p for p in imgs if not liked(p) and not T.is_trashed(p)]
        if len(pos) >= 5 and len(rest) >= 10:
            k = min(len(pos), a.per_folder // 2)
            todo.append((d, T.spread(pos, k) + T.spread(rest, a.per_folder - k)))
    P.log(f'{len(todo)} folders, {sum(len(t[1]) for t in todo)} photos')
    data = []
    for d, paths in todo:
        rows = [r for r in P.embed_all(paths, keep=True, need_crop=False) if not r['junk']]
        lab = T.harvest(rows, stars)
        data.append((d, [r for r, _ in lab], np.array([v >= 3 for _, v in lab])))
    import gc, torch
    P.siglip.cache_clear(), P.fgaesq.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    flat = [r for _, rows, _ in data for r in rows]
    names = list(PROMPTS)
    vlm = P.open_vlm()
    try:
        t = time.time()
        all_ans = vlm.ask([r['path'] for r in flat], [(PROMPTS[n], 'rate') for n in names])
        P.log(f'{len(names)} prompts ({P.vlm_id_str()}): {time.time() - t:.0f}s')
    finally:
        vlm.close()
    scores = {n: [] for n in names}
    pos = 0
    for _, rows, _ in data:
        chunk = all_ans[pos:pos + len(rows)]
        pos += len(rows)
        for j, n in enumerate(names):
            scores[n].append(np.array([a[j] for a in chunk]))
    zs = P.z
    scores['mean of prompts'] = [sum(zs(scores[n][i]) for n in PROMPTS) for i in range(len(data))]
    scores['aesthetic ensemble'] = [sum(zs(np.array([r[k] for r in rows])) for k in ('aesthetic', 'nima', 'musiq'))
                                    for _, rows, _ in data]
    ok = [i for i, (_, _, y) in enumerate(data) if y.sum() >= 5 and (~y).sum() >= 10]
    print(f'\nmean within-folder AUC over {len(ok)} folders (0.5 = chance); spread = p10-p90 of the raw rating')
    for name, v in scores.items():
        a_ = np.mean([roc_auc_score(data[i][2], v[i]) for i in ok])
        raw = np.concatenate([v[i] for i in ok])
        print(f'  {name:20s} {a_:.3f}   spread {np.percentile(raw, 10):.2f}-{np.percentile(raw, 90):.2f}')
    for name in PROMPTS:
        a_ = np.mean([roc_auc_score(data[i][2], zs(scores[name][i]) + zs(scores['aesthetic ensemble'][i])) for i in ok])
        print(f'  {name:9s} + ensemble   {a_:.3f}')


if __name__ == '__main__':
    main()
