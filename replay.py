r"""Replay picker's ranking against a folder you've curated, to test a scoring or selection change in
seconds instead of a full run. Uses picker's own code: edit picker.py (W, select(), ...), then replay.

  uv run picker.py ...  (any run of the folder first, so its picker.json holds the VLM answers)
  uv run replay.py extract "<photo folder>" features.pkl      ~30 s per 250 photos, GPU
  uv run replay.py run <features.pkl | output_dir> "<curated output>/picker.json" [topk]

Reports picks, how many of your curated picks it chose, and heroes (scenes the VLM judged).
"""
import json, os, pickle, sys

import picker as pk


def extract(folder, out):
    with open(out, 'wb') as f:
        pickle.dump(pk.embed_all(pk.list_images(folder)), f)


def _load_rows(features, need_crop):
    if os.path.isdir(features):
        cached = pk.load_feature_cache(features, need_crop=need_crop) or pk.load_feature_cache(features, need_crop=not need_crop)
        if not cached:
            sys.exit(f'No usable {pk.FEATURE_CACHE} in {features}')
        rows = [dict(r) for r in cached.values()]
        for r in rows:
            for k in ('sharp', 'aesthetic', 'nima', 'musiq', 'fgaes', 'allure'):
                if r.get(k) is None:
                    r[k] = float('nan')
            r.setdefault('rating', pk.quick_rating(r['path']))
        return rows
    with open(features, 'rb') as f:
        return pickle.load(f)


def run(features, curated_json, topk=None):
    """main()'s ranking with stored VLM answers in place of the VLM. Returns (picks, agreement, heroes)."""
    with open(curated_json, encoding='utf-8') as f:
        cur = json.load(f)['photos']
    key = lambda p: os.path.normcase(p['path'])
    kept = {key(p) for p in cur if pk.kept(p)}
    stored = {key(p): p['vlm'] for p in cur if p.get('vlm')}
    bundle = pk.load_taste_model()
    need_crop = bool(bundle and 'crop' in bundle.get('blocks', ()))
    rows = _load_rows(features, need_crop)
    folder = os.path.dirname(rows[0]['path'])
    stars = pk.picasa_stars(folder)
    for r in rows:
        if r['rating'] is None and pk.liked(r['path'], stars):
            r['rating'] = 4
    ok = [r for r in rows if not r['junk'] and pk.in_focus(r, pk.BLUR)]
    pk.scenes(ok, pk.SCENE_GAP, pk.SCENE_SIM)
    pk.events(ok)
    saved_w = dict(pk.W)
    try:
        pk.adopt(bundle)
        if bundle:
            pk.score(ok, taste=pk.taste_predict(bundle, ok))
        else:
            pk.score(ok)
        order = pk.scene_order(ok)
        cands = [r for r in pk.candidates(order, 800, alt_margin=1.5) if key(r) in stored]
        for r in cands:
            r['vlm'] = dict(stored[key(r)])
        pk.vlm_combine(cands)
        for r in ok:
            r['final'] = r['score'] + r.get('vlm_total', 0.0)
        heroes = [max(c, key=lambda r: r['final']) for g in order if (c := [r for r in g if not pk.rejected(r)])]
        picks = pk.select(heroes, topk or len(kept))
    finally:
        pk.W.clear()
        pk.W.update(saved_w)
    return len(picks), len({key(r) for r in picks} & kept), len(heroes)


if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[1] not in ('extract', 'run'):
        sys.exit(__doc__)
    cmd, *args = sys.argv[1:]
    if cmd == 'extract':
        extract(*args)
    else:
        print('picks, agreement, heroes:', run(args[0], args[1], int(args[2]) if len(args) > 2 else None))
