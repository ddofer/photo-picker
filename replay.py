r"""Replay picker's ranking against a folder you've curated, to test a scoring or selection change in
seconds instead of a full run. Uses picker's own code: edit picker.py (W, select(), ...), then replay.

  uv run picker.py ...  (any run of the folder first, so its picker.json holds the VLM answers)
  uv run replay.py extract "<photo folder>" features.pkl      ~30 s per 250 photos, GPU
  uv run replay.py run features.pkl "<curated output>/picker.json" [topk]

Reports picks, how many of your curated picks it chose, and heroes (scenes the VLM judged).
"""
import copy, json, os, pickle, sys

import picker as pk


def extract(folder, out):
    pickle.dump(pk.embed_all(pk.list_images(folder)), open(out, 'wb'))


def run(features, curated_json, topk=None):
    """main()'s ranking with stored VLM answers in place of the VLM. Returns (picks, agreement, heroes)."""
    cur = json.load(open(curated_json, encoding='utf-8'))['photos']
    key = lambda p: os.path.normcase(p['path'])
    kept, stored = {key(p) for p in cur if p.get('pick')}, {key(p): p['vlm'] for p in cur if p.get('vlm')}
    rows = copy.deepcopy(pickle.load(open(features, 'rb')))
    folder = os.path.dirname(rows[0]['path'])
    stars = pk.picasa_stars(folder)
    for r in rows:
        if r['rating'] is None and pk.liked(r['path'], stars):
            r['rating'] = 4
    ok = [r for r in rows if not r['junk'] and not pk.rejected(r) and pk.in_focus(r, pk.BLUR)]
    pk.scenes(ok, pk.SCENE_GAP, pk.SCENE_SIM)
    pk.events(ok)
    bundle = pk.load_taste_model()
    pk.adopt(bundle)
    if bundle:
        pk.score(ok, taste=pk.taste_predict(bundle, ok))
    else:
        pk.score(ok)
    order = pk.scene_order(ok)
    cands = [r for r in pk.candidates(order, 800) if key(r) in stored]
    for r in cands:
        r['vlm'] = dict(stored[key(r)])
    pk.vlm_combine(cands)
    for r in ok:
        r['final'] = r['score'] + r.get('vlm_total', 0.0)
    heroes = [max(g, key=lambda r: r['final']) for g in order]
    picks = pk.select(heroes, topk or len(kept))
    return len(picks), len({key(r) for r in picks} & kept), len(heroes)


if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[1] not in ('extract', 'run'):
        sys.exit(__doc__)
    cmd, *args = sys.argv[1:]
    if cmd == 'extract':
        extract(*args)
    else:
        print('picks, agreement, heroes:', run(args[0], args[1], int(args[2]) if len(args) > 2 else None))
