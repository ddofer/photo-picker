r"""Train the taste model, and picker's score weights, from your photo library (hours, resumable).

  uv run train_taste.py all [library folders]   extract -> vlm -> train (what you run overnight)
  uv run train_taste.py extract   every picker feature for the curated groups -> <temp dir>/picker_train4
  uv run train_taste.py vlm       the VLM's rating and every question for those photos
  uv run train_taste.py train     taste model (feature sets compared) + learned score weights,
                                  saved to taste_model.pkl next to picker.py
  uv run train_taste.py clean     delete the feature cache

Library folders: on the command line after the step, else $PICKER_LIBRARY (';'-separated on Windows, ':' elsewhere).
Re-running only does what's new: new shoots, photos starred since, questions not yet asked.

Labels: harvest() on scan_library()'s groups (a picks folder with the folder it was picked from). Everything is grouped, centred and scored by event: the picker ranks photos within a shoot, so
cross-validation holds out whole events and reports the mean within-event AUC of liked vs the rest.
"""
import contextlib, hashlib, os, pickle, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picker as P

CACHE = os.environ.get('PICKER_TRAIN_CACHE') or os.path.join(tempfile.gettempdir(), 'picker_train4')  # env: dry runs
# Starred/rated events count this much more than export-labelled ones in training. Exports also mark
# coverage shots (lecture audiences, booths) as liked; on my library at 3x the score on clean events went
# 0.712 -> 0.717 and the frame I chose from a burst 0.684 -> 0.703, out of fold.
CLEAN_WEIGHT = 3
QUESTIONS = P.questions()
NAMES = ['rating'] + [n for n, _, _, _ in P.PROBES]
VEC = ('emb', 'crop_emb', 'genre_sim', 'trait_sim')  # cached as float16, read back as float32


def liked_by(stars, ratings):
    """Liked: a Picasa star, a pick by name, or a rating of 3+."""
    return lambda p: P.liked(p, stars) or (ratings.get(os.path.normcase(p)) or 0) >= 3


def cast(rows, dtype):
    for r in rows:
        for k in VEC:
            if r.get(k) is not None:
                r[k] = np.asarray(r[k], dtype)
    return rows


def load_cache(d, kind='rows', default=None):
    try:
        with open(cache_file(d, kind), 'rb') as f:
            return pickle.load(f)
    except OSError:
        return default


# ---------------------------------------------------------------- labels: what you already did to your photos

def harvest(rows, stars, sources=None):
    """Training labels from what you already did to these (embedded) photos.

    Liked: a rating of 3+ (it's used as the label), a Picasa star or a pick by name (4).
    0: deleted ('.trashed-*', Google Photos' bin) or rejected (rating -1). 1-2: rated low.
    2: the rest of a curated group -- one that holds a liked photo, or is the source of a picks folder
       (sources: {folder: that picks folder's size}) -- minus exact duplicates of a liked photo (same
       second, SigLIP >= 0.97: the original of an export). Frames shot within 30 s of a liked one are
       kept: they're the burst you chose from, the hardest and most useful negatives. The rest is thinned
       evenly to 3x the liked (30-150) so one big folder can't drown the others.
    Negatives only ever come from curated groups: elsewhere an unstarred photo may never have been looked at.
    """
    sources = sources or {}
    by_dir, out = {}, []
    for r in rows:
        if is_trashed(r['path']) or r['rating'] == -1:
            y = 0
        elif r['rating']:
            y = r['rating']
        elif P.liked(r['path'], stars):
            y = 4
        else:
            y = None
        by_dir.setdefault(os.path.normcase(os.path.dirname(r['path'])), []).append((r, y))
    good = [r for g in by_dir.values() for r, y in g if y is not None and y >= 3]
    GE = np.stack([r['emb'] for r in good]) if good else None
    GT = np.array([r['time'] for r in good]) if good else None
    for d, g in by_dir.items():
        n_pos = sum(1 for _, y in g if y is not None and y >= 3)
        if not n_pos and d not in sources:
            continue  # nothing liked here: nothing it holds is a known negative
        n_pos = n_pos or sources[d]
        out += [(r, y) for r, y in g if y is not None]
        kept = [r for r, y in g if y is None]
        hard = []
        if kept and GE is not None:
            sim = np.stack([r['emb'] for r in kept]) @ GE.T
            dt = np.abs(np.array([r['time'] for r in kept])[:, None] - GT[None, :])
            dup = ((sim >= 0.97) & (dt <= 1)).any(1)
            burst = (dt <= 30).any(1) & ~dup
            hard = [r for r, b in zip(kept, burst) if b]
            kept = [r for r, b, x in zip(kept, burst, dup) if not b and not x]
        cap = min(150, max(30, 3 * n_pos))
        out += [(r, 2) for r in spread(hard, cap)] + [(r, 2) for r in spread(kept, cap)]
    return out


def spread(items, k):
    """k items evenly across the list (deterministic, keeps the shoot's time spread). The old stride
    version returned as few as half of k (151 items, k=150 -> 76): retrain to see what that changes."""
    k = min(k, len(items))
    return [items[i * len(items) // k] for i in range(k)] if k > 0 else []


def is_trashed(p):
    return os.path.basename(p).startswith('.trashed-')


def _shot_time(p):
    with contextlib.suppress(Exception):
        with P.open_image(p) as im:
            return P.read_meta(im, p)['time']
    return None


def shot_times(paths, ex=None):
    """Capture times (DateTimeOriginal, else file time), reading only the EXIF headers."""
    vals = ex.map(_shot_time, paths) if ex is not None else map(_shot_time, paths)
    return np.array([t for t in vals if t is not None])


def library_roots(args=()):
    """Library folders for train_taste.py / eval_stars.py: the command line, else $PICKER_LIBRARY
    (several folders separated by os.pathsep: ';' on Windows, ':' elsewhere)."""
    roots = list(args) or [p for p in os.environ.get('PICKER_LIBRARY', '').split(os.pathsep) if p]
    if not roots:
        sys.exit('No photo library given: pass its folder(s), or set PICKER_LIBRARY.')
    return roots


def scan_library(roots):
    """A library's curated groups, for training and evaluation.

    Returns (folders {dir: images}, stars, ratings {path: rating}, group {dir: group key}, sources
    {dir: n picks it was picked into}, liked(path)). liked: a star, a rating of 3+, or a pick by name.
    A picks folder (mostly liked) is grouped with the folder it was picked from, found by capture time
    (most of its photos within 10 min of that sibling's), not by name: names linked 3 of 10 correctly.
    'Originals' backup folders are skipped (they'd put the same frames in two groups).
    """
    stars, folders, xmp_by_dir = set(), {}, {}
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if not x.startswith('.') and x.lower() != 'originals'
                       and not os.path.exists(os.path.join(d, x, 'picker.json'))]
            for name, sec in P.picasa_ini(d).items():
                if sec.get('star', '').lower() == 'yes':
                    stars.add(os.path.normcase(os.path.join(d, name)))
            imgs = sorted(os.path.join(d, f) for f in P.skip_raw_twins(files))
            if imgs and 'screenshot' not in os.path.basename(d).lower():
                nd = os.path.normcase(d)
                folders[nd] = imgs
                xmp_by_dir[nd] = {os.path.normcase(os.path.join(d, f)) for f in files if f.lower().endswith('.xmp')}
    ratings = {}
    try:  # folders where the review page wrote stars: a few ratings among hundreds, which a sample misses
        with open(P.RATED_LOG, encoding='utf-8') as f:
            reviewed = {os.path.normcase(os.path.dirname(line.strip())) for line in f}
    except OSError:
        reviewed = set()
    with ThreadPoolExecutor(16) as ex:  # a rated folder is rated throughout: sample, then read it all
        for d, imgs in folders.items():
            sniff = partial(P.quick_rating, fallback=False, xmp_files=xmp_by_dir.get(d))
            if d in reviewed or any(ex.map(sniff, spread(imgs, 12))):
                ratings.update((os.path.normcase(p), v) for p, v in zip(imgs, ex.map(sniff, imgs)))  # None: unrated
        liked = liked_by(stars, ratings)
        group, sources = {d: d for d in folders}, {}
        for d, imgs in folders.items():
            n = sum(map(liked, imgs))
            if len(imgs) < 5 or n < 0.8 * len(imgs):
                continue  # not a picks folder
            t = shot_times(spread(imgs, 60), ex)
            if not len(t):
                continue
            best, src = 0.0, None
            for sib, simgs in folders.items():
                if sib == d or os.path.dirname(sib) != os.path.dirname(d) and sib != os.path.dirname(d):
                    continue
                probe = shot_times(spread(simgs, 6), ex)  # cheap range check before reading the whole sibling
                if not len(probe) or probe.max() < t.min() - 86400 or probe.min() > t.max() + 86400:
                    continue
                st = np.sort(shot_times(spread(simgs, 400), ex))
                ix = np.searchsorted(st, t)
                near = np.minimum(np.abs(t - st[np.clip(ix, 0, len(st) - 1)]),
                                  np.abs(t - st[np.clip(ix - 1, 0, len(st) - 1)])) <= 600
                if near.mean() > best:
                    best, src = near.mean(), sib
            if best >= 0.5:
                group[d] = src
                sources[src] = n
    root = lambda d: d if group[d] == d else root(group[d]) if group[group[d]] != d else min(d, group[d])
    group = {d: root(d) for d in group}  # chains and mutual links (both folders mostly picks) -> one group
    return folders, stars, ratings, group, sources, liked


def add_allure(rows):
    """allure for rows embedded before ALLURE existed (train_taste.py's feature cache)."""
    todo = [r for r in rows if 'allure' not in r]
    if todo:
        A = P.siglip()[3][len(P.TRAITS):].float().cpu().numpy()
        for r, v in zip(todo, (np.array([r['emb'] for r in todo], np.float32) @ A.T).mean(1)):
            r['allure'] = float(v)


# ---------------------------------------------------------------- features

def answers_fit(saved, vlm_id=None):
    """Stored VLM answers cover every current question, asked in the same words and by the same VLM."""
    if saved.get('vlm_id') != (vlm_id or P.vlm_id_str()):
        return False
    names = list(next(iter(saved['answers'].values()), {}))
    asked = dict(zip(names, saved['questions']))
    return all(asked.get(n) == q for n, q in zip(NAMES, QUESTIONS))


def cache_file(d, kind='rows'):
    return os.path.join(CACHE, hashlib.md5(d.encode('utf-8')).hexdigest() + f'.{kind}.pkl')


def save(obj, path):
    with open(path + '.part', 'wb') as f:
        pickle.dump(obj, f)
    os.replace(path + '.part', path)


def library():
    roots = library_roots(sys.argv[2:])
    scan = os.path.join(CACHE, 'scan.pkl')  # ~10 min over 120k files: once a day, or after review-page stars
    rated = os.path.getmtime(P.RATED_LOG) if os.path.exists(P.RATED_LOG) else 0
    fresh = os.path.exists(scan) and time.time() - 86400 < os.path.getmtime(scan) and os.path.getmtime(scan) > rated
    cached = None
    if fresh:
        with open(scan, 'rb') as f:
            cached = pickle.load(f)
    if cached and cached[0] == roots:
        folders, stars, ratings, group, sources = cached[1:]
    else:
        folders, stars, ratings, group, sources, _ = scan_library(roots)
        os.makedirs(CACHE, exist_ok=True)
        save((roots, folders, stars, ratings, group, sources), scan)
    liked = liked_by(stars, ratings)
    members = {}
    for d, g in group.items():
        members.setdefault(g, []).append(d)
    curated = {g: ds for g, ds in members.items()
               if any(d in sources for d in ds) or any(liked(p) for d in ds for p in folders[d])}
    if os.environ.get('PICKER_TRAIN_ONLY'):  # dry runs: only groups whose key ends with one of these names
        only = [s.strip().lower() for s in os.environ['PICKER_TRAIN_ONLY'].split(',')]
        curated = {g: ds for g, ds in curated.items() if os.path.basename(g).lower() in only}
    return folders, stars, ratings, sources, liked, curated


def sample(imgs, liked, is_source):
    """What a group's training actually uses: the liked photos, the frames shot around them (burst
    rejects, the hardest negatives) and an even spread of the rest. harvest thins negatives to ~150 per
    group anyway, so embedding thousands more would only cost time."""
    if is_source and not any(map(liked, imgs)):
        return spread(imgs, 300)
    pos = [i for i, p in enumerate(imgs) if liked(p) or is_trashed(p)]
    near = sorted({j for i in pos for j in range(i - 2, i + 3) if 0 <= j < len(imgs)} - set(pos))
    rest = [i for i in range(len(imgs)) if i not in set(pos) | set(near)]
    pick = spread(pos, 400) + spread(near, 200) + spread(rest, 200)
    return [imgs[i] for i in sorted(pick)]


def extract():
    """Embed each curated folder's sample. Cached folders only embed what's new in their sample: photos
    starred since, and the frames around them."""
    os.makedirs(CACHE, exist_ok=True)
    folders, stars, ratings, sources, liked, curated = library()
    todo = [(d, sample(folders[d], liked, d in sources)) for ds in curated.values() for d in ds]
    total = sum(len(t[1]) for t in todo)
    P.log(f'{len(folders)} folders, {len(curated)} curated groups, {len(todo)} folders, {total} photos to embed')
    done, t0 = 0, time.time()
    for i, (d, paths) in enumerate(todo):
        old = load_cache(d, default=[])
        # Gone (deleted, renamed to .trashed-*) or embedded while FGAesQ was unavailable: drop, re-embed.
        keep = [r for r in old if os.path.exists(r['path']) and np.isfinite(r.get('fgaes', 0.0))]
        have = {os.path.normcase(r['path']) for r in keep}
        new = [p for p in paths if os.path.normcase(p) not in have]
        if new or len(keep) < len(old):
            rows = cast(P.embed_all(new, keep=True), np.float16) if new else []
            save(keep + rows, cache_file(d))
        done += len(paths)
        rate = done / max(time.time() - t0, 1)
        P.log(f'[{i + 1}/{len(todo)}] {done}/{total} photos, ~{(total - done) / max(rate, 1e-9) / 60:.0f} min left')


def vlm(per_event=160, clean_only=True):
    """The rating and every question for up to `per_event` labelled photos of
    each clean starred/rated event (the events tune() uses; set PICKER_TRAIN_ALL_VLM=1 for all groups),
    half liked: enough to learn how much each question is worth. Stored per event with the VLM id and
    questions they answer, so a changed model or question set re-asks instead of mixing answers."""
    import gc, torch
    if os.environ.get('PICKER_TRAIN_ALL_VLM'):
        clean_only = False
    folders, stars, ratings, sources, liked, curated = library()
    P.siglip.cache_clear(), P.fgaesq.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
    vlm_id = P.vlm_id_str()
    rated_dirs = {os.path.dirname(k) for k in ratings}
    jobs = []
    for g, ds in curated.items():
        rows = [r for d in ds for r in load_cache(d, default=[]) if not r['junk'] and os.path.exists(r['path'])]
        for r in rows:
            if os.path.normcase(os.path.dirname(r['path'])) in rated_dirs:
                r['rating'] = ratings.get(os.path.normcase(r['path']))
        lab = harvest(rows, stars, sources)
        if clean_only:
            cpos = [r for r, y in lab if y >= 3 and (os.path.normcase(r['path']) in stars or (r.get('rating') or 0) >= 3)
                    and not P.human_pick(r['path'])]
            cneg = [r for r, y in lab if y < 3]
            if len(cpos) < 5 or len(cneg) < 10:
                continue
            pos, neg = cpos, cneg
        else:
            pos, neg = [r for r, y in lab if y >= 3], [r for r, y in lab if y < 3]
        k = min(len(pos), per_event // 2)
        jobs.append((g, [r['path'] for r in spread(pos, k) + spread(neg, per_event - k)]))
    total, done, t0 = sum(len(p) for _, p in jobs), 0, time.time()
    P.log(f'VLM ({vlm_id}): {len(jobs)} {"clean " if clean_only else ""}events, {total} photos')
    v = P.open_vlm()
    try:
        for i, (g, paths) in enumerate(jobs):
            out = cache_file(g, 'vlm')
            old = load_cache(g, 'vlm')
            have = ({p: {n: a[n] for n in NAMES} for p, a in old['answers'].items()}
                    if old and answers_fit(old, vlm_id) else {})
            ask = [p for p in paths if p not in have]
            if ask:
                have.update((p, dict(zip(NAMES, a))) for p, a in zip(ask, v.ask(ask, QUESTIONS)))
                save(dict(vlm_id=vlm_id, questions=QUESTIONS, answers=have), out)
            done += len(paths)
            rate = done / max(time.time() - t0, 1)
            P.log(f'[{i + 1}/{len(jobs)}] {done}/{total} photos, ~{(total - done) / max(rate, 1e-9) / 60:.0f} min left')
    finally:
        v.close()


# ---------------------------------------------------------------- training

def dataset(lib=None):
    """Labelled photos, grouped by event: (rows, y, group key). Ratings are today's, not the cache's."""
    folders, stars, ratings, sources, liked, curated = lib or library()
    rated_dirs = {os.path.dirname(k) for k in ratings}  # folders whose ratings the scan read in full (None: unrated)
    rows, ys, gs = [], [], []
    for g, ds in sorted(curated.items()):
        grp = []
        ans = load_cache(g, 'vlm')
        for d in ds:
            if part := load_cache(d):
                for r in cast(part, np.float32):
                    if ans and answers_fit(ans) and r['path'] in ans['answers']:
                        r['vlm_all'] = ans['answers'][r['path']]
                    if os.path.normcase(os.path.dirname(r['path'])) in rated_dirs:
                        r['rating'] = ratings.get(os.path.normcase(r['path']))
                grp += [r for r in part if not r['junk']]
        for r, y in harvest(grp, stars, sources):
            rows.append(r), ys.append(y), gs.append(g)
    add_allure(rows)
    return rows, np.array(ys, float), np.array(gs)


def _event_slices(y, groups):
    """Precomputed (idx_array, pos_bool_mask) per event with >= 5 liked and >= 10 others."""
    ug, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    starts = np.searchsorted(inv[order], np.arange(len(ug)))
    ends = np.append(starts[1:], len(order))
    out = []
    for s, e in zip(starts, ends):
        idx = order[s:e]
        pos = y[idx] >= 3
        if pos.sum() >= 5 and (~pos).sum() >= 10:
            out.append((idx, pos))
    return out


def event_metrics(pred, y, groups):
    """Mean within-event AUC (liked vs the rest) over events with >= 5 liked and >= 10 others."""
    slices = _event_slices(y, groups)
    out = [roc_auc_score(pos, pred[idx]) for idx, pos in slices]
    return dict(auc=np.mean(out) if out else np.nan, n=len(out))


def _burst_pairs(y, rows, groups):
    """Index arrays (pi, pj) of all same-event (liked, non-liked) pairs within 30 s."""
    pi_list, pj_list = [], []
    times = np.array([r['time'] for r in rows], float)
    ug, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    starts = np.searchsorted(inv[order], np.arange(len(ug)))
    ends = np.append(starts[1:], len(order))
    for s, e in zip(starts, ends):
        idx = order[s:e]
        pos = y[idx] >= 3
        L, U = idx[pos], idx[~pos]
        if not len(L) or not len(U):
            continue
        tl = times[L]
        U_s = U[np.argsort(times[U])]
        tu_s = times[U_s]
        lo = np.searchsorted(tu_s, tl - 30.0, side='left')
        hi = np.searchsorted(tu_s, tl + 30.0, side='right')
        for i, a, b in zip(L, lo, hi):
            if b > a:
                pi_list.append(np.full(b - a, i, np.intp))
                pj_list.append(U_s[a:b])
    if not pi_list:
        return np.empty(0, np.intp), np.empty(0, np.intp)
    return np.concatenate(pi_list), np.concatenate(pj_list)


def _score_pairs(pred, pi, pj):
    if not len(pi):
        return np.nan, 0
    diff = pred[pi] - pred[pj]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0))), len(pi)


def burst_metric(pred, y, rows, groups):
    """How often a liked photo outscores a frame shot within 30 s of it, in the same event: the
    which-frame-of-the-burst choice."""
    pi, pj = _burst_pairs(y, rows, groups)
    return _score_pairs(pred, pi, pj)


def centred(X, groups):
    if not len(X):
        return X.copy()
    from scipy.sparse import csr_matrix
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    G = csr_matrix((np.ones(len(inv), dtype=X.dtype), (inv, np.arange(len(inv)))), shape=(len(cnt), len(inv)))
    return X - ((G @ X) / cnt[:, None].astype(X.dtype))[inv]


def train():
    import lightgbm as lgb
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    lib = library()
    stars = lib[1]
    rows, y, groups = dataset(lib)
    liked = (y >= 3).astype(int)
    P.log(f'{len(y)} labelled photos in {len(np.unique(groups))} events: {liked.sum()} liked, '
          f'{(y == 2).sum()} kept, {(y <= 1).sum()} rejected/low')
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]  # event-balanced: a 400-photo shoot mustn't outvote ten small ones
    w[np.isin(groups, clean_events(rows, y, groups, stars)[1])] *= CLEAN_WEIGHT
    w *= len(w) / w.sum()
    F = P.taste_features(rows)
    folds = list(GroupKFold(5).split(y, y, groups))

    def report(name, pred):
        m = event_metrics(pred, y, groups)
        b, nb = burst_metric(pred, y, rows, groups)
        P.log(f'{name:44s} AUC {m["auc"]:.3f} ({m["n"]} events)  burst {b:.3f} ({nb})')
        return dict(m, burst=b)

    ens = sum(P.zgroup([r[k] for r in rows], groups) for k in ('aesthetic', 'nima', 'musiq'))
    report('aesthetic ensemble (no training)', ens)
    report('FGAesQ alone (no training)', P.zgroup([r['fgaes'] for r in rows], groups))
    report('aesthetic ensemble + FGAesQ', ens + P.zgroup([r['fgaes'] for r in rows], groups))

    # Feature sets, same data and folds. 'scal' with/without FGAesQ; optional appeal sims and person crop.
    pca = PCA(64, random_state=0).fit(F['emb'])
    pca_crop = PCA(32, random_state=0).fit(F['crop'][F['crop_ok'] > 0]) if (F['crop_ok'] > 0).sum() > 100 else None
    GB = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=1.0,
              class_weight='balanced', random_state=0)
    variants = [('today: SigLIP + genre + scalars', dict(scal_names=[k for k in P.SCAL if k != 'fgaes'], blocks=())),
                ('+ FGAesQ', dict(scal_names=P.SCAL, blocks=())),
                ('+ FGAesQ + appeal sims', dict(scal_names=P.SCAL, blocks=('traits',))),
                ('+ FGAesQ + appeal sims + person crop', dict(scal_names=P.SCAL, blocks=('traits', 'crop')))]
    best = None
    for name, spec in variants:
        if 'crop' in spec['blocks'] and pca_crop is None:
            continue
        names = spec['scal_names']
        median = P.taste_scalars(F['scal'][:, [P.SCAL.index(k) for k in names]], None, names)[1]
        bundle = dict(spec, pca=pca, pca_crop=pca_crop, scal_median=median)
        X = centred(P.taste_inputs(F, bundle), groups)  # centred per event, as the picker centres per run
        oof = np.zeros(len(y))
        for tr, te in folds:
            oof[te] = HistGradientBoostingClassifier(**GB).fit(X[tr], liked[tr], sample_weight=w[tr]).decision_function(X[te])
        m = report(f'gb {name}', oof)
        if best is None or m['auc'] > best[0]['auc'] + 0.002:  # extra blocks must earn their keep
            best = (m, name, bundle, X, oof)
    m, name, bundle, X, oof = best
    def ranker_fit(tr):  # LightGBM wants rows sorted by query (event), with each query's size
        tr = tr[np.argsort(groups[tr], kind='stable')]
        return lgb.LGBMRanker(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=60,
                              reg_lambda=1.0, verbose=-1).fit(
            X[tr], y[tr].clip(0, 5).astype(int), group=np.unique(groups[tr], return_counts=True)[1])
    kinds = {'gb': (m, oof)}
    rank_oof = np.zeros(len(y))  # same features, a ranking objective within each event
    for tr, te in folds:
        rank_oof[te] = ranker_fit(tr).predict(X[te])
    kinds['lambdarank'] = (report(f'lambdarank {name}', rank_oof), rank_oof)

    # Optional full 1152-dim linear probe on event-centered SigLIP (PCA-64 discards fine semantic directions).
    # Evaluated strictly out-of-fold and kept only if blending measurably lifts AUC + burst win-rate.
    from sklearn.linear_model import LogisticRegression
    emb_c = centred(F['emb'].astype(np.float32), groups)
    lp_oof = np.zeros(len(y))
    for tr, te in folds:
        lp_oof[te] = LogisticRegression(C=0.2, max_iter=1000, class_weight='balanced', random_state=0).fit(
            emb_c[tr], liked[tr], sample_weight=w[tr]).decision_function(emb_c[te])
    report('linear probe (full 1152-d SigLIP)', lp_oof)

    # Picker's score weights and questions for each model, tuned on clean events, taste out-of-fold. The
    # model is chosen there too, on score AUC + your frame of a burst: your own stars are the labels to
    # trust, and on my library the two models' full-library numbers differ by less than their noise.
    tuned = {k: tune(rows, y, groups, o, stars) for k, (_, o) in kinds.items()}
    merit = lambda k: (tuned[k][1]['score_auc'] + tuned[k][1]['burst'] if tuned[k][0]
                       else kinds[k][0]['auc'] + kinds[k][0]['burst'])
    kind = max(kinds, key=merit)
    (m, oof), (W_tuned, clean) = kinds[kind], tuned[kind]

    # Test blending the full 1152-dim linear probe with the winning tree model (strictly OOF per event).
    best_alpha, best_blend_oof, best_merit = 0.0, oof, merit(kind)
    for alpha in (0.15, 0.25, 0.35, 0.5):
        blended = (1.0 - alpha) * P.zgroup(oof, groups) + alpha * P.zgroup(lp_oof, groups)
        t_b = tune(rows, y, groups, blended, stars)
        bm = event_metrics(blended, y, groups)
        bb = burst_metric(blended, y, rows, groups)[0]
        b_merit = (t_b[1]['score_auc'] + t_b[1]['burst']) if t_b[0] else (bm['auc'] + bb)
        if b_merit > best_merit + 0.002:  # must earn its keep
            best_alpha, best_blend_oof, best_merit = alpha, blended, b_merit
            W_tuned, clean = t_b
            m = report(f'{kind} + {int(alpha * 100)}% 1152-d linear probe', blended)
    oof = best_blend_oof
    linear_probe = None
    if best_alpha > 0.0:
        linear_probe = LogisticRegression(C=0.2, max_iter=1000, class_weight='balanced', random_state=0).fit(
            emb_c, liked, sample_weight=w)
    P.log(f'taste model: {kind} {name}' + (f' + {int(best_alpha * 100)}% linear probe' if best_alpha > 0 else ''))
    model = ranker_fit(np.arange(len(y))) if kind == 'lambdarank' else HistGradientBoostingClassifier(**GB).fit(X, liked, sample_weight=w)
    # Out-of-fold scores, for looking at what the model gets wrong (its top-scored rejects, low-scored picks).
    save(dict(paths=[r['path'] for r in rows], y=y, groups=groups, oof=oof), os.path.join(CACHE, 'oof.pkl'))
    ver = 5 if linear_probe is not None else 4
    spec = dict(version=ver, name=f'{kind} {name}' + (' + linear1152' if linear_probe is not None else ''),
                auc=m['auc'], cv=m, n=len(y), clean=clean, trained=datetime.now().isoformat(timespec='minutes'))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'taste_model.pkl')
    if os.environ.get('PICKER_TRAIN_ONLY'):  # a dry run must never replace the real model
        out = os.path.join(CACHE, 'taste_model.dry-run.pkl')
    elif os.path.exists(out):  # keep the previous model next to it, in case the new one disappoints
        os.replace(out, out.replace('.pkl', '.previous.pkl'))
    keep = dict(bundle, spec=spec, model=model)
    if linear_probe is not None:
        keep['linear_probe'] = linear_probe
        keep['probe_blend'] = best_alpha
    if W_tuned:
        keep['W'] = W_tuned
    save(keep, out)
    P.log(f'saved {out}: {spec["name"]}, AUC {m["auc"]:.3f}'
          + ('; score weights tuned on clean events' if W_tuned else '; hand-set score weights kept'))


def clean_events(rows, y, groups, stars):
    """Events whose liked photos are your starred or rated camera originals: (liked-and-clean mask, events)."""
    clean = np.array([y_ >= 3 and (os.path.normcase(r['path']) in stars or (r['rating'] or 0) >= 3)
                      and not P.human_pick(r['path']) for r, y_ in zip(rows, y)])
    ug, inv = np.unique(groups, return_inverse=True)
    ev = ug[(np.bincount(inv, weights=clean) >= 5) & (np.bincount(inv, weights=(y < 3)) >= 10)].tolist()
    return clean, ev


def tune(rows, y, groups, taste_oof, stars):
    """Score weights and VLM questions for this model, chosen on clean events: ones whose liked photos are
    your starred or rated camera originals. Export-labelled events are too noisy to tune on (every signal
    sits near 0.55 there), and a free fit of all ~23 terms learned content (people or not) with backwards
    signs (rewarding blinks). So: a small grid over the weights that matter. Returns (W, report)."""
    import itertools
    clean, ev = clean_events(rows, y, groups, stars)
    keep = np.isin(groups, ev) & ((y < 3) | clean) & np.array(['vlm_all' in r for r in rows])
    if len(ev) < 10:
        P.log(f'tuning: only {len(ev)} clean events; keeping hand-set weights')
        return None, {}
    if not keep.any():
        P.log('tuning: no VLM answers for the current questions (run the vlm step first); keeping hand-set weights')
        return None, {}
    idx = np.where(keep)[0]
    R, Y, G = [rows[i] for i in idx], y[idx], groups[idx]
    terms = {}
    for g in np.unique(G):  # picker's terms, computed per event as picker computes them per run
        ii = np.where(G == g)[0]
        rs = [R[i] for i in ii]
        for r in rs:
            r['vlm'] = P.vlm_answers(r, r['vlm_all'])
        t = dict(P.score_terms(rs), **P.vlm_terms(rs), taste=P.z(taste_oof[idx][ii]))
        for k, v in t.items():
            terms.setdefault(k, np.zeros(len(Y)))[ii] = v
    events = np.unique(G)
    ev_slices = _event_slices(Y, G)
    pi, pj = _burst_pairs(Y, R, G)

    auc = lambda s: float(np.mean([roc_auc_score(pos, s[ii]) for ii, pos in ev_slices])) if ev_slices else np.nan
    burst = lambda s: _score_pairs(s, pi, pj)[0]  # your frame over the ones shot within 30 s of it

    tuned = ('taste', 'fgaes', 'aesthetic', 'allure', 'vlm')
    base = (sum((P.W.get(k, 0.0) * v for k, v in terms.items() if not k.startswith('probe_') and k not in tuned + ('rated',)),
                np.zeros(len(Y)))
            + sum((P.W['probe'] * wt * terms['probe_' + n] for n, _, _, wt in P.PROBES), np.zeros(len(Y))))
    T_tuned = [terms[k] for k in tuned]

    def total(*w):
        return base + sum(w_ * t_ for w_, t_ in zip(w, T_tuned))
    # allure starts at 0.5, not 0: I want it counted, and my stars come mostly from older folders, few of
    # them con shoots.
    grid = []
    for w in itertools.product((2.5, 3.5, 5.0, 7.0), (0.0, 0.5, 1.0), (0.0, 0.5, 1.5), (0.5, 1.0, 1.5, 2.5), (0.75, 1.5)):
        s = total(*w)
        a_, b_ = auc(s), burst(s)
        grid.append((a_ + b_, a_, b_, w))
    # Near-ties (within 0.003) go to the setting that keeps the most FGAesQ + aesthetic + allure weight:
    # my clean events are mostly older starred folders, so hedge for con shoots, where those help.
    top = max(g[0] for g in grid)
    _, a, b, w = max((g for g in grid if g[0] >= top - 0.003), key=lambda g: (sum(g[3][1:4]), g[0]))
    now = total(*(P.W[k] for k in tuned))
    P.log(f'score weights on {len(events)} clean events: ' + ', '.join(f'{k} {w_}' for k, w_ in zip(tuned, w))
          + f' -> AUC {a:.3f}, burst {b:.3f} (hand-set {auc(now):.3f} / {burst(now):.3f}; taste alone {auc(terms["taste"]):.3f})')
    return dict(zip(tuned, w)), dict(events=len(events), score_auc=a, burst=b, taste_auc=auc(terms['taste']))


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd not in ('all', 'extract', 'vlm', 'train', 'clean'):
        sys.exit(__doc__)
    if cmd == 'clean':
        import shutil
        shutil.rmtree(CACHE, ignore_errors=True)
    for step in ('extract', 'vlm', 'train'):
        if cmd in (step, 'all'):
            globals()[step]()
