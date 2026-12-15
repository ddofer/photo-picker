"""Comprehensive unit & integration tests for photo-picker upgrades (CPU-only, zero GPU impact)."""
import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

import llm_roundup
import picker as P
import train_taste as T


def _unit(v):
    return v / np.linalg.norm(v)


def _row(t, emb, sharp=500.0, **kw):
    r = dict(
        path=f'img_{t}.jpg', time=float(t), emb=emb.astype(np.float32),
        genre_sim=np.zeros(len(P.GENRES), np.float32),
        trait_sim=np.zeros(len(P.TRAITS), np.float32),
        sharp=sharp, contrast=50.0, entropy=7.0, colorfulness=30.0, clipped=0.0,
        n_faces=0, n_main=0, face_area=0.0, face_sharp=None, eye_focus=None,
        face_lum=None, face_lum_min=None, face_lum_med=None,
        eyes_open=None, eyes_open_min=None, eyes_open_med=None, n_eyes=0,
        smile=None, gaze=None, yaw=None, face_box=None,
        aesthetic=5.0, nima=5.0, musiq=5.0, fgaes=5.0, allure=0.0,
        genre='street', exposure=1 / 250, focal=50.0, fnumber=2.0, iso=200.0,
        aspect=1.5, hour=12, rating=None, edited=False, junk=False, non_photo=False,
        scene=0, event=0,
    )
    r.update(kw)
    return r


class TestUpgrades(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self._saved_W = dict(P.W)
        # Avoid invoking external exiftool.exe inside isolated unit tests
        self._orig_exif_exe = P.exiftool_exe
        P.exiftool_exe = lambda: None

    def tearDown(self):
        P.W.clear()
        P.W.update(self._saved_W)
        P.exiftool_exe = self._orig_exif_exe

    def test_subsec_and_xmp_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = os.path.join(td, 'a.jpg'), os.path.join(td, 'b.jpg')
            for path, ss in ((p1, '05'), (p2, '5')):
                ex = Image.Exif()
                ex.get_ifd(0x8769)[36867] = '2026:06:01 12:00:00'
                ex.get_ifd(0x8769)[0x9291] = ss
                Image.new('RGB', (120, 80)).save(path, exif=ex)
            with open(os.path.join(td, 'a.xmp'), 'w', encoding='utf-8') as f:
                f.write('<x:xmpmeta><rdf:Description xmp:Rating="-1"/></x:xmpmeta>')
            with open(p2 + '.xmp', 'w', encoding='utf-8') as f:
                f.write("<x:xmpmeta><xap:Rating>4</xap:Rating></x:xmpmeta>")
            with Image.open(p1) as im1, Image.open(p2) as im2:
                m1, m2 = P.read_meta(im1, p1), P.read_meta(im2, p2)
            self.assertAlmostEqual(m2['time'] - m1['time'], 0.45, places=5)
            self.assertEqual(m1['rating'], -1)
            self.assertEqual(m2['rating'], 4)
            # quick_rating(fallback=False) parity
            self.assertEqual(P.quick_rating(p1, fallback=False), -1)
            self.assertEqual(P.quick_rating(p2, fallback=False), 4)
            self.assertEqual(P.quick_rating(p2), 4)

    def test_high_iso_noise_robust_focus(self):
        sharp_img = np.full((600, 800, 3), 128, np.uint8)
        for _ in range(300):
            x, y = self.rng.integers(0, 800), self.rng.integers(0, 600)
            c = int(self.rng.integers(0, 255))
            cv2.rectangle(sharp_img, (int(x), int(y)),
                          (int(x + self.rng.integers(5, 60)), int(y + self.rng.integers(5, 60))), (c, c, c), -1)
        blurred = cv2.GaussianBlur(sharp_img, (0, 0), 2.5)
        noisy_blur = np.clip(blurred.astype(np.float32) + self.rng.normal(0, 12.0, blurred.shape), 0, 255).astype(np.uint8)
        noisy_sharp = np.clip(sharp_img.astype(np.float32) + self.rng.normal(0, 10.0, sharp_img.shape), 0, 255).astype(np.uint8)
        self.assertLess(P.measure(noisy_blur)['sharp'], P.BLUR)
        self.assertGreater(P.measure(noisy_sharp)['sharp'], P.BLUR)

    def test_anchor_bounded_scenes(self):
        # Gradual pan: consecutive pairs >= 0.92, but start->end drifts to ~0.70 -> must split!
        a = _unit(self.rng.normal(size=64))
        b = _unit(self.rng.normal(size=64))
        b = _unit(b - (b @ a) * a)
        rows = []
        for i in range(10):
            theta = (i / 9.0) * (np.pi / 3.0)  # cos(60 deg) = 0.50 at end, step cos ~0.99
            emb = _unit(np.cos(theta) * a + np.sin(theta) * b)
            rows.append(_row(i * 5, emb))
        n = P.scenes(rows, gap=30, sim=0.90)
        self.assertGreaterEqual(n, 2)

    def test_parse_topk(self):
        self.assertEqual(P.parse_topk(None, 234, 200), 117)
        self.assertEqual(P.parse_topk(None, 500, 400), 250)
        self.assertEqual(P.parse_topk(None, 1000, 600), 333)
        self.assertEqual(P.parse_topk(None, 3000, 1200), 450)
        self.assertEqual(P.parse_topk('25%', 2000, 400), 100)
        self.assertEqual(P.parse_topk('50', 2000, 400), 50)
        self.assertEqual(P.parse_topk('0', 2000, 400), 0)

    def test_candidates_and_vlm_terms_unbiased(self):
        # 1) Small shoot with alt_margin drops hopeless burst reject, keeps close alt & singleton scene
        e1, e2 = _unit(self.rng.normal(size=16)), _unit(self.rng.normal(size=16))
        g1 = [_row(0, e1, scene=0, score=5.0), _row(1, e1, scene=0, score=4.7), _row(2, e1, scene=0, score=-5.0)]
        g2 = [_row(100, e2, scene=1, score=1.0)]
        got = P.candidates([g1, g2], cap=10, alt_margin=1.5)
        self.assertIn(g1[0], got)
        self.assertIn(g2[0], got)
        self.assertIn(g1[1], got)
        self.assertNotIn(g1[2], got)

        # 2) Huge shoot (> cap scenes): reserves burst-alt slots AND represents small outing
        order = []
        for s in range(30):
            ev = 0 if s < 25 else 1
            emb = _unit(self.rng.normal(size=16))
            h = _row(s * 10, emb, scene=s, event=ev, score=10.0 - s * 0.2)
            alt = _row(s * 10 + 1, emb, scene=s, event=ev, score=9.95 - s * 0.2)
            order.append([h, alt])
        got_big = P.candidates(order, cap=15, alt_margin=1.5)
        self.assertEqual(len(got_big), 15)
        self.assertTrue(any(r['event'] == 1 for r in got_big))
        self.assertTrue(any(r is g[1] for g in order for r in got_big))

        # 3) vlm_terms lead-frame centering: 9 low-scoring alternates in scene 0 must not skew rating mean
        cands = [_row(0, e1, scene=0, score=5.0, vlm={'rating': 4.0, 'light': 0.8}),
                 _row(10, e2, scene=1, score=4.0, vlm={'rating': 2.0, 'light': 0.2})]
        for k in range(1, 9):
            cands.append(_row(k, e1, scene=0, score=1.0, vlm={'rating': 1.0, 'light': 0.1}))
        vt = P.vlm_terms(cands)
        # Reference mean over scene leads (4.0, 2.0) is 3.0 -> lead 0 is +1.0, lead 1 is -1.0!
        self.assertAlmostEqual(vt['vlm'][0], 1.0, places=5)
        self.assertAlmostEqual(vt['vlm'][1], -1.0, places=5)
        self.assertAlmostEqual(vt['probe_light'][0], 0.3, places=5)

    def test_burst_ties_and_pareto_close_calls(self):
        e1, e2 = _unit(self.rng.normal(size=16)), _unit(self.rng.normal(size=16))
        h1 = _row(0, e1, scene=0, final=5.0, smile=0.1, eyes_open=0.9)
        a1 = _row(1, e1, scene=0, final=4.9, smile=0.2, eyes_open=0.9)  # score tie
        h2 = _row(50, e2, scene=1, final=4.5, smile=0.1, eyes_open=0.9)
        a2 = _row(51, e2, scene=1, final=4.2, smile=0.8, eyes_open=0.9)  # Pareto smile win
        a2_blink = _row(52, e2, scene=1, final=4.49, smile=0.9, eyes_open=0.1)  # blinker excluded!
        h1['pick'], h1['rank'] = True, 1
        h2['pick'], h2['rank'] = True, 2
        order = [[h1, a1], [h2, a2_blink, a2]]
        added = P.apply_burst_ties(order, [h1, h2], max_share=1.0)
        self.assertEqual(len(added), 2)
        self.assertEqual((h1['tie'], a1['tie'], a1['rank']), ('a', 'b', 1))
        self.assertEqual((h2['tie'], a2['tie'], a2['rank']), ('a', 'b', 2))
        self.assertFalse(a2_blink.get('pick'))

    def test_group_normalization_smile_non_photo_and_stars(self):
        e = _unit(self.rng.normal(size=16))
        rows = [
            _row(0, e, genre='people', n_main=5, n_faces=5, aesthetic=4.0, nima=4.0, musiq=4.0, smile=0.8, eyes_open=0.9),
            _row(1, e, genre='people', n_main=5, n_faces=5, aesthetic=3.0, nima=3.0, musiq=3.0, smile=0.1, eyes_open=0.9),
            _row(2, e, genre='people', n_main=1, n_faces=1, aesthetic=7.0, nima=7.0, musiq=7.0, smile=0.1, eyes_open=0.9),
            _row(3, e, genre='people', n_main=1, n_faces=1, aesthetic=5.5, nima=5.5, musiq=5.5, non_photo=True),
            _row(4, e, genre='people', n_main=1, n_faces=1, aesthetic=5.5, nima=5.5, musiq=5.5, stars=5),
        ]
        P.score(rows)
        self.assertGreater(rows[0]['score'], rows[1]['score'])  # better group + smile wins
        self.assertLess(rows[3]['score'], rows[4]['score'])     # non-photo demoted, review stars boosted
        self.assertIn('non-photo', P.flags(rows[3]))
        self.assertIn('parts', rows[0])

    def test_feature_cache_roundtrip_and_clear_output(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = os.path.join(td, 'src'), os.path.join(td, 'out')
            os.makedirs(src), os.makedirs(out)
            p1, p2 = os.path.join(src, 'p1.jpg'), os.path.join(src, 'p2.jpg')
            Image.new('RGB', (100, 80), (50, 90, 130)).save(p1)
            Image.new('RGB', (100, 80), (130, 90, 50)).save(p2)
            e1, e2 = _unit(self.rng.normal(size=1152)), _unit(self.rng.normal(size=1152))
            r1 = _row(1000, e1, path=p1, face_box=(10, 20, 30, 40), face_box_norm=[0.1, 0.2, 0.3, 0.4])
            r2 = _row(1005, e2, path=p2)
            P.save_feature_cache(out, [r1, r2], need_crop=False)
            self.assertTrue(os.path.isfile(os.path.join(out, P.FEATURE_CACHE)))
            # clear_output must NOT delete picker_cache.npz!
            P.save_state(out, dict(photos=[dict(file='001_p1.jpg')]))
            open(os.path.join(out, '001_p1.jpg'), 'w').close()
            P.clear_output(out)
            self.assertTrue(os.path.isfile(os.path.join(out, P.FEATURE_CACHE)))
            self.assertFalse(os.path.isfile(os.path.join(out, '001_p1.jpg')))
            # Fresh sidecar rating is picked up even on cache hit!
            with open(os.path.join(src, 'p1.xmp'), 'w', encoding='utf-8') as f:
                f.write('<x:xmpmeta><rdf:Description xmp:Rating="5"/></x:xmpmeta>')
            got = P.embed_cached([p1, p2], out, need_crop=False)
            self.assertEqual(len(got), 2)
            self.assertEqual(got[0]['rating'], 5)
            self.assertAlmostEqual(float(got[0]['emb'] @ e1), 1.0, places=2)
            self.assertEqual(got[0]['face_box'], (10, 20, 30, 40))

    def test_existing_v4_taste_model_compat(self):
        bundle = P.load_taste_model()
        if bundle is None:
            self.skipTest('No taste_model.pkl on disk')
        self.assertIn(bundle['spec']['version'], (4, 5))
        rows = [_row(i, _unit(self.rng.normal(size=1152))) for i in range(4)]
        preds = P.taste_predict(bundle, rows)
        self.assertEqual(len(preds), 4)
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_apply_edits_swap_and_llm_sanitizer(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = os.path.join(td, 'src'), os.path.join(td, 'out')
            os.makedirs(src), os.makedirs(out)
            t0 = datetime(2026, 10, 3, 12).timestamp()
            photos = []
            for i in range(4):
                path = os.path.join(src, f'p{i}.jpg')
                Image.new('RGB', (200, 150), (50 * i, 100, 150)).save(path)
                photos.append(dict(path=path, scene=i // 2, time=t0 + i * 5, genre='cosplay',
                                   final=5.0 - i, pick=(i in (0, 2)), close_call=(i in (0, 1))))
                if i in (0, 2):
                    rk = 1 if i == 0 else 2
                    photos[-1].update(rank=rk, file=P.out_name(rk, path), caption=f'cap{i}', written=f'cap{i}')
                    P.export(path, os.path.join(out, photos[-1]['file']), '')
            P.save_state(out, dict(photos=photos, watermark=''))
            pack = P.agent_pack(out, max_bench=10)
            self.assertTrue(any('ties-01.jpg' in s for s in pack['sheets']))
            edits = os.path.join(td, 'edits.json')
            with open(edits, 'w', encoding='utf-8') as f:
                json.dump(dict(swap={'0': 1}), f)
            P.apply_edits(out, edits, tag_originals=False)
            st = P.load_state(out)
            self.assertFalse(st['photos'][0]['pick'])
            self.assertTrue(st['photos'][1]['pick'])
            self.assertEqual(st['photos'][1]['rank'], 1)
            self.assertEqual(st['photos'][1]['caption'], 'cap0')

            # LLM sanitizer tests
            st['photos'][3]['stars'] = -1
            clean = llm_roundup.sanitize_edits(
                dict(drop=[2, 999], add=[3, 0], swap={'1': 3}, captions={'0': 'Good shot', '999': 'bad'}),
                st['photos'], P.rejected)
            self.assertEqual(clean['add'], [0])  # rejected id 3 blocked!
            self.assertEqual(clean['swap'], {})  # swap to rejected id 3 blocked!
            self.assertEqual(clean['drop'], [2])
            self.assertEqual(clean['captions'], {'0': 'Good shot'})
            # Mass-drop safety guard
            many = [dict(pick=True) for _ in range(10)]
            with self.assertRaises(RuntimeError):
                llm_roundup.sanitize_edits(dict(drop=list(range(8)), add=[]), many, P.rejected)

    def test_async_review_server_endpoints(self):
        # Launch real serve() on 127.0.0.1 in a thread (mocking webbrowser.open) and hit all API endpoints.
        with tempfile.TemporaryDirectory() as td:
            src, out = os.path.join(td, 'src'), os.path.join(td, 'out')
            os.makedirs(src), os.makedirs(out)
            e0, e1 = _unit(self.rng.normal(size=1152)), _unit(self.rng.normal(size=1152))
            paths = []
            for i in range(3):
                p = os.path.join(src, f'img{i}.jpg')
                Image.new('RGB', (200, 150), (40 * i, 80, 120)).save(p)
                paths.append(p)
            P.save_feature_cache(out, [_row(0, e0, path=paths[0]), _row(1, e0, path=paths[1]), _row(50, e1, path=paths[2])])
            photos = [
                dict(path=paths[0], scene=0, event=0, time=100.0, genre='street', final=5.0, pick=True, rank=1, file='001_img0.jpg'),
                dict(path=paths[1], scene=0, event=0, time=101.0, genre='street', final=4.9, pick=False),
                dict(path=paths[2], scene=1, event=0, time=200.0, genre='street', final=3.0, pick=False),
            ]
            P.export(paths[0], os.path.join(out, '001_img0.jpg'), '')
            P.save_state(out, dict(folder=src, n_total=3, n_scenes=2, watermark='', size=0, photos=photos))

            # Capture port via patched webbrowser.open without actually opening a browser
            opened = []
            real_open = P.webbrowser.open
            P.webbrowser.open = lambda u: opened.append(u)
            # Run serve() briefly via a tiny wrapper that exposes shutdown
            from http.server import ThreadingHTTPServer
            srv_ref = []
            real_init = ThreadingHTTPServer.__init__
            def spy_init(self_srv, *a, **kw):
                real_init(self_srv, *a, **kw)
                srv_ref.append(self_srv)
            ThreadingHTTPServer.__init__ = spy_init
            t = threading.Thread(target=P.serve, args=(out, False), daemon=True)
            t.start()
            try:
                for _ in range(50):
                    if opened and srv_ref:
                        break
                    time.sleep(0.05)
                self.assertTrue(opened, 'server started')
                port = srv_ref[0].server_port

                def req(method, path, body=None, host=None):
                    c = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
                    hdrs = {'Host': host or f'127.0.0.1:{port}'}
                    if body is not None:
                        hdrs['Content-Type'] = 'application/json'
                    c.request(method, path, json.dumps(body) if body is not None else None, hdrs)
                    r = c.getresponse()
                    data = r.read()
                    c.close()
                    return r.status, data

                # DNS rebinding guard
                st_code, _ = req('GET', '/api/state', host='evil.example.com')
                self.assertEqual(st_code, 403)
                # State has_cache
                st_code, data = req('GET', '/api/state')
                self.assertEqual(st_code, 200)
                st = json.loads(data)
                self.assertTrue(st['has_cache'])
                # Keep second frame in burst -> assigns a/b ties
                st_code, data = req('POST', '/api/keep', dict(id=1, keep=True))
                self.assertEqual(st_code, 200)
                st = json.loads(data)
                self.assertEqual((st['updated']['0']['tie'], st['updated']['1']['tie']), ('a', 'b'))
                # Live reselect preview (no disk change)
                st_code, data = req('POST', '/api/reselect', dict(topk='2', diversity=1.0, burst_ties=False, apply=False))
                self.assertEqual(st_code, 200)
                prev = json.loads(data)
                self.assertEqual(prev['count'], 2)
                # Rapid ratings
                for s_val in (3, 4, 5):
                    st_code, _ = req('POST', '/api/rate', dict(id=0, stars=s_val))
                    self.assertEqual(st_code, 200)
                # Wait for async worker to flush
                for _ in range(40):
                    _, sdata = req('GET', '/api/status')
                    if not json.loads(sdata)['syncing']:
                        break
                    time.sleep(0.05)
                disk_files = sorted(f for f in os.listdir(out) if f.endswith('.jpg'))
                self.assertEqual(disk_files, ['001a_img0.jpg', '001b_img1.jpg'])
                # Export subset
                st_code, data = req('POST', '/api/export-subset', dict(count=1, size=100))
                self.assertEqual(st_code, 200)
                sub = json.loads(data)
                self.assertEqual(sub['count'], 1)
                self.assertTrue(os.path.isdir(sub['dir']))
                # Audit regression: bad inputs must return 400, never 500
                st_code, _ = req('POST', '/api/reselect', dict(topk='%', diversity=1.0, apply=False))
                self.assertEqual(st_code, 400)
                st_code, _ = req('POST', '/api/reselect', dict(topk='0%', diversity=1.0, apply=False))
                self.assertEqual(st_code, 400)
                st_code, _ = req('POST', '/api/undo', dict(patch=[dict(id=0, pick=True, stars=99)]))
                self.assertEqual(st_code, 400)
                st_code, _ = req('POST', '/api/rate', [])
                self.assertEqual(st_code, 400)
            finally:
                P.webbrowser.open = real_open
                ThreadingHTTPServer.__init__ = real_init
                if srv_ref:
                    srv_ref[0].shutdown()
                t.join(timeout=5)

    def test_audit_regressions(self):
        # 1) parse_topk rejects 0% / >100%
        with self.assertRaises(ValueError):
            P.parse_topk('0%', 100, 50)
        with self.assertRaises(ValueError):
            P.parse_topk('150%', 100, 50)

        # 2) _relabel_scene_ties preserves hero 'a' when 3rd frame added, and cleans up on reject
        same = [
            dict(pick=True, rank=1, tie='a', final=5.0),
            dict(pick=True, rank=1, tie='b', final=4.8),
            dict(pick=True, rank=1, final=4.2),  # newly kept 3rd frame (tie=None)
        ]
        P._relabel_scene_ties(same)
        self.assertEqual([q['tie'] for q in same], ['a', 'b', 'c'])
        same[0]['stars'] = -1  # reject hero 'a'
        same[2]['pick'] = False
        P._relabel_scene_ties(same)
        self.assertNotIn('tie', same[1])  # sole remaining kept frame has no orphaned 'b'

        # 3) Explicit sidecar Rating="0" overrides stale embedded XMP Rating="5"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'cleared.jpg')
            Image.new('RGB', (40, 40)).save(p, xmp=b'<x:xmpmeta><rdf:Description xmp:Rating="5"/></x:xmpmeta>')
            with open(os.path.join(td, 'cleared.xmp'), 'w', encoding='utf-8') as f:
                f.write('<x:xmpmeta><rdf:Description xmp:Rating="0"/></x:xmpmeta>')
            with Image.open(p) as im:
                self.assertIsNone(P.file_rating(im, path=p))
            self.assertIsNone(P.quick_rating(p))
            self.assertIsNone(P.quick_rating(p, fallback=False))

        # 4) llm_roundup JSON decoder with trailing braces, bool guard, picks-before-bench batching
        parsed = llm_roundup.parse_json_response('Here you go:\n{"drop": [1], "notes": "ok"}\nNote: {extra}')
        self.assertEqual(parsed['drop'], [1])
        batches = llm_roundup._group_sheets_by_day(['bench-d1-01.jpg', 'picks-d1-01.jpg', 'ties-01.jpg'])
        self.assertEqual(batches[0][1], ['picks-d1-01.jpg', 'bench-d1-01.jpg'])
        self.assertEqual(batches[1], ('ties', ['ties-01.jpg']))
        photos = [dict(pick=True), dict(pick=False), dict(pick=True)]
        clean = llm_roundup.sanitize_edits(dict(drop=[True], add=[False], swap={'0': 1, '2': 1}), photos, P.rejected)
        self.assertEqual(clean['drop'], [])
        self.assertEqual(clean['add'], [])
        self.assertEqual(len(clean['swap']), 1)  # duplicate target deduplicated
        self.assertEqual(str(llm_roundup.httpx.URL('https://example.com/v1?key=SECRET').copy_with(query=None)), 'https://example.com/v1')

    def test_vlm_tiebreak_bursts(self):
        e1, e2, e3, e4 = (_unit(self.rng.normal(size=16)) for _ in range(4))

        class FakeVlm:
            def __init__(self, responses):
                self.responses = list(responses)
                self.calls = []

            def pick_burst(self, paths, perm_avg=True):
                self.calls.append((list(paths), perm_avg))
                probs = self.responses.pop(0)
                return int(np.argmax(probs)), probs

        # Scene 0: clear runner-up win (0.82 vs 0.18) -> swap in-place, clear close_call
        h0 = _row(0, e1, path='s0_h.jpg', scene=0, final=5.0, eyes_open=0.9)
        a0 = _row(1, e1, path='s0_a.jpg', scene=0, final=4.9, eyes_open=0.9)
        h0['pick'], h0['rank'] = True, 1
        # Scene 1: toss-up (0.46 vs 0.54) -> keep hero & keep close_call
        h1 = _row(10, e2, path='s1_h.jpg', scene=1, final=4.5, eyes_open=0.9)
        a1 = _row(11, e2, path='s1_a.jpg', scene=1, final=4.4, eyes_open=0.9)
        h1['pick'], h1['rank'] = True, 2
        # Scene 2: 3-frame close call -> 3rd frame wins (0.65)
        h2 = _row(20, e3, path='s2_h.jpg', scene=2, final=4.0, eyes_open=0.9)
        a2 = _row(21, e3, path='s2_a.jpg', scene=2, final=3.95, eyes_open=0.9)
        b2 = _row(22, e3, path='s2_b.jpg', scene=2, final=3.90, eyes_open=0.9)
        h2['pick'], h2['rank'] = True, 3
        # Scene 3: user-starred hero (rating=5) -> protected, never even passed to VLM
        h3 = _row(30, e4, path='s3_h.jpg', scene=3, final=3.5, eyes_open=0.9, rating=5)
        a3 = _row(31, e4, path='s3_a.jpg', scene=3, final=3.45, eyes_open=0.9)
        h3['pick'], h3['rank'] = True, 4

        order = [[h0, a0], [h1, a1], [h2, a2, b2], [h3, a3]]
        picks = [h0, h1, h2, h3]
        vlm = FakeVlm([[0.18, 0.82], [0.46, 0.54], [0.15, 0.20, 0.65]])
        swapped, checked = P.vlm_tiebreak_bursts(vlm, order, picks, burst_ties=False)
        self.assertEqual((swapped, checked), (2, 3))
        self.assertEqual(len(vlm.calls), 3)  # scene 3 starred hero skipped
        self.assertEqual(vlm.calls[2][0], ['s2_h.jpg', 's2_a.jpg', 's2_b.jpg'])
        # Scene 0 swapped cleanly, close_call cleared (>=0.80)
        self.assertIs(order[0][0], a0)
        self.assertIs(picks[0], a0)
        self.assertTrue(a0['pick'] and a0['rank'] == 1 and not h0['pick'])
        self.assertEqual(a0['parts']['burst'], 0.82)
        self.assertFalse(a0.get('close_call') or h0.get('close_call'))
        # Scene 1 unchanged, close_call preserved
        self.assertIs(picks[1], h1)
        self.assertTrue(h1.get('close_call'))
        # Scene 2 promoted 3rd frame to rank 3
        self.assertIs(order[2][0], b2)
        self.assertIs(picks[2], b2)
        self.assertTrue(b2['pick'] and b2['rank'] == 3 and not h2['pick'])
        # Scene 3 untouched
        self.assertIs(picks[3], h3)

        # burst_ties=True: swap keeps both frames and relabels winner 'a', former hero 'b'
        ht = _row(40, e1, path='t_h.jpg', scene=4, final=5.0, eyes_open=0.9)
        at = _row(41, e1, path='t_a.jpg', scene=4, final=4.9, eyes_open=0.9)
        ht['pick'], ht['rank'], ht['tie'] = True, 1, 'a'
        at['pick'], at['rank'], at['tie'] = True, 1, 'b'
        t_order, t_picks = [[ht, at]], [ht]
        sw2, ch2 = P.vlm_tiebreak_bursts(FakeVlm([[0.22, 0.78]]), t_order, t_picks, burst_ties=True)
        self.assertEqual((sw2, ch2), (1, 1))
        self.assertIs(t_order[0][0], at)
        self.assertEqual((at['tie'], ht['tie'], at['rank'], ht['rank']), ('a', 'b', 1, 1))
        self.assertTrue(at['pick'] and ht['pick'])

    def test_gguf_vlm_helpers(self):
        import math
        qs = P.questions()
        prompt, grammar, max_toks = P._build_compact_ask_grammar(qs)
        self.assertIn('root ::= [1-5]', grammar)
        self.assertEqual(grammar.count('(" Yes" | " No")'), len(P.PROBES))
        self.assertGreaterEqual(max_toks, len(qs))
        # Single-question grammar
        _, g1, mt1 = P._build_compact_ask_grammar([(P.RATE_Q, 'rate')])
        self.assertEqual((g1, mt1), ('root ::= [1-5]', 1))
        # Logprob parsing (9 tokens: rating expected value + 8 P(Yes))
        fake_lp = [{'token': '4', 'top_logprobs': [
            {'token': '4', 'logprob': math.log(0.7)},
            {'token': '5', 'logprob': math.log(0.3)},
        ]}] + [{'token': ' Yes' if i % 2 == 0 else ' No', 'top_logprobs': [
            {'token': ' Yes', 'logprob': math.log(0.8 if i % 2 == 0 else 0.2)},
            {'token': ' No', 'logprob': math.log(0.2 if i % 2 == 0 else 0.8)},
        ]} for i in range(len(P.PROBES))]
        fake_resp = {'choices': [{'message': {'content': '4 Yes No'}, 'logprobs': {'content': fake_lp}}]}
        vals = P._parse_compact_ask_logprobs(fake_resp, qs)
        self.assertEqual(len(vals), len(qs))
        self.assertAlmostEqual(vals[0], 4.3, places=5)
        self.assertAlmostEqual(vals[1], 0.8, places=5)
        self.assertAlmostEqual(vals[2], 0.2, places=5)
        # Choice logprobs for pick_burst
        c_resp = {'choices': [{'message': {'content': '2'}, 'logprobs': {'content': [{
            'token': '2', 'top_logprobs': [
                {'token': '2', 'logprob': math.log(0.75)},
                {'token': '1', 'logprob': math.log(0.25)},
            ]
        }]}}]}
        p = P._parse_choice_logprobs(c_resp, 2)
        self.assertAlmostEqual(p[0], 0.25, places=5)
        self.assertAlmostEqual(p[1], 0.75, places=5)
        # vlm_key distinguishes GGUF vs HF backends; train_taste.answers_fit checks vlm_id
        k_hf = P.vlm_key(('hf', P.VLM))
        k_gguf = P.vlm_key(('gguf', *P.VLM_GGUF))
        self.assertNotEqual(k_hf, k_gguf)
        saved = dict(vlm_id='gguf:test', questions=T.QUESTIONS,
                     answers={'a.jpg': {n: 0.5 for n in T.NAMES}})
        self.assertTrue(T.answers_fit(saved, 'gguf:test'))
        self.assertFalse(T.answers_fit(saved, 'other:model'))

    def test_exif_locations_create_only(self):
        # Verify exif_locations builds create-only (-wm cg) args and skips RAWs
        seen = []
        real_run = P.run_exiftool
        try:
            P.run_exiftool = lambda args, originals=False: (seen.append((list(args), originals)), True)[1]
            ok = P.exif_locations([
                ('a.jpg', 'Kyoto', 'Japan', 'Gion'),
                ('b.arw', 'Tokyo', 'Japan', ''),
                ('c.jpg', '', '', ''),
            ], originals=True)
            self.assertTrue(ok)
            self.assertEqual(len(seen), 1)
            args, orig = seen[0]
            self.assertTrue(orig)
            self.assertIn('-wm', args)
            self.assertIn('cg', args)
            self.assertIn('-XMP-photoshop:City=Kyoto', args)
            self.assertIn('-XMP-photoshop:Country=Japan', args)
            self.assertIn('-XMP-iptcCore:Location=Gion', args)
            self.assertNotIn('b.arw', args)
            self.assertNotIn('c.jpg', args)
        finally:
            P.run_exiftool = real_run


if __name__ == '__main__':
    unittest.main(verbosity=2)
