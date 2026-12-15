"""Photo culler: group bursts into scenes, keep the best frame of each, rank, and review.

  uv run picker.py <folder>            copy the picks (--topk, default about half) to "<folder> (picker)" on the Desktop
  uv run picker.py --review <folder>   reopen the review page of an earlier run

Stages: CPU technical metrics -> SigLIP embedding + genre + 3 aesthetic predictors (all photos, GPU)
-> scene grouping -> local VLM editor probes on the best candidates -> diversity-aware top-K
-> VLM captions for the picks. Faces: YuNet finds them, MediaPipe reads eyes open / smile / gaze (a shut
pair of eyes costs points). Your taste: taste_model.pkl (train_taste.py: boosted trees on SigLIP, face,
genre, aesthetic and lens features, learned from your stars / picks folders / deletions across the
library; retrain after new curating -- review-page stars/rejects land in the files' ratings for it).

The picks' originals get the caption/keywords in empty fields only (pixels, file dates and existing
fields untouched; --no-tag-originals leaves them alone). Nothing else in the photo folder is written.
Output: "<folder> (picker)" with rank-named share copies of the picks (upright,
shortest side <= 7000px, optionally signed bottom-right with --watermark; short caption embedded when
exiftool is on PATH), captions.txt and picker.json.
"""
import argparse, atexit, base64, contextlib, io, json, math, os, queue, re, shutil, socket, subprocess, sys, tempfile, threading, time, warnings, webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache

import numpy as np

os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')  # model-config chatter, not the user's problem
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')  # Windows without Developer Mode: harmless
os.environ.setdefault('USE_HUB_KERNELS', '0')  # transformers 5.27+ auto-loads Hub kernels (needs triton, breaks Windows/offline)
warnings.filterwarnings('ignore', message='inner dimension')  # bitsandbytes: slower kernel path, still correct
warnings.filterwarnings('ignore', message='pkg_resources is deprecated')  # openai-clip's import; setuptools<81 is pinned
from PIL import Image, ImageOps
from PIL.ExifTags import IFD, Base
from pillow_heif import register_heif_opener

register_heif_opener()  # iPhone/Android HEIC opens like any other photo
RAW_EXTS = ('.arw', '.cr2', '.cr3', '.nef', '.nrw', '.orf', '.raf', '.rw2', '.dng', '.pef', '.srw')
EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.heic', '.heif') + RAW_EXTS
WORK = 800   # long edge for CPU metrics: thresholds stay resolution-independent
HERE = os.path.dirname(os.path.abspath(__file__))
TASTE_MODEL = os.path.join(HERE, 'taste_model.pkl')  # trained by train_taste.py; optional

SIGLIP = 'google/siglip-so400m-patch14-384'
# (DINOv2, DINOv3-B/L and SigLIP 2 were tried as extra taste features on 50k of my photos: none beat
# SigLIP alone -- see train_taste.py -- so only SigLIP is computed.)
# Faces: YuNet finds them (small ones too), MediaPipe reads each face crop's blinks, smile and gaze.
CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'picker-models')  # small models; FGAesQ's code
RATED_LOG = os.path.join(CACHE_DIR, 'rated.txt')  # photos given stars on the review page, for train_taste.py
YUNET_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
LANDMARKER_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/'
                  'float16/1/face_landmarker.task')
AES_URL = 'https://github.com/discus0434/aesthetic-predictor-v2-5/raw/main/models/aesthetic_predictor_v2_5.pth'
VLM = 'Qwen/Qwen3-VL-8B-Instruct'  # PyTorch NF4 fallback when llama-server isn't installed
# Default GGUF VLM when llama-server is available (strictly Pareto over Qwen3-VL-8B NF4 on 16 real shoots:
# +0.019 rating AUC, +0.145 eyes_sharp, +12pts real burst picking, faster, -4 GB VRAM).
VLM_GGUF = ('unsloth/Qwen3.5-9B-GGUF', 'Qwen3.5-9B-Q4_K_M.gguf', 'mmproj-F16.gguf')
VLM_GGUF_FAST = ('ggml-org/Qwen3.5-4B-GGUF', 'Qwen3.5-4B-Q4_K_M.gguf', 'mmproj-Qwen3.5-4B-BF16.gguf')
MAX_SHORT = 7000  # share copies: shortest side, px (a 24-61MP frame passes through unscaled)
WATERMARK = os.environ.get('PICKER_WATERMARK', '')  # signature on share copies, '\n' for a new line; '' = none
VLM_SIDE = 768  # long edge fed to the VLM: ~380 visual tokens, enough to see eyes on a half-body shot

# Score weights. Taste, not physics -- tune against your own photos.
# No raw contrast/entropy/colour or burst-size terms: the aesthetic models, VLM and taste model cover them
# (replayed on Icon 2026 day 3, a 234-photo con day I culled to 117: 92-93 of my 117 picks, with or
# without them). FGAesQ beat the 3-model aesthetic ensemble on 11.6k of my library photos (within-folder
# AUC 0.606 vs 0.592, the frame I chose from a burst 0.589 vs 0.570).
# train_taste.py refits all of these on your picks; see adopt().
W = dict(sharp=0.8, clip=3.0, face=0.5, face_sharp=0.8, aesthetic=1.5, fgaes=1.0, allure=1.0, taste=2.0,
         rated=1.5, edited=0.3, vlm=1.5, probe=1.0, blink=1.0, dark_face=1.0, smile=0.25, non_photo=2.0)
W_HAND = dict(W)  # as above: adopt() scales taste from here, so calling it twice is the same as once
EYES_SHUT = 0.5  # MediaPipe eyes-open below this = a blink: the blink term and the 'eyes closed' flag
DARK_FACE = 70   # subject brightness (0-255) where the dark_face term starts; full 40 levels lower

# Grouping (scenes(), events()) and the diverse top-K (select()). Similarities are SigLIP so400m cosines:
# one person in one session 0.75-0.9, unrelated photos from the same day ~0.5.
BLUR = 0.04         # focus gate: clearly blurred frames score ~0.03 or less; 0.06 cut usable soft portraits
SCENE_SIM = 0.90    # SigLIP cosine floor to stay in a scene
SCENE_GAP = 30                         # s: a longer gap between frames starts a new scene
SCENE_MAX_SPAN = 120                   # s: max span from scene anchor (prevents chaining drift on long walks)
SCENE_ANCHOR_SIM = 0.84                # SigLIP cosine floor to scene anchor (allows natural pose progression)
OUTING_GAP = 7200                      # s: a longer gap starts a new outing, with its own share of picks
DUP_SIM = 0.90                         # this close to a pick: skipped outright, whenever it was shot
NEAR_SIM, NEAR_SPREAD = 0.65, 0.2      # the nearest pick costs (sim - NEAR_SIM) / NEAR_SPREAD score spreads
SESSION_SIM, SESSION_K = 0.75, 0.3     # each same-session pick adds (sim - SESSION_SIM) / SESSION_K more
REVISIT_GAP, REVISIT_COST = 600, 0.5   # a similar pick shot over REVISIT_GAP s away costs only this share
STOP_SD = 1.5                          # stop short once the best left is this many spreads below the mean
FEATURE_CACHE = 'picker_cache.npz'     # stored ONLY inside the output folder (deleted when you delete picks)
CACHE_VER = 1

# Optional shoot profiles (--profile). Default keeps your current weights + allure on with zero extra flags.
PROFILES = {
    'default': dict(),
    'general': dict(allure=0.0),
    'social': dict(allure=1.0, smile=0.45, aesthetic=1.8, vlm=1.8),
    'landscape': dict(allure=0.0, face=0.0, smile=0.0, sharp=1.2, aesthetic=2.0),
}

# SigLIP zero-shot genres. The aesthetic head loves sunsets and punishes street clutter,
# so it is z-scored within genre; 'abstract' also switches off the sharpness terms.
GENRES = {
    'portrait': 'a portrait photo of a person',
    'people': 'a candid photo of people at an event',
    'cosplay': 'a photo of a cosplayer in costume',
    'street': 'a street photograph of people in a city',
    'urban': 'a photo of buildings and city architecture',
    'temple': 'a photo of a temple or shrine',
    'landscape': 'a landscape photo of nature',
    'animal': 'a photo of an animal',
    'food': 'a photo of food',
    'night': 'a photo of city lights at night',
    'detail': 'a close-up photo of an object',
    'abstract': 'an abstract photo with intentional motion blur',
}
# SigLIP similarity to these is a taste-model input: what makes a shot liked, beyond its genre.
TRAITS = ['an attractive, photogenic person', 'a striking cosplayer in an elaborate costume',
          'a person posing confidently for the camera', 'people laughing joyfully', 'a cute moment',
          'a dramatic, beautifully lit photo', 'an epic action shot', 'a stage performance under spotlights',
          'a group photo of friends', 'a boring snapshot', 'a blurry or badly exposed photo',
          'a cluttered, messy scene']
# Allure, which a social feed rewards: mean SigLIP similarity to these, on a fixed scale (ALLURE_SCALE:
# mean and sd over 34.7k of my library photos) rather than z-scored per run, and a bonus only above
# the mean, so a landscape shoot isn't reshuffled by it and a robot booth isn't penalised. Alone, each
# predicted my stars about as well as the aesthetic models (AUC 0.58-0.61 on 58 clean events), and it
# adds to them: FGAesQ + aesthetics 0.648 -> 0.668, the frame I chose from a burst 0.628 -> 0.675. Plain
# 'a pretty girl' or 'an attractive person' sat at chance, and so did Freepik's NSFW-level detector.
# Weights above ~1.5 cost on both my stars and the Cyprus ComicCon picks (235 of 505 photos, chosen for
# appeal: the shots that get likes and shares).
ALLURE = ['a sensual portrait', 'a sexy, glamorous photo of a beautiful woman',
          'a stunning portrait of a beautiful woman with great makeup']
ALLURE_SCALE = (0.0027, 0.0361)  # portraits average +1.3 sd, cosplay +0.3, landscapes -0.3
# Non-photo soft-demote prompts (kept separate from GENRES/TRAITS so taste_model.pkl feature dims stay exact).
NON_PHOTO = ['a screenshot of a phone or computer screen', 'a photo of a printed document or receipt',
             'an accidental blurry photo of the floor or inside a pocket']
PEOPLE = {'portrait', 'people', 'cosplay', 'street'}

# VLM editor probes: (name, question, applies-to(row), weight). One fact per question, answered
# Yes/No and read off the token probabilities -- one forward pass, no generation.
PROBES = [
    # Sign doubles as weight: sharp eyes are what a people shot lives or dies on.
    ('eyes_sharp', "Are the main person's eyes in sharp focus?",
     lambda r: r['n_faces'] or r['genre'] in {'portrait', 'cosplay', 'people'}, 1.5),
    ('awkward', 'Is the main person caught mid-blink, mid-word, or with an awkward facial expression?',
     lambda r: r['n_faces'] or r['genre'] in {'portrait', 'cosplay'}, -1),
    ('cut_off', "Is a person's head, hand, or foot awkwardly cut off by the edge of the frame?",
     lambda r: r['genre'] in PEOPLE, -1),
    ('distraction', 'Is there a distracting person or object near the edge or behind the subject?',
     lambda r: True, -1),
    ('costume_whole', 'Is the whole costume, including any prop, visible in the frame?',
     lambda r: r['genre'] == 'cosplay', 1),
    ('moment', 'Does this photo capture a decisive moment, gesture, or interaction between people?',
     lambda r: r['genre'] in {'street', 'people'}, 1),
    # The two best predictors of my stars among 12 questions (AUC 0.644, 0.637 alone, vs the 1-5 rating's
    # 0.627), and of the Cyprus ComicCon picks (0.648, 0.626). Weights chosen against both, stars intact.
    ('light', 'Is the light in this photo dramatic or beautiful?', lambda r: True, 5),
    ('striking', 'Is this a striking, eye-catching photo that people would love?', lambda r: True, 2),
]
# To try a question, add it to PROBES with a weight (a new question means a VLM re-run: vlm_key changes);
# train_taste.py's tune() then re-tunes the score weights around it. Tried and dropped, near chance on
# both my stars and the Cyprus ComicCon picks: 'photogenic / attractive', 'confident pose', 'laughing',
# 'subject stands out'.
# My edit of the 'keeper' prompt that eval_stars.py picked (108 folders, within-folder AUC 0.632 vs
# 'magazine editor' 0.619, 'anchored 1/3/5' 0.622, 'social media' 0.584); this wording isn't measured yet.
RATE_Q = ('You are the photographer culling this shoot. How likely is this frame to be one you keep '
          'and share? Weigh the moment, expression, emotion, story, subject, prettiness, light and composition. '
          'Aesthetics and capturing a decisive moment also matter. Rate from 1 (delete) to 5 (a favourite). '
          'Answer with a single digit.')
CAPTION_Q = ('Write a vivid, concrete caption for this photo in at most 10 words: '
             'name the specific subject, action, lighting or mood—no filler like "at event", '
             '"poses for a photo", or "a photo of". Then a new line starting "Keywords:" with '
             'up to 8 specific lowercase comma-separated keywords.')

_download = threading.Lock()


def model_file(url, sub=''):
    """A small model file, downloaded once into CACHE_DIR."""
    path = os.path.join(CACHE_DIR, sub, os.path.basename(url))
    with _download:
        if not os.path.exists(path):
            import urllib.request
            os.makedirs(os.path.dirname(path), exist_ok=True)
            part = path + '.part'
            try:
                with urllib.request.urlopen(url, timeout=60) as resp, open(part, 'wb') as dst:
                    shutil.copyfileobj(resp, dst)
                os.replace(part, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(part)
                raise
    return path


# Face models live for the whole process in a pool shared by all loader threads. Per-thread copies
# died with their threads, and MediaPipe's destructor then deadlocked (seen when embedding folder by
# folder); building several at once can hang too, hence the lock.
_face_pool = queue.Queue()  # at most 2 model sets, built on first use: see faces()
for _ in range(2):
    _face_pool.put(None)
_build = threading.Lock()


def new_face_models():
    import cv2
    from mediapipe.tasks.python import BaseOptions, vision
    # Pooled models live until the process ends; MediaPipe's destructor would only deadlock (in a worker
    # thread) or throw (at interpreter shutdown). The OS reclaims everything at exit.
    vision.FaceLandmarker.__del__ = lambda self: None
    with _build:
        return (cv2.FaceDetectorYN.create(model_file(YUNET_URL), '', (320, 320), 0.6),
                vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_file(LANDMARKER_URL)), num_faces=1,
                    output_face_blendshapes=True, output_facial_transformation_matrixes=True)))


def faces(img, gray, lap, big, noise_sigma=0.0):
    """Faces at 800px: count, the largest one's size and focus, and -- read from each main face's crop
    (MediaPipe needs the face big in its input) -- eyes open, smile, gaze at camera and head yaw.
    eyes_open_min is the worst of the main faces; n_eyes how many main faces were read.

    Two model sets for all 16 loader threads: YuNet and MediaPipe each run their own thread pools, so one
    copy per thread only contends (464 Cyprus ComicCon photos: 136 s with 16 copies, 93 s with 4, 85 s with 2)."""
    models = _face_pool.get() or new_face_models()
    try:
        return _faces(img, gray, lap, big, *models, noise_sigma=noise_sigma)
    finally:
        _face_pool.put(models)


IRIS, CORNERS = (468, 473), ((33, 133), (362, 263))  # MediaPipe landmarks: iris centres, eye corners


def eye_focus(big, k, pts, eye, noise_sigma=0.0):
    """Focus of one eye on the 1600px image: a square around the iris, about the eye's width."""
    import cv2
    (cx, cy), (a, b) = pts[IRIS[eye]], CORNERS[eye]
    half = 0.6 * float(np.hypot(*(np.subtract(pts[a], pts[b])))) * k
    if half < 4:
        return None
    x0, y0 = int(cx * k - half), int(cy * k - half)
    patch = big[max(0, y0):y0 + int(2 * half), max(0, x0):x0 + int(2 * half)]
    if min(patch.shape) < 8:
        return None
    return focus(cv2.Laplacian(patch, cv2.CV_16S), patch, 5.0, noise_sigma)


_EYE_LANDMARKS = (468, 473, 33, 133, 362, 263)


def _faces(img, gray, lap, big, det, marks, noise_sigma=0.0):
    import cv2, mediapipe as mp
    h, w = gray.shape
    det.setInputSize((w, h))
    found = det.detect(img)[1]
    boxes = sorted(([max(0, int(v)) for v in f[:4]] for f in (found if found is not None else []) if f[2] >= 20),
                   key=lambda b: -b[2] * b[3])
    out = dict(n_faces=len(boxes), face_area=0.0, face_sharp=None, face_lum=None, eye_focus=None, eyes_open=None,
               eyes_open_min=None, eyes_open_med=None, n_eyes=0, face_lum_min=None, face_lum_med=None,
               n_main=0, smile=None, gaze=None, yaw=None, face_box=None)
    if not boxes:
        return out
    x, y, fw, fh = boxes[0]
    out['face_box'] = (x, y, fw, fh)
    out['face_area'] = fw * fh / gray.size
    out['face_lum'] = float(gray[y:y + fh, x:x + fw].mean())  # a lit subject on a black stage is fine; a dark face isn't
    # Soft face = soft photo; a dim or noise-dominated face is unknown, not falsely sharp.
    out['face_sharp'] = focus(lap[y:y + fh, x:x + fw], gray[y:y + fh, x:x + fw], texture_floor(gray), noise_sigma)
    k = big.shape[1] / w
    eyes_vals, smile_vals, lums = [], [], []
    for x, y, fw, fh in boxes[:6]:
        if fw * fh < 0.25 * boxes[0][2] * boxes[0][3]:
            break  # background faces don't decide the shot
        lums.append(float(gray[y:y + fh, x:x + fw].mean()))
        m = int(0.6 * max(fw, fh))
        x0, y0 = max(0, x - m), max(0, y - m)
        crop = img[y0:y + fh + m, x0:x + fw + m, ::-1]
        ch, cw = crop.shape[:2]
        if min(ch, cw) < 32:
            continue
        s = 256 / max(ch, cw)
        crop = np.ascontiguousarray(cv2.resize(crop, None, fx=s, fy=s) if s > 1 else crop)
        res = marks.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        if res.face_blendshapes:
            d = {c.category_name: c.score for c in res.face_blendshapes[0]}
            if not eyes_vals:  # gaze, yaw and eye_focus are only used for the largest readable face
                look = max(d[f'eyeLook{a}{b}'] for a in ('In', 'Out', 'Up', 'Down') for b in ('Left', 'Right'))
                R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
                marks_ = res.face_landmarks[0]
                ef = []
                if len(marks_) > 473:
                    big_nsig = noise_sigma if big is gray else estimate_noise_sigma(big)
                    pts = {idx_: (x0 + marks_[idx_].x * cw, y0 + marks_[idx_].y * ch) for idx_ in _EYE_LANDMARKS}
                    ef = [f for f in (eye_focus(big, k, pts, e, big_nsig) for e in (0, 1)) if f is not None]
                out.update(gaze=1 - look, yaw=abs(float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))),
                           eye_focus=max(ef, default=None))
            eyes_vals.append(1 - max(d['eyeBlinkLeft'], d['eyeBlinkRight']))
            smile_vals.append((d['mouthSmileLeft'] + d['mouthSmileRight']) / 2)
    if eyes_vals:
        out.update(eyes_open=eyes_vals[0], eyes_open_min=min(eyes_vals), n_eyes=len(eyes_vals),
                   eyes_open_med=float(np.median(eyes_vals)), smile=float(np.mean(smile_vals)))
    out.update(n_main=len(lums), face_lum_min=min(lums), face_lum_med=float(np.median(lums)))
    return out


def log(msg, t0=[time.time()]):
    print(f'[{time.time() - t0[0]:6.1f}s] {msg}', flush=True)


# ---------------------------------------------------------------- loading + CPU metrics

@lru_cache(maxsize=None)
def picasa_ini(folder):
    """The folder's .picasa.ini, one section per photo: Picasa keeps stars and its non-destructive edits
    there, never in the JPEG. Empty when there is none."""
    import configparser
    cfg = configparser.ConfigParser(strict=False, interpolation=None, allow_no_value=True)
    for ini in ('.picasa.ini', 'Picasa.ini'):
        with contextlib.suppress(OSError, configparser.Error):
            with open(os.path.join(folder, ini), encoding='utf-8-sig', errors='replace') as f:
                cfg.read_file(f)
    return cfg


def picasa_stars(folder):
    """Every starred photo under folder ([file] / star=yes), as normcased paths."""
    return {os.path.normcase(os.path.join(root, name)) for root, _, _ in os.walk(folder)
            for name, sec in picasa_ini(root).items() if sec.get('star', '').lower() == 'yes'}


# Anywhere in a name, so 'NYCC_picks', 'Picks_2' and 'mcm_picks_pt2' count (\\b missed 3.8k of them) --
# but not 'Picker'. Picasa's exports are named '<prefix> DD-MM-YYYY HH-MM-SS': those are picks too.
HUMAN_PICK = re.compile(r'pick(?!er)|select|best of', re.I)
EXPORT_NAME = re.compile(r'\d\d-\d\d-\d{4} \d\d-\d\d-\d\d')


def liked(path, stars):
    """You already chose it: a Picasa star (stars: picasa_stars()), or a picks folder / file name."""
    return os.path.normcase(path) in stars or human_pick(path)


def human_pick(path):
    """Your own picks by name ('Tokyo Picks', 'NYCC_picks', 'Selects 2024', Picasa's date-named exports)
    -- but never this tool's output folders."""
    d, f = os.path.dirname(path), os.path.basename(path)
    return (bool(HUMAN_PICK.search(os.path.basename(d)) or HUMAN_PICK.search(f) or EXPORT_NAME.search(f))
            and not os.path.exists(os.path.join(d, 'picker.json')))


def default_out(folder):
    """'<folder> (picker)' on the Desktop, like a Picasa export: nothing lands inside a watched
    photo library, where Picasa would index the copies as duplicates. Detects Windows Desktop under WSL2 too."""
    home = os.path.expanduser('~')
    desks = []
    if os.name == 'nt' or not os.path.isdir('/mnt/c/Users'):  # native Windows/Linux: handles OneDrive-for-Business & localized Desktop
        with contextlib.suppress(Exception):
            from platformdirs import user_desktop_dir
            desks.append(user_desktop_dir())
    desks += [os.path.join(home, 'Desktop'), os.path.join(home, 'OneDrive', 'Desktop')]  # OneDrive-backed Windows
    if os.name != 'nt' and os.path.isdir('/mnt/c/Users'):  # WSL2: prefer Windows Desktop over parent photo dir
        win_users = [os.environ.get('USER', '')]
        with contextlib.suppress(OSError):
            skip = {'public', 'default', 'default user', 'all users', 'desktop.ini'}
            win_users += [u for u in sorted(os.listdir('/mnt/c/Users')) if u.lower() not in skip and u not in win_users]
        for u in win_users:
            if u:
                desks += [f'/mnt/c/Users/{u}/OneDrive/Desktop', f'/mnt/c/Users/{u}/Desktop']
    base = next((d for d in desks if d and os.path.isdir(d)), os.path.dirname(os.path.abspath(folder)))
    return os.path.join(base, os.path.basename(os.path.abspath(folder)) + ' (picker)')


def list_images(folder):
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith('.')
                   and not os.path.exists(os.path.join(root, d, 'picker.json'))]  # an earlier run's output
        # Dot-files are hidden or deleted: '.trashed-<ts>-DSC0001.JPG' is Android/Google Photos' trash.
        out += [os.path.join(root, f) for f in skip_raw_twins(files) if not f.startswith('.')]
    return sorted(out)


def skip_raw_twins(files):
    """The photos among a folder's file names. Shooting RAW+JPEG gives each photo twice: keep the JPEG."""
    stems = {os.path.splitext(f)[0].lower() for f in files if f.lower().endswith(EXTS) and not is_raw(f)}
    return [f for f in files if f.lower().endswith(EXTS) and not (is_raw(f) and os.path.splitext(f)[0].lower() in stems)]


def is_raw(path):
    return path.lower().endswith(RAW_EXTS)


def open_image(path, full=False):
    """Image.open, and for a RAW file the JPEG the camera embedded in it (full size on most cameras; a
    raw decode is slow). Its EXIF may lack the capture time: then the file's is used. full=True (share
    copies): if that preview is small (~1600px on many Sony bodies), the raw data is decoded instead."""
    if not is_raw(path):
        return Image.open(path)
    import rawpy
    with rawpy.imread(path) as raw:
        thumb, flip = raw.extract_thumb(), raw.sizes.flip
        im = (Image.open(io.BytesIO(thumb.data)) if thumb.format == rawpy.ThumbFormat.JPEG
              else Image.fromarray(thumb.data))
        ex = im.getexif()
        if full and max(im.size) < 2500:
            big = Image.fromarray(raw.postprocess(use_camera_wb=True))  # already turned upright
            ex[Base.Orientation] = 1
            big.info['exif'] = ex.tobytes()  # the preview's capture date, camera and lens
            return big
    if not ex.get(Base.Orientation):  # the camera's own rotation, for exif_transpose
        ex[Base.Orientation] = {3: 3, 5: 8, 6: 6}.get(flip, 1)
    return im


RATING_RE = re.compile(rb'(?:xmp|xap):Rating\s*(?:=\s*["\']|>)\s*(-?\d)')  # XMP attribute or element


def _sidecar_rating_raw(path, xmp_files=None):
    """Returns (has_rating_tag, value_or_None) from an .xmp sidecar so explicit Rating=0 overrides embedded."""
    if not path:
        return False, None
    stem = os.path.splitext(path)[0]
    cands = (stem + '.xmp', path + '.xmp') if os.name == 'nt' else (stem + '.xmp', path + '.xmp', stem + '.XMP', path + '.XMP')
    for cand in cands:
        if xmp_files is not None and os.path.normcase(cand) not in xmp_files:
            continue
        try:
            with open(cand, 'rb') as f:
                m = RATING_RE.search(f.read(1 << 18))
            if m:
                v = int(m.group(1))
                return True, (v if v else None)
        except OSError:
            pass
    return False, None


def sidecar_rating(path):
    """Lightroom / Bridge / Darktable .xmp sidecar rating (<stem>.xmp or <path>.xmp), or None."""
    return _sidecar_rating_raw(path)[1]


def file_rating(img, ex=None, path=None):
    """Existing star rating (XMP sidecar, embedded XMP, or EXIF), or None. -1 = rejected; 0 = unrated."""
    found, sc = _sidecar_rating_raw(path)
    if found:
        return sc
    m = RATING_RE.search(img.info.get('xmp') or b'')
    v = int(m.group(1)) if m else (ex or img.getexif()).get(Base.Rating)
    return int(v) if v else None


def quick_rating(path, fallback=True, xmp_files=None):
    """Fast rating read without decoding pixels: checks .xmp sidecar first, then single header-only open
    for non-RAW (when fallback=True) or first 256 KB XMP sniff for RAW / fallback=False."""
    found, sc = _sidecar_rating_raw(path, xmp_files=xmp_files)
    if found:
        return sc
    if fallback and not is_raw(path):
        with contextlib.suppress(Exception):
            with Image.open(path) as im:
                return file_rating(im)
        return None
    try:
        with open(path, 'rb') as f:
            m = RATING_RE.search(f.read(1 << 18))
        if m:
            v = int(m.group(1))
            return v if v else None
    except OSError:
        pass
    return None


def read_meta(img, path):
    ex = img.getexif()
    sub = ex.get_ifd(IFD.Exif)
    raw = sub.get(Base.DateTimeOriginal) or ex.get(Base.DateTime)
    try:
        t = datetime.strptime(raw, '%Y:%m:%d %H:%M:%S').timestamp()
        # SubSecTimeOriginal (0x9291; PIL Base lacks this constant) preserves true 10-30fps burst ordering.
        ss = str(sub.get(0x9291) or sub.get(0x9292) or ex.get(0x9290) or '').strip('\x00 ')
        if ss.isdigit():
            t += int(ss) / (10 ** len(ss))
    except (TypeError, ValueError):
        t = os.path.getmtime(path)

    def num(tag):  # EXIF rationals -> float; some cameras store a tuple (e.g. two ISO values)
        v = sub.get(tag)
        v = v[0] if isinstance(v, tuple) and v else v
        return float(v) if v else None
    sw = str(ex.get(Base.Software) or '')
    return dict(time=t, hour=datetime.fromtimestamp(t).hour, exposure=num(Base.ExposureTime),
                rating=file_rating(img, ex, path),
                focal=num(Base.FocalLength), fnumber=num(Base.FNumber), iso=num(Base.ISOSpeedRatings),
                edited=bool(re.search(r'lightroom|photoshop|capture one|darktable|snapseed|dxo|luminar|gimp', sw, re.I)))


def load(path, need_crop=True):
    """Decode once at reduced size (JPEG DCT scaling) and derive everything the GPU stage needs."""
    import cv2
    try:
        with open_image(path) as im:
            meta = read_meta(im, path)
            # Long edge >= 1400: a 6000x4000 JPEG decodes at 1/4 (1500x1000), ~2x the 800px detail for
            # eyes. Asking for 1400x1400 instead forced the 1/2-scale decode (4x the pixels): draft
            # needs *both* sides to fit.
            s = 1400 / max(im.size)
            im.draft('RGB', (round(im.width * s), round(im.height * s)))
            im = ImageOps.exif_transpose(im).convert('RGB')
    except Exception as e:  # unreadable, truncated, deleted mid-run
        print(f'  skip {os.path.basename(path)}: {e}')
        return None
    im.thumbnail((2 * WORK, 2 * WORK), Image.BILINEAR)
    big = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)  # eyes need more than 800px to judge focus
    im.thumbnail((WORK, WORK), Image.BILINEAR)
    rgb = np.asarray(im)
    row = dict(path=path, aspect=im.width / im.height, **meta, **measure(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), big))
    if row['face_box'] is not None:  # normalized [x, y, w, h] for review UI eye/face loupe
        x, y, fw, fh = row['face_box']
        row['face_box_norm'] = [round(x / im.width, 4), round(y / im.height, 4),
                                round(fw / im.width, 4), round(fh / im.height, 4)]
    row['px800'] = rgb  # FGAesQ
    row['px_crop'] = person_crop(rgb, row.get('face_box')) if need_crop else None
    row['px'] = np.asarray(im.resize((384, 384), Image.BICUBIC))  # SigLIP squashes, no crop
    im.thumbnail((512, 512), Image.BICUBIC)
    row['px512'] = np.asarray(im)  # NIMA / MUSIQ keep the aspect ratio
    return row


def person_crop(rgb, box):
    """The person under the largest face (about 4 face-widths wide, 7 tall), squashed to SigLIP's 384px:
    costume and pose, without the frame around them diluting it. None without a usable face."""
    if box is None:
        return None
    import cv2
    x, y, w, h = box
    H, W = rgb.shape[:2]
    x0, x1 = max(0, int(x - 1.5 * w)), min(W, int(x + 2.5 * w))
    y0, y1 = max(0, int(y - 0.5 * h)), min(H, int(y + 6.5 * h))
    if x1 - x0 < 48 or y1 - y0 < 48:
        return None
    return cv2.resize(np.ascontiguousarray(rgb[y0:y1, x0:x1]), (384, 384), interpolation=cv2.INTER_AREA)


_IMMERKAER_1D = np.array([1, -2, 1], np.float32)


def estimate_noise_sigma(gray, tiles=(6, 8)):
    """Estimate sensor-noise std via Immerkaer's 3x3 kernel on the flattest 25% of tiles
    (cancels linear edges/gradients; 0 on clean synthetic frames)."""
    import cv2
    h, w = gray.shape
    th, tw = h // tiles[0], w // tiles[1]
    if th < 8 or tw < 8:
        return 0.0
    # Separable rank-1 pass in exact int16 (values in [-2040, 2040]) avoids float32 copy.
    resp = np.abs(cv2.sepFilter2D(gray, cv2.CV_16S, _IMMERKAER_1D, _IMMERKAER_1D))
    gh, gw = tiles[0] * th, tiles[1] * tw
    g_tiles = gray[:gh, :gw].reshape(tiles[0], th, tiles[1], tw)
    r_tiles = resp[:gh, :gw].reshape(tiles[0], th, tiles[1], tw)
    means = g_tiles.mean(axis=(1, 3))
    valid = (means > 10.0) & (means < 245.0)
    if int(valid.sum()) < 4:
        return 0.0
    sds = g_tiles.std(axis=(1, 3))[valid]
    rm = r_tiles.mean(axis=(1, 3))[valid]
    k = max(2, len(sds) // 4)
    quiet = np.argsort(sds, kind='stable')[:k]
    return float(np.median(rm[quiet])) * (np.sqrt(np.pi / 2.0) / 6.0)


def focus(lap, gray, min_sd, noise_sigma=0.0):
    """Laplacian variance over the region's own contrast: dimensionless, so soft light or fog
    doesn't read as blur. Flat or noise-dominated regions (sky, bokeh, high-ISO grain) are skipped."""
    sd = float(gray.std())
    if sd <= max(min_sd, 1.5 * noise_sigma):
        return None
    # Laplacian variance of white noise is 20*sigma^2; 1.15x accounts for 90th-percentile tile sampling variance.
    noise_var = 1.15 * 20.0 * (noise_sigma ** 2)
    return float(max(0.0, float(lap.var()) - noise_var) / sd ** 2)


def texture_floor(gray):
    """What counts as 'textured' scales with the frame: a candle-lit scene has little absolute contrast."""
    return float(np.clip(0.3 * gray.std(), 3.0, 10.0))


def tile_sharpness(lap, gray, tiles=(6, 8), noise_sigma=0.0):
    """Focus of the sharpest textured region, not the frame: bokeh is not a flaw.

    Scale on 800px: a sigma-1.5 Gaussian blur of a sharp photo lands ~0.03; real photos ~0.1-2.
    """
    h, w = gray.shape
    th, tw = h // tiles[0], w // tiles[1]
    if th < 1 or tw < 1:
        return float('nan')
    gh, gw = tiles[0] * th, tiles[1] * tw
    g_tiles = gray[:gh, :gw].reshape(tiles[0], th, tiles[1], tw)
    l_tiles = lap[:gh, :gw].reshape(tiles[0], th, tiles[1], tw)
    sd = g_tiles.std(axis=(1, 3))
    ok = sd > max(texture_floor(gray), 1.5 * noise_sigma)
    if not ok.any():
        return float('nan')  # nothing textured: unknown, not blurred
    noise_var = 1.15 * 20.0 * (noise_sigma ** 2)
    v = np.maximum(0.0, l_tiles.var(axis=(1, 3))[ok] - noise_var) / (sd[ok] ** 2)
    return float(np.percentile(v, 90))


def measure(img, big=None):
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_16S)
    nsig = estimate_noise_sigma(gray)
    gmean = float(gray.mean())
    return dict(
        sharp=tile_sharpness(lap, gray, noise_sigma=nsig),
        clipped=float(np.count_nonzero(gray >= 250) / gray.size),  # blown highlights only: deep shadows are fine at night
        # Pocket shots / lens cap: dark AND not one bright point. A candle flame, a lamp or a lit window
        # (however small) keeps a low-key frame.
        junk=bool((gmean < 25 and int(gray.max()) < 120)
                  or (gmean > 235 and np.percentile(gray, 1) > 200)),
        **faces(img, gray, lap, gray if big is None else big, noise_sigma=nsig))


# ---------------------------------------------------------------- GPU stage 1: SigLIP

@lru_cache(maxsize=1)
def device():
    import torch
    import transformers
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.utils import enable_progress_bars
    transformers.utils.logging.disable_progress_bar()  # checkpoint-loading bars: noise on every run
    if not isinstance(try_to_load_from_cache(SIGLIP, 'config.json'), str):
        log('first run: downloading the models (a few GB, once)')
        enable_progress_bars()  # but show the downloads, or the first run looks hung
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def nf4_dir(name=VLM):
    """Where the 4-bit copy of the VLM is kept, next to the Hugging Face cache (HF_HOME moves both)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    return os.path.join(os.path.dirname(HF_HUB_CACHE), 'picker-nf4', name.replace('/', '--'))


@lru_cache(maxsize=1)
def siglip():
    """SigLIP + aesthetic head + genre text embeddings, loaded once per process."""
    import torch
    from transformers import AutoTokenizer, SiglipModel

    dev = device()
    dt = torch.float16 if dev == 'cuda' else torch.float32
    model = SiglipModel.from_pretrained(SIGLIP, dtype=dt).to(dev).eval()
    head = torch.nn.Sequential(  # Aesthetic Predictor V2.5 (dropouts are identity at eval)
        torch.nn.Linear(1152, 1024), torch.nn.Identity(), torch.nn.Linear(1024, 128), torch.nn.Identity(),
        torch.nn.Linear(128, 64), torch.nn.Identity(), torch.nn.Linear(64, 16), torch.nn.Identity(),
        torch.nn.Linear(16, 1))
    sd = torch.hub.load_state_dict_from_url(AES_URL, map_location='cpu', weights_only=True, progress=False)
    head.load_state_dict({k.removeprefix('scoring_head.'): v for k, v in sd.items()})
    head = head.to(dev, dt).eval()

    tok = AutoTokenizer.from_pretrained(SIGLIP)
    def text(prompts):
        with torch.no_grad():
            t = tok([f'This is {p}.' for p in prompts], padding='max_length', max_length=64, return_tensors='pt').to(dev)
            e = model.text_model(**t).pooler_output
            return e / e.norm(dim=-1, keepdim=True)
    txt, traits, non_photo_txt = text(GENRES.values()), text(TRAITS + ALLURE), text(NON_PHOTO)
    del model.text_model  # ~450M params (~900 MB fp16) unneeded after prompts are encoded
    if dev == 'cuda':
        torch.cuda.empty_cache()
    # Two more aesthetic predictors, from pyiqa. Measured on 1,414 of my photos against my Picasa
    # stars: v2.5 alone swung from AUC 0.66 to 0.37 (worse than chance) by folder; averaging it with
    # NIMA and MUSIQ-AVA held 0.65-0.68 everywhere, for ~+30s per 1,000 photos.
    import pyiqa
    with contextlib.redirect_stdout(io.StringIO()):  # pyiqa prints a line per checkpoint it loads
        iqa = [pyiqa.create_metric(n, device=dev, as_loss=False, check_input_range=False) for n in ('nima', 'musiq-ava')]
    return model, head, txt, traits, dt, dev, iqa, non_photo_txt


FG_CODE = 'https://raw.githubusercontent.com/yzc-ippl/FG-IAA/a1b2250da2e8bfc466ed3172de29310bafa0283f/FGAesQ_Inference/utils/'


@lru_cache(maxsize=1)
def fgaesq():
    """(model, preprocessor), or None when it can't be fetched or loaded: picker then ranks without it
    (the score and the taste model treat a missing FGAesQ score as unknown)."""
    try:
        return _fgaesq()
    except Exception as e:  # its code lives in someone else's repo, so it may move or break
        log(f'FGAesQ unavailable ({type(e).__name__}: {e}); ranking without it')
        return None


def _fgaesq():
    """FGAesQ (CVPR 2026): a CLIP ViT-B/16 aesthetic model trained to rank near-identical frames of a
    series. Its code comes from GitHub at a pinned commit (no licence is given: fine to run privately,
    not to redistribute); its CLIP is built from the checkpoint itself, not downloaded from OpenAI."""
    import clip, clip.model, torch
    from huggingface_hub import hf_hub_download
    pkg = os.path.join(CACHE_DIR, 'fgaesq')
    for f in ('FGAesQ.py', 'DiffToken.py', 'data_utils.py'):
        path = model_file(FG_CODE + f, 'fgaesq')
        src = open(path, encoding='utf-8').read()
        if 'from utils.' in src:  # their package is 'utils'; ours is 'fgaesq' (no clash with other 'utils')
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(src.replace('from utils.', 'from fgaesq.'))
    open(os.path.join(pkg, '__init__.py'), 'a').close()
    sys.path.insert(0, CACHE_DIR)
    from fgaesq.DiffToken import DiffToken
    from fgaesq.FGAesQ import FGAesQ
    sd = torch.load(hf_hub_download('yzc002/FGAesQ', 'FGAesQ.pt'), map_location='cpu', weights_only=True)
    own = {k[len('clip_model.'):]: v for k, v in sd.items() if k.startswith('clip_model.')}
    real, clip.load = clip.load, lambda *a, **k: (clip.model.build_model(own).float(), None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = FGAesQ()
    finally:
        clip.load = real
    model.load_state_dict(sd)
    model = model.to(device()).eval()
    # Avoid upstream GPU->CPU->NumPy->GPU round-trip inside FGAesQ.add_scale_embed on every draw.
    model.add_scale_embed = lambda emb, masks, m=model: emb + m.scale_embedding[0][masks[:, 1:].long()]
    # Its 'series' mode (patches where two frames of a burst differ) found the frame I chose from a burst no
    # better than this single-photo score (0.588 vs 0.591, 1,265 pairs in 632 bursts) at many times the cost,
    # so it isn't used.
    return model, DiffToken(clip_model=model.clip_model, patch_selection='random')


def fg_scores(imgs, keys, draws=3):
    """FGAesQ scores (~1-10). It looks at 511 random patches, so each photo gets the mean of 3 draws,
    seeded by its path: the same photo scores the same on every run. 800px input: at full resolution
    the draws disagreed almost as much as different photos did (and preparing the input took 0.8 s)."""
    if not imgs:
        return np.array([], float)
    fg = fgaesq()
    if fg is None:
        return np.full(len(imgs), np.nan)
    import random, zlib, torch
    model, pre = fg
    dev = device()
    amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if dev == 'cuda' else contextlib.nullcontext()
    out = []
    for d in range(draws):
        prepped = []
        for im, k in zip(imgs, keys):
            random.seed(zlib.crc32(f'{k}#{d}'.encode()))
            prepped.append(pre.process_image(im))
        P, E, M = (torch.stack([x[j] for x in prepped]).to(dev) for j in range(3))
        with torch.no_grad(), amp:
            out.append(model(P, E, M).squeeze(-1).float().cpu().numpy())
    return np.mean(out, 0)


def embed_all(paths, batch=32, keep=False, need_crop=True):
    """Stream decode -> SigLIP. Returns rows with emb (L2-normed), aesthetic (~1-10) and genre.

    keep=True leaves the models loaded (train_taste.py and eval_stars.py embed folder by folder).
    need_crop=False skips person_crop and its second SigLIP forward pass when taste_model doesn't use it."""
    if not paths:
        return []
    import torch
    names = list(GENRES)
    rows, buf = [], []

    def flush():
        px = torch.from_numpy(np.stack([r.pop('px') for r in buf])).to(dev).permute(0, 3, 1, 2)
        px = px.to(dt) / 127.5 - 1  # SigLIP: mean 0.5, std 0.5 on every channel
        crops = [r.pop('px_crop') for r in buf]
        has = [i for i, c in enumerate(crops) if c is not None] if need_crop else []
        amp = torch.amp.autocast('cuda', dtype=torch.bfloat16) if dev == 'cuda' else contextlib.nullcontext()
        with torch.no_grad():
            e = model.vision_model(pixel_values=px).pooler_output
            e = e / e.norm(dim=-1, keepdim=True)
            aes = head(e).squeeze(-1).float().cpu().numpy()
            gsim = (e @ txt.T).float()
            tsim = (e @ traits.T).float().cpu().numpy()
            npsim = (e @ non_photo_txt.T).float().max(-1).values.cpu().numpy()
            ce = None
            if has:
                cx = torch.from_numpy(np.stack([crops[i] for i in has])).to(dev).permute(0, 3, 1, 2).to(dt) / 127.5 - 1
                ce = model.vision_model(pixel_values=cx).pooler_output
                ce = (ce / ce.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            gsim_np = gsim.cpu().numpy()
            g = gsim_np.argmax(-1)
            gmax = gsim_np.max(-1)
            by_shape = {}
            for r in buf:  # skip NIMA/MUSIQ on obvious junk frames; batch the rest by shape
                im512 = r.pop('px512')
                if r['junk']:
                    r['nima'], r['musiq'] = float('nan'), float('nan')
                else:
                    by_shape.setdefault(im512.shape, []).append((r, im512))
            with amp:
                for same in by_shape.values():
                    x = torch.from_numpy(np.stack([im512 for _, im512 in same])).to(dev).permute(0, 3, 1, 2).float() / 255
                    for k, m in zip(('nima', 'musiq'), iqa):
                        for (r, _), v in zip(same, m(x).float().flatten().tolist()):
                            r[k] = v
        fg_rows, fg_imgs, fg_keys = [], [], []
        for r in buf:
            im800 = r.pop('px800')
            if r['junk']:
                r['fgaes'] = float('nan')
            else:
                fg_rows.append(r)
                fg_imgs.append(Image.fromarray(im800))
                fg_keys.append(r['path'])
        for r, v in zip(fg_rows, fg_scores(fg_imgs, fg_keys)):
            r['fgaes'] = float(v)
        nt = len(TRAITS)
        for r, v, ei, gi, gs, gm, ts, npv in zip(buf, aes, e.float().cpu().numpy(), g, gsim_np, gmax, tsim, npsim):
            r.update(aesthetic=float(v), emb=ei, genre=names[gi], genre_sim=gs, trait_sim=ts[:nt],
                     allure=float(ts[nt:].mean()), crop_emb=None,
                     non_photo=bool(npv > 0.14 and npv > float(gm) + 0.02))
        for k, i in enumerate(has):
            buf[i]['crop_emb'] = ce[k]
        rows.extend(buf)
        buf.clear()
        print(f'\r  {len(rows)}/{len(paths)}', end='', flush=True)

    # Bounded prefetch (~4 batches in flight): caps RAM on 3k-5k photo shoots instead of queueing all at once.
    max_inflight = max(batch * 4, 64)
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:  # PIL/cv2 release the GIL
        it = iter(paths)
        pending = deque()
        for _ in range(min(max_inflight, len(paths))):
            pending.append(ex.submit(load, next(it), need_crop))
        model, head, txt, traits, dt, dev, iqa, non_photo_txt = siglip()
        fgaesq()
        while pending:
            r = pending.popleft().result()
            with contextlib.suppress(StopIteration):
                pending.append(ex.submit(load, next(it), need_crop))
            if r:
                buf.append(r)
            if len(buf) == batch:
                flush()
        if buf:
            flush()
    print()
    # Every score the ranking and the taste model read must be there (a refactor once dropped two silently).
    missing = {k for r in rows for k in ('emb', 'aesthetic', 'nima', 'musiq', 'fgaes', 'genre_sim', 'trait_sim', 'allure') if k not in r}
    assert not missing, f'embedding stage lost {missing}'
    if not keep:
        del model, head, iqa
        siglip.cache_clear()
        fgaesq.cache_clear()
        if dev == 'cuda':
            torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------- in-output feature cache

_CACHE_SKIP_KEYS = {'emb', 'genre_sim', 'trait_sim', 'crop_emb', 'rating', 'stars', 'rated',
                    'score', 'final', 'vlm', 'vlm_total', 'pick', 'rank', 'tie', 'file', 'flags', 'taste'}


def feature_cache_key(need_crop=False):
    import hashlib
    spec = repr((CACHE_VER, WORK, SIGLIP, list(GENRES), TRAITS, ALLURE, NON_PHOTO, AES_URL, bool(need_crop)))
    return hashlib.sha1(spec.encode()).hexdigest()[:12]


def _file_sig(path):
    try:
        st = os.stat(path)
        return os.path.normcase(path), int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return None


def load_feature_cache(out_dir, need_crop=False):
    """Load cached CPU/GPU features from <out_dir>/picker_cache.npz (allow_pickle=False).
    Returns {(norm_path, size, mtime_ns): row} or {} if missing/stale."""
    cache_path = os.path.join(out_dir, FEATURE_CACHE)
    if not os.path.isfile(cache_path):
        return {}
    try:
        with np.load(cache_path, allow_pickle=False) as zf:
            meta = json.loads(zf['index_json'].tobytes().decode('utf-8'))
            if meta.get('key') != feature_cache_key(need_crop):
                return {}
            emb = zf['emb']
            gsim = zf['genre_sim']
            tsim = zf['trait_sim']
            crop_idx = zf['crop_idx'] if 'crop_idx' in zf else np.array([], np.int32)
            crop_emb = zf['crop_emb'] if 'crop_emb' in zf else None
            crop_map = {int(idx): crop_emb[k].astype(np.float32) for k, idx in enumerate(crop_idx)} if crop_emb is not None else {}
            out = {}
            for i, entry in enumerate(meta.get('entries', [])):
                sig = (entry['norm'], int(entry['size']), int(entry['mtime_ns']))
                r = dict(entry['row'])
                if r.get('face_box') is not None:
                    r['face_box'] = tuple(r['face_box'])
                r['emb'] = emb[i].astype(np.float32)
                r['genre_sim'] = gsim[i].astype(np.float32)
                r['trait_sim'] = tsim[i].astype(np.float32)
                r['crop_emb'] = crop_map.get(i)
                out[sig] = r
            return out
    except Exception:
        return {}


def save_feature_cache(out_dir, rows, need_crop=False):
    """Save CPU/GPU features into <out_dir>/picker_cache.npz atomically (no caches outside out_dir)."""
    if not rows:
        return
    os.makedirs(out_dir, exist_ok=True)
    entries, embs, gsims, tsims, c_idx, c_embs = [], [], [], [], [], []
    for r in rows:
        sig = _file_sig(r['path'])
        if not sig or 'emb' not in r:
            continue
        idx = len(entries)
        clean = {k: (None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                 for k, v in r.items() if k not in _CACHE_SKIP_KEYS}
        entries.append(dict(norm=sig[0], size=sig[1], mtime_ns=sig[2], row=clean))
        embs.append(np.asarray(r['emb'], np.float16))
        gsims.append(np.asarray(r['genre_sim'], np.float16))
        tsims.append(np.asarray(r['trait_sim'], np.float16))
        if need_crop and r.get('crop_emb') is not None:
            c_idx.append(idx)
            c_embs.append(np.asarray(r['crop_emb'], np.float16))
    if not entries:
        return
    payload = dict(
        index_json=np.frombuffer(
            json.dumps(dict(key=feature_cache_key(need_crop), entries=entries), ensure_ascii=False,
                       default=lambda o: o.item() if isinstance(o, np.generic) else list(o)).encode('utf-8'),
            dtype=np.uint8),
        emb=np.stack(embs),
        genre_sim=np.stack(gsims),
        trait_sim=np.stack(tsims),
        crop_idx=np.array(c_idx, np.int32),
        crop_emb=np.stack(c_embs) if c_embs else np.zeros((0, embs[0].shape[0]), np.float16),
    )
    dst = os.path.join(out_dir, FEATURE_CACHE)
    tmp = dst + '.tmp.npz'
    try:
        np.savez(tmp, **payload)
        os.replace(tmp, dst)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def embed_cached(paths, out_dir, need_crop=False):
    """Reuse <out_dir>/picker_cache.npz for unchanged photos; always re-read mutable ratings fresh."""
    cached = load_feature_cache(out_dir, need_crop=need_crop)
    hits, misses = {}, []
    for p in paths:
        sig = _file_sig(p)
        if sig and sig in cached:
            r = dict(cached[sig])
            r['path'] = p
            for k in ('sharp', 'aesthetic', 'nima', 'musiq', 'fgaes', 'allure'):
                if r.get(k) is None:
                    r[k] = float('nan')
            hits[p] = r
        else:
            misses.append(p)
    if hits:  # mutable ratings (.xmp sidecar / embedded XMP) are never trusted from cache
        xmp_by_dir = {}
        for d in {os.path.dirname(r['path']) for r in hits.values()}:
            xs = set()
            with contextlib.suppress(OSError):
                for entry in os.scandir(d):
                    if entry.name.lower().endswith('.xmp'):
                        xs.add(os.path.normcase(entry.path))
            xmp_by_dir[d] = xs
        hit_rows = list(hits.values())
        with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:
            for r, rat in zip(hit_rows, ex.map(
                    lambda p: quick_rating(p, xmp_files=xmp_by_dir.get(os.path.dirname(p))),
                    [r['path'] for r in hit_rows])):
                r['rating'] = rat
    fresh = {}
    if misses:
        if hits:
            log(f'feature cache: {len(hits)} reused, {len(misses)} new to analyse')
        for r in embed_all(misses, need_crop=need_crop):
            fresh[r['path']] = r
    elif hits:
        log(f'feature cache: all {len(hits)} photos reused from {FEATURE_CACHE}')
    rows = [hits[p] if p in hits else fresh[p] for p in paths if p in hits or p in fresh]
    if misses or len(rows) != len(cached):
        save_feature_cache(out_dir, rows, need_crop=need_crop)
    return rows


# ---------------------------------------------------------------- grouping + scoring

def scenes(rows, gap, sim, max_span=SCENE_MAX_SPAN, anchor_sim=SCENE_ANCHOR_SIM):
    """Chain shots into scenes: consecutive, close in time, and similar (SigLIP cosine),
    bounded by the scene's anchor so a long walk/pan cannot drift into one giant scene."""
    rows.sort(key=lambda r: (r['time'], r['path']))
    sid, anchor = 0, None
    for i, r in enumerate(rows):
        if i == 0:
            anchor = r
        else:
            prev = rows[i - 1]
            same_prev = (r['time'] - prev['time'] <= gap and float(r['emb'] @ prev['emb']) >= sim)
            same_anchor = (r['time'] - anchor['time'] <= max_span and float(r['emb'] @ anchor['emb']) >= min(sim, anchor_sim))
            if not (same_prev and same_anchor):
                sid += 1
                anchor = r
        r['scene'] = sid
    return sid + 1 if rows else 0


def events(rows, gap=OUTING_GAP):
    """Split the shoot into outings at gaps > 2h so a busy day can't crowd out a quiet one."""
    eid = 0
    for i, r in enumerate(rows):  # rows are time-sorted by scenes()
        if i and r['time'] - rows[i - 1]['time'] > gap:
            eid += 1
        r['event'] = eid


def z(a):
    """Standard scores; an unknown value (NaN) scores 0, the average."""
    a = np.asarray(a, float)
    m, out = np.isfinite(a), np.zeros(a.shape)
    if m.sum() > 1:
        v = a[m]
        if s := float(v.std()):
            out[m] = (v - v.mean()) / s
    return out


def zgroup(vals, keys):
    """z-score within each group (genre); singleton/constant/NaN entries get 0."""
    vals = np.asarray(vals, float)
    if not len(vals):
        return np.zeros(0, float)
    _, inv = np.unique(np.asarray(keys), return_inverse=True)
    fin = np.isfinite(vals)
    n = np.bincount(inv, weights=fin)
    mean = np.divide(np.bincount(inv, weights=np.where(fin, vals, 0.0)), n, out=np.zeros_like(n), where=n > 0)
    diff = np.where(fin, vals - mean[inv], 0.0)
    sd = np.sqrt(np.divide(np.bincount(inv, weights=diff * diff), n, out=np.zeros_like(n), where=n > 1))[inv]
    return np.divide(diff, sd, out=np.zeros_like(vals), where=fin & (n[inv] > 1) & (sd > 0))


def in_focus(r, gate):
    """Passes the blur gate: sharpest region, or the eyes / face (an f/1.4 portrait is mostly bokeh),
    or nothing measurable at all (low-key frames), or blur that is meant."""
    vals = [r['sharp'], r.get('eye_focus'), r.get('face_sharp')]
    return (not np.isfinite(r['sharp']) or intentional_blur(r)
            or any(v is not None and np.isfinite(v) and v >= gate for v in vals))


def group_basis(main, worst, median, n):
    """One rule for blinks and darkness. Portrait or pair: the worst face spoils it. Group of 3+: someone
    is always mid-blink or in shadow, so the main (largest) face or the group's median, whichever is worse."""
    if main is None:
        return None
    return min(main, median if median is not None else main) if n >= 3 else (worst if worst is not None else main)


def eyes_basis(r):
    return group_basis(r.get('eyes_open'), r.get('eyes_open_min'), r.get('eyes_open_med'), r.get('n_eyes', 1))


def shut_eyes_basis(r):
    v = eyes_basis(r)
    return 1.0 if v is None else v


def subject_lum(r):
    """Brightness of the people the photo is about (None: no face)."""
    return group_basis(r.get('face_lum'), r.get('face_lum_min'), r.get('face_lum_med'), r.get('n_main', 1))


def intentional_blur(r):
    return r['genre'] == 'abstract' or (r['exposure'] is not None and r['exposure'] >= 1 / 15)


def score_terms(rows):
    """score()'s parts before weighting, signed so higher is better: score = sum(W[term] * term) + taste.
    train_taste.py fits W on these, against your own picks."""
    sharp_on = np.array([not intentional_blur(r) for r in rows], float)
    # Subject focus: the eyes when MediaPipe found them, else the face box. In a burst this is what
    # separates the frame focused on the eye from the one focused on the ear. (None -> nan.)
    subj = np.array([r['eye_focus'] if r.get('eye_focus') is not None else r.get('face_sharp') for r in rows], float)
    fsz = np.zeros(len(rows))
    m = np.isfinite(subj)
    if m.any():
        fsz[m] = z(np.log1p(subj[m]))
    sharp = np.array([r['sharp'] for r in rows], float)
    sharp = np.where(np.isfinite(sharp), sharp, np.nanmedian(sharp) if np.isfinite(sharp).any() else 0.0)
    # AesPred v2.5 + NIMA + MUSIQ (each z-scored), half within genre: they love sunsets and punish street
    # clutter. Each alone predicts my stars about equally (0.60 on 58 clean events); v2.5 is the weakest
    # on the Cyprus ComicCon picks (0.44), but the ensemble holds up where any one of them swings by folder.
    # Q-ReAlign-mini (pyiqa, expert-rated aesthetics) was tried: 0.57 alone, and it lowered the mix.
    aes = sum(z([r.get(k, 0.0) for r in rows]) for k in ('aesthetic', 'nima', 'musiq'))
    # Group shots (3+ main faces) get their own normalization bucket so indoor groups don't lose to solo portraits.
    norm_group = ['group' if (r.get('n_main') or 0) >= 3 else r['genre'] for r in rows]
    # Someone's eyes shut (blink > 0.5 on any main face) is a flaw in every genre, groups most of all.
    eyes = np.array([shut_eyes_basis(r) for r in rows])
    # A dark subject (face below DARK_FACE), not a dark frame: spot-lit stage performers on black score
    # 110-160, candle-lit faces 60-120; the dark shots I deleted from Icon 2026 day 2 were 24-45.
    flum = np.array([subject_lum(r) for r in rows], float)
    allure = np.array([r.get('allure', np.nan) for r in rows], float)
    smiles = np.array([r.get('smile') if r.get('smile') is not None else np.nan for r in rows], float)
    smile_bonus = np.where((eyes >= EYES_SHUT) & np.isfinite(smiles), np.clip(smiles, 0.0, 1.0), 0.0)
    # Respect explicit review-page stars first, then file ratings (even under --no-tag-originals).
    eff_rating = [r['stars'] if r.get('stars') is not None else r.get('rating') for r in rows]
    return dict(
        sharp=sharp_on * z(np.log1p(sharp)),
        clip=-np.maximum(0, np.array([r['clipped'] for r in rows]) - 0.02),
        face=np.minimum(1, np.array([r['face_area'] for r in rows]) * 40),  # 0 without a face
        face_sharp=sharp_on * fsz,
        aesthetic=0.3 * z(aes) + 0.7 * zgroup(aes, norm_group),
        fgaes=z([r.get('fgaes', np.nan) for r in rows]),
        allure=np.nan_to_num(np.clip((allure - ALLURE_SCALE[0]) / ALLURE_SCALE[1], 0, 3)),
        edited=np.array([r['edited'] for r in rows], float),
        rated=np.array([(max(v, 0) - 2.5) / 2.5 if v is not None else 0 for v in eff_rating]),
        blink=-np.clip((EYES_SHUT - eyes) / EYES_SHUT, 0, 1),
        dark_face=-np.nan_to_num(np.clip((DARK_FACE - flum) / 40, 0, 1)),
        smile=smile_bonus,
        non_photo=-np.array([bool(r.get('non_photo')) for r in rows], float))


def score(rows, taste=None):
    """r['score'] = sum(W[term] * term) + W['taste'] * z(taste), the taste model's predictions if given."""
    wterms = {k: W[k] * v for k, v in score_terms(rows).items() if W.get(k)}
    s = sum(wterms.values(), np.zeros(len(rows)))
    if taste is not None:
        if W.get('taste'):
            wterms['taste'] = W['taste'] * z(taste)
            s = s + wterms['taste']
        pct = 100 * (np.argsort(np.argsort(-np.asarray(taste))) + 1) / len(rows)  # 1 = your likeliest keeper
        for r, p in zip(rows, pct):
            r['taste'] = float(p)
    for i, (r, v) in enumerate(zip(rows, s)):
        r['score'] = float(v)
        # Compact weighted breakdown for the review UI ("why did this frame win?").
        r['parts'] = {k: round(float(vals[i]), 2) for k, vals in wterms.items() if abs(float(vals[i])) >= 0.05}


def scene_order(rows):
    """Each scene's frames best first, and the scenes best first; r['n_scene'] = the scene's size."""
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r['scene'], []).append(r)
    for grp in by_scene.values():
        grp.sort(key=lambda r: -r['score'])
        for r in grp:
            r['n_scene'] = len(grp)
    return sorted(by_scene.values(), key=lambda g: -g[0]['score'])


def candidates(order, cap, alt_margin=None):
    """What the VLM judges: every scene's best frame first (including 1-image scenes), then competitive
    burst alternates before distant burst rejects, up to cap.

    When len(order) > cap (huge 2k-5k shoots), reserves up to 20% of cap for close-call runner-up burst
    frames (g[1]) of the top scenes so bursts still get VLM eye/expression tie-breaking, while allocating
    hero slots proportionally across outings (events) so quiet outings aren't starved."""
    if not order or cap <= 0:
        return []
    scores = np.array([g[0]['score'] for g in order], float)
    sd = float(scores.std()) or 1.0
    if len(order) <= cap:
        heroes = [g[0] for g in order]
        close, far = [], []
        for g in order:
            hero = g[0]
            hero_flagged = shut_eyes_basis(hero) < EYES_SHUT or (subject_lum(hero) or 255) < 50
            for idx_in_scene, r in enumerate(g[1:], 1):
                is_close = (alt_margin is None) or (
                    idx_in_scene <= 2 and (hero_flagged or (hero['score'] - r['score']) <= alt_margin * sd))
                (close if is_close else far).append(r)
        close.sort(key=lambda r: -r['score'])
        if alt_margin is not None:  # skip clearly hopeless burst frames to save VLM time
            return (heroes + close)[:cap]
        far.sort(key=lambda r: -r['score'])
        return (heroes + close + far)[:cap]

    # Huge shoot (more scenes than VLM cap): reserve up to 20% for close-call g[1] burst alternates
    # and spread hero slots across outings so quiet outings keep fair representation.
    alt_cap = min(cap // 5, sum(1 for g in order if len(g) > 1))
    hero_cap = cap - alt_cap
    by_ev = {}
    for g in order:
        by_ev.setdefault(g[0].get('event', 0), []).append(g)
    roots = {e: np.sqrt(len(gs)) for e, gs in by_ev.items()}
    rsum = sum(roots.values()) or 1.0
    chosen_groups, taken = [], set()
    for e, gs in by_ev.items():
        q = min(len(gs), max(1, int(round(hero_cap * roots[e] / rsum))))
        for g in gs[:q]:
            chosen_groups.append(g)
            taken.add(id(g))
    for g in order:  # top up remaining hero slots by global score
        if len(chosen_groups) >= hero_cap:
            break
        if id(g) not in taken:
            chosen_groups.append(g)
            taken.add(id(g))
    chosen_groups.sort(key=lambda g: -g[0]['score'])
    chosen_groups = chosen_groups[:hero_cap]
    heroes = [g[0] for g in chosen_groups]
    close_alts = []
    margin = (alt_margin if alt_margin is not None else 1.2) * sd
    for g in chosen_groups:
        if len(g) > 1:
            hero = g[0]
            hero_flagged = shut_eyes_basis(hero) < EYES_SHUT or (subject_lum(hero) or 255) < 50
            if hero_flagged or (hero['score'] - g[1]['score']) <= margin:
                close_alts.append(g[1])
    close_alts.sort(key=lambda r: -r['score'])
    picked_alts = close_alts[:alt_cap]
    # Backfill any unused alt slots with remaining unjudged scene heroes so cap is fully utilized.
    rem = cap - len(heroes) - len(picked_alts)
    if rem > 0:
        used_g = {id(g) for g in chosen_groups}
        extra_heroes = [g[0] for g in order if id(g) not in used_g][:rem]
        heroes = heroes + extra_heroes
    return (heroes + picked_alts)[:cap]


def parse_topk(spec, n_total, n_heroes):
    """Parse --topk: None (smart sublinear default), '0' (one per scene), integer '50', or percent '25%'.
    Percent applies to distinct scenes (n_heroes), so bursty shoots aren't inflated."""
    if spec is None:
        # Preserves ~50% up to 500 photos (234->117, 500->250), then grows sublinearly (1000->333, 3000->450).
        auto = max(20, -(-n_total // 2)) if n_total <= 500 else min(450, 250 + (n_total - 500) // 6)
        return min(n_heroes, auto) if n_heroes else auto
    s = str(spec).strip()
    if s.endswith('%'):
        pct = float(s[:-1])
        if pct <= 0 or pct > 100:
            raise ValueError(f'--topk percentage must be in (0, 100] (got {spec})')
        return max(1, min(n_heroes or 1, round((n_heroes or n_total) * pct / 100.0)))
    v = int(s)
    if v < 0:
        raise ValueError(f'--topk must be >= 0 (got {spec})')
    return v


def select(cands, topk, diversity=1.0):
    """Greedy top-K: score minus redundancy (MMR on SigLIP) under per-event quotas (~sqrt of size).
    diversity: multiplier on the MMR redundancy penalty (1.0 = default; >1 more diverse, <1 tighter)."""
    if not cands:
        return []
    if not topk:  # one per scene, everything
        return sorted(cands, key=lambda r: -r['final'])
    evs = np.array([r['event'] for r in cands], int)
    ev = np.bincount(evs)
    root = np.sqrt(ev)
    quota = np.maximum(1, np.ceil(topk * root / root.sum())).astype(int)
    out, used = [], np.zeros(len(ev), int)
    E = np.stack([r['emb'] for r in cands])
    T = np.array([r['time'] for r in cands], float)
    finals = np.array([r['final'] for r in cands], float)
    sd = float(finals.std())
    unit, floor = sd or 1.0, float(finals.mean()) - STOP_SD * sd
    div = max(0.0, float(diversity))
    alive = np.ones(len(cands), bool)
    near, stack = np.zeros(len(cands)), np.zeros(len(cands))
    while len(out) < topk and alive.any():
        adj = finals - unit * div * (near + stack)
        good = alive & (adj >= floor)
        if not good.any():
            if out:
                break
            good = alive
        # An outing with nothing above the floor gives up the rest of its share.
        open_ = good & (used[evs] < quota[evs])
        pool = open_ if open_.any() else good
        bi = int(np.argmax(np.where(pool, adj, -np.inf)))
        best = cands[bi]
        out.append(best)
        alive[bi] = False
        used[evs[bi]] += 1
        sim = E @ best['emb']
        alive &= sim < DUP_SIM
        w = np.where(np.abs(T - best['time']) > REVISIT_GAP, REVISIT_COST, 1.0)
        near = np.maximum(near, w * np.maximum(0.0, sim - NEAR_SIM) / NEAR_SPREAD)
        stack += w * np.maximum(0.0, sim - SESSION_SIM) / SESSION_K
    return out


def find_close_calls(order, picks, max_gap=0.20, pareto_gap=0.45):
    """Identify hard-to-pick burst alternates: returns [(hero, runner_up, reason), ...] in pick rank order.
    Marks qualifying runner-ups with r['close_call'] = True for the review UI (even if --burst-ties is off)."""
    if not picks:
        return []
    # Measure score spread across all scene heroes (not just the tight top picks), with a sensible floor.
    all_finals = np.array([g[0]['final'] for g in order if g and 'final' in g[0]], float)
    unit = max(float(all_finals.std()) if len(all_finals) > 1 else 1.0, 0.75)
    by_scene = {g[0]['scene']: g for g in order if g}
    out = []
    for hero in sorted(picks, key=lambda r: r.get('rank', 10**9)):
        g = by_scene.get(hero['scene'], [])
        alts = [r for r in g if r is not hero and not rejected(r)
                and shut_eyes_basis(r) >= EYES_SHUT and r.get('vlm', {}).get('awkward', 0) <= 0.8]
        if not alts:
            continue
        best_alt = max(alts, key=lambda r: r['final'])
        gap = hero['final'] - best_alt['final']
        reason = None
        if gap <= max_gap * unit:
            reason = 'score tie'
        elif gap <= pareto_gap * unit:
            # Pareto-incomparable: runner-up clearly wins on expression, VLM striking/rating, or eye sharpness.
            h_sm, a_sm = hero.get('smile') or 0.0, best_alt.get('smile') or 0.0
            hv, av = hero.get('vlm') or {}, best_alt.get('vlm') or {}
            if a_sm - h_sm >= 0.25:
                reason = 'better smile'
            elif (av.get('striking', 0) - hv.get('striking', 0)) >= 0.25 or (av.get('rating', 0) - hv.get('rating', 0)) >= 0.35:
                reason = 'stronger VLM appeal'
            elif (best_alt.get('eye_focus') or 0) > max(0.15, 1.8 * (hero.get('eye_focus') or 0)):
                reason = 'sharper eyes'
        if reason:
            best_alt['close_call'] = True
            hero['close_call'] = True
            out.append((hero, best_alt, reason))
    return out


def apply_burst_ties(order, picks, max_share=0.15):
    """When --burst-ties is enabled, keep the runner-up alongside the hero for hard-to-pick bursts
    (labelled rank a/b, e.g. 007a_... and 007b_...), capped at max_share of picks."""
    ties = find_close_calls(order, picks)
    cap = max(2, round(len(picks) * max_share)) if picks else 0
    added = []
    for hero, alt, _ in ties[:cap]:
        hero['tie'] = 'a'
        alt['pick'], alt['rank'], alt['tie'] = True, hero['rank'], 'b'
        added.append(alt)
    return added


# ---------------------------------------------------------------- taste model

# Scalar inputs of the trained taste model, and the transform shared by training and inference.
SCAL = ['aesthetic', 'nima', 'musiq', 'sharp', 'contrast', 'entropy', 'colorfulness', 'clipped', 'n_faces',
        'face_area', 'face_sharp', 'exposure', 'focal', 'fnumber', 'iso', 'aspect', 'hour',
        'eyes_open', 'eyes_open_min', 'smile', 'gaze', 'yaw', 'fgaes', 'allure']
COLOUR = ('colorfulness', 'contrast', 'entropy', 'clipped')  # what a Picasa edit moves; left out if the model says so


_DROPPED_COLOUR = frozenset({'colorfulness', 'contrast', 'entropy'})


def taste_scalars(scal, median=None, names=SCAL):
    """Logs where the scale is multiplicative; NaN -> median (training's, at inference) + missing flags."""
    X = np.asarray(scal, np.float64).copy()
    for j, k in enumerate(names):
        if k in ('sharp', 'face_sharp', 'iso'):
            X[:, j] = np.log1p(np.maximum(X[:, j], 0))
        elif k in ('exposure', 'focal', 'fnumber'):
            X[:, j] = np.log(np.maximum(X[:, j], 1e-4))
    miss = np.isnan(X)
    if median is None:
        median = np.nanmedian(X, 0)
    X = np.where(miss, median, X)
    flags = miss[:, [names.index(k) for k in ('exposure', 'focal', 'fnumber', 'iso', 'eyes_open')]].astype(float)
    return np.hstack([X, flags]), median


def taste_features(rows, need_crop=True):
    """What the taste model reads, per photo (training and runs build it the same way)."""
    def f(k):
        default = 0.0 if k in _DROPPED_COLOUR else np.nan
        return np.array([default if r.get(k) is None else float(r[k]) for r in rows])
    crop_ok = np.array([r.get('crop_emb') is not None for r in rows], float)
    zt = np.zeros(len(TRAITS), np.float32)
    if need_crop:
        z1152 = np.zeros(1152, np.float32)
        crop = np.array([r['crop_emb'] if r.get('crop_emb') is not None else z1152 for r in rows], np.float32)
    else:
        crop = None
    return dict(emb=np.array([r['emb'] for r in rows], np.float32),
                gsim=np.array([r['genre_sim'] for r in rows], np.float32),
                tsim=np.array([r['trait_sim'] if r.get('trait_sim') is not None else zt for r in rows], np.float32),
                crop=crop, crop_ok=crop_ok, scal=np.stack([f(k) for k in SCAL], 1))


def taste_inputs(F, bundle):
    """The trained model's input matrix, exactly as train_taste.py built it: SigLIP squeezed to 64 dims,
    genre similarities, then whichever optional blocks it was trained with (appeal similarities, the
    person crop), and scalars minus the colour stats an edit moves -- centred on this run."""
    names = bundle['scal_names']
    C, _ = taste_scalars(F['scal'][:, [SCAL.index(k) for k in names]], bundle['scal_median'], names)
    drop_cols = [names.index(k) for k in COLOUR if k in names]
    if drop_cols:
        C = np.delete(C, drop_cols, 1)
    parts = [bundle['pca'].transform(F['emb']), F['gsim']]
    if 'traits' in bundle.get('blocks', ()):
        parts.append(F['tsim'])
    if 'crop' in bundle.get('blocks', ()):
        parts += [bundle['pca_crop'].transform(F['crop']) * F['crop_ok'][:, None], F['crop_ok'][:, None]]
    X = np.hstack(parts + [C])
    return X - X.mean(0)


def taste_predict(bundle, rows):
    """The taste model's score per photo (a classifier's decision_function, a LightGBM ranker's predict),
    optionally blended with a v5 full-1152-dim linear SigLIP probe."""
    F = taste_features(rows, need_crop=('crop' in bundle.get('blocks', ())))
    m = bundle['model']
    pred = (m.decision_function if hasattr(m, 'decision_function') else m.predict)(taste_inputs(F, bundle))
    lp = bundle.get('linear_probe')
    blend = float(bundle.get('probe_blend', 0.0))
    if lp is not None and blend > 0.0:
        emb_c = F['emb'] - F['emb'].mean(0, keepdims=True)
        lp_pred = (lp.decision_function if hasattr(lp, 'decision_function') else lp.predict)(emb_c)
        return (1.0 - blend) * z(pred) + blend * z(lp_pred)
    return pred


def adopt(bundle):
    """Use the score weights train_taste.py tuned for this taste model (bundle['W'], e.g. how much the
    model counts against the aesthetic scores). Whatever the bundle lacks stays hand-set."""
    if not bundle:
        return
    if bundle.get('W'):
        W.update({k: v for k, v in bundle['W'].items() if W.get(k) != 0})  # a term set to 0 in W stays off
    else:  # untuned: trust the model by its within-shoot AUC, fully from 0.65
        auc = bundle['spec']['auc']
        W['taste'] = W_HAND['taste'] * (min(1.0, max(0.0, (auc - 0.5) / 0.15)) if np.isfinite(auc) else 0.0)


def load_taste_model():
    import pickle
    try:
        with open(TASTE_MODEL, 'rb') as f:
            bundle = pickle.load(f)
        return bundle if bundle['spec'].get('version') in (4, 5) else None  # older: retrain with train_taste.py
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError, KeyError):
        return None


# ---------------------------------------------------------------- GPU stage 2: VLM

class Vlm:
    def __init__(self, name=VLM):
        import torch
        from huggingface_hub.utils import enable_progress_bars
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(name)
        self.proc.tokenizer.padding_side = 'left'
        # NF4, which the 8B model needs to fit 16GB. Quantized once and kept next to the HF cache:
        # later runs read 6.7GB instead of 17GB and skip the quantization pass.
        cached = nf4_dir(name)
        fast = os.path.isfile(os.path.join(cached, 'config.json'))
        if not fast:
            log(f'first VLM load: downloading {name} (~17 GB, once) and saving a 4-bit copy')
            enable_progress_bars()
        quant = {} if fast else dict(quantization_config=BitsAndBytesConfig(  # the copy's config already says NF4
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16))
        self.model = AutoModelForImageTextToText.from_pretrained(
            cached if fast else name, dtype=torch.bfloat16, device_map='cuda', **quant).eval()
        if not fast:
            log(f'saving a 4-bit copy for faster loads next time -> {cached}')
            tmp = cached + '.part'
            try:
                shutil.rmtree(tmp, ignore_errors=True)
                self.model.save_pretrained(tmp)
                os.replace(tmp, cached)  # only a complete copy ever appears under the real name
            except OSError as e:
                shutil.rmtree(tmp, ignore_errors=True)
                log(f'  could not save it ({e}); loading the slow way again next time')
        tok = self.proc.tokenizer
        tid = lambda s: tok.encode(s, add_special_tokens=False)[0]
        self.yes, self.no = tid('Yes'), tid('No')
        self.digits = [tid(str(i)) for i in range(1, 6)]
        self.target_ids = torch.tensor([self.yes, self.no, *self.digits], dtype=torch.long, device='cuda')
        self.vision_end = tok.convert_tokens_to_ids('<|vision_end|>')

    def _inputs(self, imgs, qs):
        msgs = [[{'role': 'user', 'content': [{'type': 'image', 'image': im}, {'type': 'text', 'text': q}]}]
                for im, q in zip(imgs, qs)]
        return self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors='pt', padding=True, enable_thinking=False).to('cuda')

    def ask(self, paths, questions, group=4, chunk=64):
        """Every question about every photo: one list of answers per photo. questions: [(text, kind)];
        kind 'yn' -> P(yes), 'rate' -> expected value of the 1-5 digit.

        Each photo's image (and the prompt before it) is read once, `group` same-sized photos at a time --
        same size, same prompt length, so no padding -- and every question then continues from that
        cache in one batch. On the Cyprus ComicCon photos: 0.23 s/photo vs 1.07 for a full pass per question, and
        closer to one-at-a-time answers than batching mixed prompts was (padding was the bigger drift).
        """
        torch = self.torch
        tails = []  # each question's prompt after the image: the only part that differs
        for q, _ in questions:
            s = self.proc.apply_chat_template(
                [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tails.append(self.proc.tokenizer.encode(s.split('<|vision_end|>', 1)[1], add_special_tokens=False))
        T = torch.full((len(tails), max(map(len, tails))), self.proc.tokenizer.pad_token_id, dtype=torch.long)
        for j, t in enumerate(tails):
            T[j, :len(t)] = torch.tensor(t)  # right-padded: the pads come after each row's last real token
        nq = len(questions)
        T_cuda = T.cuda()
        last = [len(t) - 1 for t in tails]
        keep = sorted(set(last))  # logits only where a question ends: ~30x less lm_head work and memory
        keep_t = torch.tensor(keep, device='cuda')
        pos_t = torch.tensor([keep.index(l) for l in last], dtype=torch.long, device='cuda')
        out = [None] * len(paths)
        if not paths:
            return out
        chunks = [range(c, min(c + chunk, len(paths))) for c in range(0, len(paths), chunk)]
        with ThreadPoolExecutor(8) as ex:
            futs = [ex.submit(upright, paths[i], VLM_SIDE) for i in chunks[0]]
            for ci, ids in enumerate(chunks):  # decode next chunk on CPU while GPU runs this chunk
                imgs = {i: f.result() for i, f in zip(ids, futs)}
                futs = [ex.submit(upright, paths[i], VLM_SIDE) for i in chunks[ci + 1]] if ci + 1 < len(chunks) else []
                by_size = {}
                for i in ids:
                    by_size.setdefault(imgs[i].size, []).append(i)
                for same in by_size.values():
                    for g in range(0, len(same), group):
                        grp = same[g:g + group]
                        x = self._inputs([imgs[i] for i in grp], [questions[0][0]] * len(grp))
                        n = int((x['input_ids'][0] == self.vision_end).nonzero()[-1]) + 1
                        with torch.no_grad():
                            cache = self.model(input_ids=x['input_ids'][:, :n], attention_mask=x['attention_mask'][:, :n],
                                               mm_token_type_ids=x['mm_token_type_ids'][:, :n],
                                               pixel_values=x['pixel_values'], image_grid_thw=x['image_grid_thw'],
                                               use_cache=True, logits_to_keep=1).past_key_values
                            cache.batch_repeat_interleave(nq)
                            lg = self.model(input_ids=T_cuda.repeat(len(grp), 1), past_key_values=cache,
                                            use_cache=False, logits_to_keep=keep_t).logits
                            # Slice only the 7 target vocab tokens and each question's end position before fp32/CPU (36->1 syncs/group).
                            rows_t = torch.arange(len(grp) * nq, device='cuda')
                            lg7 = lg.index_select(-1, self.target_ids)[rows_t, pos_t.repeat(len(grp))].float().cpu().numpy()
                            del cache, lg
                        for a, i in enumerate(grp):
                            base_idx = a * nq
                            out[i] = [self._read(lg7[base_idx + j], kind)
                                      for j, (_, kind) in enumerate(questions)]
                print(f'\r  {ids[-1] + 1}/{len(paths)}', end='', flush=True)
        print()
        return out

    @staticmethod
    def _read(logits7, kind):
        v = logits7[:2] if kind == 'yn' else logits7[2:]
        p = np.exp(v - v.max())
        p /= p.sum()
        return float(p[0]) if kind == 'yn' else float(p @ np.arange(1.0, 6.0))

    def pick_burst(self, paths, perm_avg=True):
        """Compare 2-5 burst frames side-by-side in one forward pass (with optional reversed-order
        permutation averaging to cancel slot bias). Returns (winner_idx, probs_list)."""
        k = len(paths)
        if k <= 1:
            return 0, [1.0] * k
        torch = self.torch
        with ThreadPoolExecutor(min(k, 4)) as ex:
            imgs = list(ex.map(lambda p: upright(p, VLM_SIDE), paths))
        tids = self.target_ids[2:2 + k]  # token IDs for '1'..'k'

        def _score(fs):
            content = []
            for idx, im in enumerate(fs, 1):
                content.append({'type': 'text', 'text': f'Image {idx}:'})
                content.append({'type': 'image', 'image': im})
            content.append({'type': 'text', 'text': (
                f'These {k} photos are from the same burst. Which frame (1 to {k}) is the sharpest, '
                f'best-exposed keeper with the best expression? Answer with a single digit.')})
            x = self.proc.apply_chat_template(
                [[{'role': 'user', 'content': content}]], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt', padding=True, enable_thinking=False).to('cuda')
            with torch.no_grad():
                lg = self.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1]
                v = lg.index_select(-1, tids).float().cpu().numpy()
                del lg
            e = np.exp(v - v.max())
            return e / e.sum()

        p = _score(imgs)
        if perm_avg:
            p = 0.5 * (p + _score(imgs[::-1])[::-1])
        return int(np.argmax(p)), [float(v) for v in p]

    def captions(self, paths, batch=24):  # 24: 1.4x faster than 8, same captions (greedy)
        if not paths:
            return []
        out = []
        batches = [paths[i:i + batch] for i in range(0, len(paths), batch)]
        with ThreadPoolExecutor(8) as ex:
            futs = [ex.submit(upright, p, VLM_SIDE) for p in batches[0]]
            for bi, some in enumerate(batches):
                imgs = [f.result() for f in futs]
                futs = [ex.submit(upright, p, VLM_SIDE) for p in batches[bi + 1]] if bi + 1 < len(batches) else []
                x = self._inputs(imgs, [CAPTION_Q] * len(some))
                with self.torch.no_grad():
                    g = self.model.generate(**x, max_new_tokens=64, do_sample=False)
                out += self.proc.batch_decode(g[:, x['input_ids'].shape[1]:], skip_special_tokens=True)
        return [parse_caption(t) for t in out]

    def close(self):
        if hasattr(self, 'model'):
            del self.model
            self.torch.cuda.empty_cache()


def find_llama_server():
    """Locate a llama-server executable: $LLAMA_SERVER, PATH, or CACHE_DIR/llama-bin/."""
    env = os.environ.get('LLAMA_SERVER')
    if env and os.path.isfile(env):
        return env
    exe = shutil.which('llama-server')
    if exe:
        return exe
    cand = os.path.join(CACHE_DIR, 'llama-bin', 'llama-server.exe' if os.name == 'nt' else 'llama-server')
    return cand if os.path.isfile(cand) else None


def resolve_vlm_spec(backend='auto'):
    """Resolve the active VLM backend -> ('gguf', repo, gguf, mmproj) or ('hf', VLM)."""
    if backend == 'hf':
        return ('hf', VLM)
    if backend == 'gguf-fast':
        return ('gguf', *VLM_GGUF_FAST)
    if backend == 'gguf':
        return ('gguf', *VLM_GGUF)
    return ('gguf', *VLM_GGUF) if find_llama_server() else ('hf', VLM)


def vlm_id_str(spec=None):
    """Stable identifier for the resolved VLM backend (used in vlm_key and logs)."""
    spec = spec or resolve_vlm_spec('auto')
    return f'gguf:{spec[1]}/{spec[2]}' if spec[0] == 'gguf' else spec[1]


def _extract_top_probs(tok_entry):
    out = {}
    tops = tok_entry.get('top_logprobs') or []
    if not tops and 'token' in tok_entry and 'logprob' in tok_entry:
        tops = [{'token': tok_entry['token'], 'logprob': tok_entry['logprob']}]
    for item in tops:
        t = item['token'].strip()
        lp = item.get('logprob')
        if lp is None or not math.isfinite(lp):
            continue
        out[t] = out.get(t, 0.0) + math.exp(lp)
    return out


def _build_compact_ask_grammar(questions):
    """Build a compact 1-pass prompt + N-token GBNF grammar for any list of (text, kind) questions."""
    if len(questions) == 1:
        q, kind = questions[0]
        g = 'root ::= [1-5]' if kind == 'rate' else 'root ::= ("Yes" | "No")'
        return q, g, 1
    lines = []
    for idx, (q, kind) in enumerate(questions, 1):
        clean_q = q.replace(' Answer with a single digit.', '').replace(' Answer yes or no.', '')
        lines.append(f'{idx}. {clean_q} ({"1-5" if kind == "rate" else "Yes/No"})')
    first_desc = 'a digit 1-5' if questions[0][1] == 'rate' else 'Yes or No'
    example = ' '.join('4' if k == 'rate' else ('Yes' if i % 2 else 'No') for i, (_, k) in enumerate(questions))
    prompt = (
        f'Answer all {len(questions)} questions about this photo on one line separated by single spaces, '
        f'with no numbering (1st is {first_desc}; e.g. "{example}"):\n' + '\n'.join(lines)
    )
    parts = []
    for i, (_, kind) in enumerate(questions):
        if i == 0:
            parts.append('[1-5]' if kind == 'rate' else '("Yes" | "No")')
        else:
            parts.append('(" 1" | " 2" | " 3" | " 4" | " 5")' if kind == 'rate' else '(" Yes" | " No")')
    return prompt, 'root ::= ' + ' '.join(parts), len(questions) + 4


def _parse_compact_ask_logprobs(resp_json, questions):
    """Extract calibrated expected ratings (1-5) and P(Yes) values from llama-server logprobs."""
    lp_content = (resp_json['choices'][0].get('logprobs') or {}).get('content') or []
    ans_toks = [te for te in lp_content if te.get('token', '').strip()]
    if len(ans_toks) < len(questions):
        txt = resp_json['choices'][0]['message'].get('content', '')
        raise ValueError(f'Expected {len(questions)} answer tokens, got {len(ans_toks)}: {txt!r}')
    vals = []
    for te, (_, kind) in zip(ans_toks[:len(questions)], questions):
        pmap = _extract_top_probs(te)
        if kind == 'rate':
            probs = np.array([pmap.get(str(d), 0.0) for d in range(1, 6)], dtype=float)
            s = probs.sum()
            if s > 0:
                vals.append(float((probs / s) @ np.arange(1.0, 6.0)))
            else:
                tok = te['token'].strip()
                vals.append(float(tok) if tok.isdigit() else 3.0)
        else:
            py = pmap.get('Yes', 0.0) + pmap.get('yes', 0.0)
            pn = pmap.get('No', 0.0) + pmap.get('no', 0.0)
            s = py + pn
            vals.append(float(py / s) if s > 0 else (1.0 if te['token'].strip().lower().startswith('y') else 0.0))
    return vals


def _parse_choice_logprobs(resp_json, k):
    """Extract a normalized probability distribution over choices '1'..'k' from top_logprobs."""
    lp_content = (resp_json['choices'][0].get('logprobs') or {}).get('content') or []
    if lp_content:
        pmap = _extract_top_probs(lp_content[0])
        probs = np.array([pmap.get(str(d), 0.0) for d in range(1, k + 1)], dtype=float)
        s = probs.sum()
        if s > 0:
            return probs / s
    txt = resp_json['choices'][0]['message'].get('content', '').strip()
    if txt.isdigit() and 1 <= int(txt) <= k:
        p = np.zeros(k)
        p[int(txt) - 1] = 1.0
        return p
    return np.full(k, 1.0 / k)


def _img_data_url(path, side=VLM_SIDE, quality=90):
    im = upright(path, side)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


class GgufVlm:
    """Local GGUF VLM backed by llama-server (CUDA/Metal/Vulkan). Drop-in API parity with Vlm."""

    def __init__(self, repo, gguf_file, mmproj_file, server_exe=None, np_slots=8, ctx_per_slot=2048):
        import httpx
        from huggingface_hub import hf_hub_download
        self.exe = server_exe or find_llama_server()
        if not self.exe:
            raise RuntimeError(
                'llama-server not found (install llama.cpp on PATH, set $LLAMA_SERVER, or put it in '
                f'{os.path.join(CACHE_DIR, "llama-bin")}; or pass --vlm-backend hf)')
        self.id = f'gguf:{repo}/{gguf_file}'
        self.np_slots = max(1, int(np_slots))
        self._proc = None
        self._client = None
        self._log_file = None

        def _dl(fn):
            try:
                return hf_hub_download(repo, fn, local_files_only=True)
            except OSError:
                os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
                log(f'downloading {repo}/{fn} (once)')
                return hf_hub_download(repo, fn)

        model_path, mmproj_path = _dl(gguf_file), _dl(mmproj_file)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        self.base_url = f'http://127.0.0.1:{port}'
        cmd = [
            self.exe, '-m', model_path, '--mmproj', mmproj_path,
            '-ngl', '99', '-fa', 'on',
            '-c', str(ctx_per_slot * self.np_slots),
            '-b', '4096', '-ub', '4096',
            '-np', str(self.np_slots),
            '--reasoning', 'off',
            '--host', '127.0.0.1', '--port', str(port), '--no-ui',
        ]
        self._log_file = tempfile.NamedTemporaryFile(prefix='picker_llama_', suffix='.log', mode='w+',
                                                     encoding='utf-8', errors='replace', delete=False)
        self._proc = subprocess.Popen(cmd, cwd=os.path.dirname(self.exe) or None,
                                      stdout=self._log_file, stderr=subprocess.STDOUT)
        atexit.register(self.close)
        limits = httpx.Limits(max_connections=self.np_slots * 2, max_keepalive_connections=self.np_slots * 2)
        self._client = httpx.Client(timeout=180.0, trust_env=False, limits=limits)
        ready = False
        try:
            for _ in range(480):
                if self._proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited early ({self._proc.returncode}); log: {self._log_file.name}')
                try:
                    if self._client.get(f'{self.base_url}/health').status_code == 200:
                        ready = True
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.25)
            if not ready:
                raise RuntimeError(f'llama-server timed out waiting for /health; log: {self._log_file.name}')
        except BaseException:
            self.close()
            raise

    def close(self):
        proc, client, lf = self._proc, self._client, self._log_file
        self._proc = self._client = self._log_file = None
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.terminate()
                proc.wait(timeout=10)
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=5)
        if lf is not None:
            name = lf.name
            with contextlib.suppress(Exception):
                lf.close()
            with contextlib.suppress(OSError):
                os.remove(name)

    def _chat(self, content, grammar=None, max_tokens=16, logprobs=True, top_logprobs=10):
        payload = {
            'model': 'local',
            'messages': [{'role': 'user', 'content': content}],
            'temperature': 0.0,
            'max_tokens': max_tokens,
            'chat_template_kwargs': {'enable_thinking': False},
        }
        if logprobs:
            payload['logprobs'] = True
            payload['top_logprobs'] = top_logprobs
        if grammar is not None:
            payload['grammar'] = grammar
        r = self._client.post(f'{self.base_url}/v1/chat/completions', json=payload)
        r.raise_for_status()
        return r.json()

    def _run_pipelined(self, paths, fn, progress=False):
        """Decode + JPEG-encode images ahead of HTTP workers so disk I/O overlaps 100% with GPU inference."""
        if not paths:
            return []
        out = [None] * len(paths)
        done = [0]
        done_lock = threading.Lock()
        q = queue.Queue(maxsize=max(16, self.np_slots * 3))
        err = []

        def producer():
            try:
                with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as dex:
                    futs = deque()
                    it = iter(enumerate(paths))
                    for _ in range(min(len(paths), self.np_slots * 3)):
                        idx, p = next(it)
                        futs.append((idx, dex.submit(_img_data_url, p)))
                    while futs:
                        idx, fut = futs.popleft()
                        q.put((idx, fut.result()))
                        try:
                            nidx, np_ = next(it)
                            futs.append((nidx, dex.submit(_img_data_url, np_)))
                        except StopIteration:
                            pass
            except BaseException as e:
                err.append(e)
            finally:
                for _ in range(self.np_slots):
                    q.put(None)

        def worker():
            while True:
                item = q.get()
                if item is None:
                    return
                idx, url = item
                try:
                    out[idx] = fn(url)
                    if progress:
                        with done_lock:
                            done[0] += 1
                            if done[0] % 32 == 0 or done[0] == len(paths):
                                print(f'\r  {done[0]}/{len(paths)}', end='', flush=True)
                except BaseException as e:
                    err.append(e)
                    return

        pt = threading.Thread(target=producer, daemon=True)
        pt.start()
        with ThreadPoolExecutor(self.np_slots) as wex:
            wfuts = [wex.submit(worker) for _ in range(self.np_slots)]
            for wf in wfuts:
                wf.result()
        pt.join()
        if progress:
            print()
        if err:
            raise err[0]
        return out

    def ask(self, paths, questions):
        prompt, grammar, max_toks = _build_compact_ask_grammar(questions)
        single = len(questions) == 1

        def _one(url):
            content = [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': prompt}]
            if single:
                resp = self._chat(content, grammar=None, max_tokens=1, logprobs=True, top_logprobs=20)
                pmap = _extract_top_probs(((resp['choices'][0].get('logprobs') or {}).get('content') or [{}])[0])
                need = ({str(d) for d in range(1, 6)} if questions[0][1] == 'rate' else {'Yes', 'No', 'yes', 'no'})
                if not any(k in pmap for k in need):
                    resp = self._chat(content, grammar=grammar, max_tokens=1, logprobs=True, top_logprobs=10)
            else:
                resp = self._chat(content, grammar=grammar, max_tokens=max_toks, logprobs=True, top_logprobs=10)
            return _parse_compact_ask_logprobs(resp, questions)

        return self._run_pipelined(paths, _one, progress=True)

    def pick_burst(self, paths, perm_avg=True):
        k = len(paths)
        if k <= 1:
            return 0, [1.0] * k
        with ThreadPoolExecutor(min(k, 4)) as ex:
            urls = list(ex.map(_img_data_url, paths))

        def _score(us):
            content = []
            for idx, u in enumerate(us, 1):
                content.append({'type': 'text', 'text': f'Image {idx}:'})
                content.append({'type': 'image_url', 'image_url': {'url': u}})
            content.append({'type': 'text', 'text': (
                f'These {k} photos are from the same burst. Which frame (1 to {k}) is the sharpest, '
                f'best-exposed keeper with the best expression? Answer with a single digit.')})
            resp = self._chat(content, grammar=None, max_tokens=1, logprobs=True, top_logprobs=20)
            pmap = _extract_top_probs(((resp['choices'][0].get('logprobs') or {}).get('content') or [{}])[0])
            if not any(str(d) in pmap for d in range(1, k + 1)):
                resp = self._chat(content, grammar=f'root ::= [1-{k}]', max_tokens=1, logprobs=True, top_logprobs=10)
            return _parse_choice_logprobs(resp, k)

        p = _score(urls)
        if perm_avg:
            p = 0.5 * (p + _score(urls[::-1])[::-1])
        return int(np.argmax(p)), [float(v) for v in p]

    def captions(self, paths):
        def _one(url):
            resp = self._chat([{'type': 'image_url', 'image_url': {'url': url}},
                               {'type': 'text', 'text': CAPTION_Q}],
                              grammar=None, max_tokens=64, logprobs=False)
            return parse_caption(resp['choices'][0]['message'].get('content', ''))

        return self._run_pipelined(paths, _one, progress=False)


def open_vlm(backend='auto'):
    """Open the active VLM backend (Qwen3.5-9B GGUF via llama-server when available, else PyTorch NF4)."""
    spec = resolve_vlm_spec(backend)
    if spec[0] == 'gguf':
        return GgufVlm(spec[1], spec[2], spec[3])
    return Vlm(spec[1])


def parse_caption(text):
    cap, _, kw = text.partition('Keywords:')
    kws = [k.strip(' .').lower() for k in kw.replace('\n', ',').split(',') if k.strip(' .')]
    return ' '.join(cap.split()).strip('"'), kws[:8]


def upright(path, side):
    """The photo, rotated upright, fitted in side x side; aspect-aware JPEG DCT scaling avoids 4x over-decode."""
    with open_image(path) as im:
        s = side / max(im.size)
        if s < 1:
            im.draft('RGB', (max(1, round(im.width * s)), max(1, round(im.height * s))))
        im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((side, side))
    return im


def vlm_key(vlm_spec=None):
    """What the stored VLM answers and captions depend on: a re-run reuses them only if this matches."""
    import hashlib
    spec = repr((vlm_id_str(vlm_spec), VLM_SIDE, RATE_Q, CAPTION_Q, [(n, q) for n, q, _, _ in PROBES]))
    return hashlib.sha1(spec.encode()).hexdigest()[:12]


def questions():
    """What the VLM is asked, in answer order: the 1-5 rating, then each probe as a yes/no question."""
    return [(RATE_Q, 'rate')] + [(q + ' Answer yes or no.', 'yn') for _, q, _, _ in PROBES]


_PROBE_APPLIES = {n: a for n, _, a, _ in PROBES}


def vlm_answers(r, by_name):
    """The answers that apply to this photo: the rating, and each probe whose applies-to(r) holds."""
    return {n: v for n, v in by_name.items() if n == 'rating' or (n in _PROBE_APPLIES and _PROBE_APPLIES[n](r))}


def vlm_score(vlm, cands):
    """The VLM's rating and probes for each candidate, each probe kept only where it applies."""
    names = ['rating'] + [n for n, _, _, _ in PROBES]
    for r, ans in zip(cands, vlm.ask([r['path'] for r in cands], questions())):
        r['vlm'] = vlm_answers(r, dict(zip(names, ans)))


def vlm_terms(cands):
    """z(rating), and each probe centred over one lead frame per judged scene (so big bursts don't skew
    the mean/std). Raw P(yes) is biased per question, so each is centred -- not scaled."""
    if not cands:
        return dict(vlm=np.array([]), **{f'probe_{n}': np.array([]) for n, _, _, _ in PROBES})
    # Pick one lead frame per scene (highest pre-VLM score, or first seen) for unbiased reference stats.
    lead_idx = {}
    for i, r in enumerate(cands):
        sc = r.get('scene')
        if sc is None:
            lead_idx[('__row__', i)] = i
        elif sc not in lead_idx or r.get('score', 0.0) > cands[lead_idx[sc]].get('score', 0.0):
            lead_idx[sc] = i
    leads = sorted(lead_idx.values())
    raw_r = np.array([r['vlm']['rating'] for r in cands], float)
    ref_r = raw_r[leads]
    rm, rs = (float(ref_r.mean()), float(ref_r.std())) if len(ref_r) > 1 and ref_r.std() else (0.0, 0.0)
    t = {'vlm': (raw_r - rm) / rs if rs else z(raw_r)}
    for name, _, _, _ in PROBES:
        m = np.array([name in r['vlm'] for r in cands])
        col = np.zeros(len(cands))
        if m.sum() > 1:
            ref_vals = [cands[i]['vlm'][name] for i in leads if name in cands[i]['vlm']]
            mean = float(np.mean(ref_vals)) if ref_vals else float(np.mean([r['vlm'][name] for r in cands if name in r['vlm']]))
            col[m] = np.array([r['vlm'][name] for r in cands if name in r['vlm']]) - mean
        t['probe_' + name] = col
    return t


def vlm_combine(cands):
    """r['vlm'] answers -> r['vlm_total']."""
    t = vlm_terms(cands)
    tot = W['vlm'] * t['vlm'] + sum(W['probe'] * w * t['probe_' + n] for n, _, _, w in PROBES)
    for r, v in zip(cands, tot):
        r['vlm_total'] = float(v)
        if 'parts' in r:
            r['parts']['vlm'] = round(float(v), 2)


def vlm_tiebreak_bursts(vlm, order, picks, burst_ties=False, max_bursts=40):
    """Side-by-side multi-frame VLM tie-breaker for close-call picked bursts (2-3 frames, perm-averaged).
    Swaps a runner-up into the hero slot only when the VLM has a clear preference and hero is not user-starred."""
    ties = find_close_calls(order, picks)[:max_bursts]
    if not ties:
        return 0, 0
    all_finals = np.array([g[0]['final'] for g in order if g and 'final' in g[0]], float)
    unit = max(float(all_finals.std()) if len(all_finals) > 1 else 1.0, 0.75)
    by_scene = {g[0]['scene']: g for g in order if g}
    pick_pos = {id(r): i for i, r in enumerate(picks)}
    swapped, checked = 0, 0
    for hero, runner_up, _ in ties:
        if (hero.get('stars') or hero.get('rating') or 0) >= 4:
            continue  # never override a frame the photographer already starred
        g = by_scene.get(hero['scene'], [])
        frames = [hero, runner_up]
        extras = [r for r in g if r is not hero and r is not runner_up and not rejected(r)
                  and shut_eyes_basis(r) >= EYES_SHUT and r.get('vlm', {}).get('awkward', 0) <= 0.8
                  and (hero['final'] - r['final']) <= 0.45 * unit]
        if extras:
            frames.append(max(extras, key=lambda r: r['final']))
        win_i, probs = vlm.pick_burst([r['path'] for r in frames], perm_avg=True)
        checked += 1
        winner = frames[win_i]
        winner.setdefault('parts', {})['burst'] = round(probs[win_i], 2)
        if winner is not hero:
            hero.setdefault('parts', {})['burst'] = round(probs[0], 2)
        min_p = 0.65 if len(frames) == 2 else 0.55
        if win_i != 0 and probs[win_i] >= min_p and (probs[win_i] - probs[0]) >= 0.15:
            rank = hero['rank']
            if winner in g:
                g.remove(winner)
                g.insert(0, winner)
            if burst_ties:
                for q in g:
                    q.pop('tie', None)
                winner['pick'], winner['rank'], winner['tie'] = True, rank, 'a'
                _relabel_scene_ties(g)
            else:
                hero['pick'] = False
                hero.pop('rank', None)
                hero.pop('tie', None)
                winner['pick'], winner['rank'] = True, rank
                winner.pop('tie', None)
            if id(hero) in pick_pos:
                picks[pick_pos[id(hero)]] = winner
            swapped += 1
        if probs[win_i] >= 0.80 and not burst_ties:
            for r in frames:
                r.pop('close_call', None)
    return swapped, checked


def flags(r):
    """Problems worth a look on the review page and in a Claude pass. Not cut_off or distraction: on Icon
    2026 day 3 the VLM flagged my picks as often as my rejects (distraction 43/117 vs 40/114)."""
    v, out = r.get('vlm', {}), []
    if v.get('awkward', 0) > 0.8:  # only when the VLM is sure
        out.append('awkward')
    if v.get('eyes_sharp', 1) < 0.5 and (r.get('eye_focus') is None or r['eye_focus'] < 0.1):
        out.append('eyes soft')  # the VLM alone over-calls this on small faces
    if shut_eyes_basis(r) < EYES_SHUT:  # MediaPipe: someone's eyes shut (in a group: the main face)
        out.append('eyes closed')
    if (subject_lum(r) or 255) < 50:
        out.append('dark subject')
    if r.get('non_photo'):
        out.append('non-photo')
    return out


# ---------------------------------------------------------------- metadata (exiftool)

@lru_cache(maxsize=1)
def exiftool_exe():
    """exiftool's path, or None (said once per run, not once per call)."""
    exe = shutil.which('exiftool')
    if not exe:
        print('exiftool not on PATH: metadata left in picker.json only '
              '(Windows: winget install OliverBetz.ExifTool; Linux: apt install libimage-exiftool-perl)')
    return exe


def run_exiftool(args, originals=False):
    """One exiftool process for many files; args are per-file commands, each ending in -execute.
    Pixel data is never touched; -P keeps file times. Returns True iff exiftool ran without errors."""
    if not args:
        return True
    exe = exiftool_exe()
    if not exe:
        return False
    fd, argfile = tempfile.mkstemp(suffix='.args', text=True)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:  # an argfile: non-ASCII paths survive, no length limit
        f.write('\n'.join(args))
    common = ['-P', '-charset', 'iptc=UTF8', '-overwrite_original_in_place' if originals else '-overwrite_original']
    try:
        res = subprocess.run([exe, '-@', argfile, '-common_args', *common], capture_output=True, text=True,
                             encoding='utf-8', errors='replace', timeout=600)
        errs = [l for l in res.stderr.splitlines() if l.startswith('Error')]
        if errs:
            print(f'  exiftool: {len(errs)} error(s), e.g. {errs[0]}')
        return res.returncode == 0 and not errs
    finally:
        os.remove(argfile)


def exiftool(files_tags, originals=False):
    """Captions and keywords, never replacing what is already there.

    files_tags: [(path, caption, keywords, genre, prev|None)]. Caption: only if the photo has no
    description anywhere (XMP, IPTC or EXIF), or its XMP still holds `prev`, the caption picker wrote
    there before -- so a corrected caption replaces picker's own, never yours. Keywords: create-only.
    """
    if originals:  # RAW originals are left to their editor (Lightroom keeps metadata in sidecars)
        files_tags = [t for t in files_tags if not is_raw(t[0])]
    args = []
    for path, cap, kws, genre, prev in files_tags:
        if cap and cap != prev:
            # userParam, not string splicing: a caption with quotes, $ or @ can't break the condition
            args += ['-userParam', f'PREV={prev or ""}', '-if',
                     'not ($XMP-dc:Description or $IPTC:Caption-Abstract or '
                     '($EXIF:ImageDescription and $EXIF:ImageDescription =~ /\\S/)) '  # a regex on a missing tag fails it all
                     'or $XMP-dc:Description eq $PREV',
                     '-IPTC:CodedCharacterSet=UTF8', f'-XMP-dc:Description={cap}',
                     f'-IPTC:Caption-Abstract={cap}', f'-EXIF:ImageDescription={cap}', path, '-execute']
        tags = [f'-XMP-dc:Subject={k}' for k in kws]
        # auto| prefix: one keyword-tree delete in Lightroom removes them all
        tags += [f'-XMP-lr:HierarchicalSubject=auto|{k}' for k in kws + ([f'genre|{genre}'] if genre else [])]
        if tags:
            args += ['-wm', 'cg', *tags, path, '-execute']
    run_exiftool(args, originals)


def exif_locations(files_locs, originals=True):
    """Write City / Country / Sub-location into empty XMP+IPTC fields only (create-only -wm cg).
    files_locs: [(path, city, country, sublocation)]. Never overwrites existing location or GPS tags;
    skips RAW files when originals=True and preserves file dates (-P)."""
    if originals:
        files_locs = [t for t in files_locs if not is_raw(t[0])]
    args = []
    for path, city, country, subloc in files_locs:
        tags = []
        if city:
            tags += [f'-XMP-photoshop:City={city}', f'-IPTC:City={city}']
        if country:
            tags += [f'-XMP-photoshop:Country={country}', f'-IPTC:Country-PrimaryLocationName={country}']
        if subloc:
            tags += [f'-XMP-iptcCore:Location={subloc}', f'-IPTC:Sub-location={subloc}']
        if tags:
            args += ['-wm', 'cg', '-IPTC:CodedCharacterSet=UTF8', *tags, path, '-execute']
    return run_exiftool(args, originals)


def exif_rating(path, stars, prev):
    """Review-page stars into an original: only if it is unrated, or still holds `prev`, the rating picker
    wrote there -- so a mis-click can be corrected or cleared (stars=0), but your own rating stays.
    The path is also logged, so train_taste.py knows to read that folder's ratings."""
    exif_ratings_batch([(path, stars, prev)])


def exif_ratings_batch(items):
    """Coalesced batch version of exif_rating: [(path, stars, prev), ...] -> one exiftool process.
    Never overwrites pre-existing user ratings (sidecar .xmp, XMP-xmp, XMP-xap, EXIF:Rating, RatingPercent)."""
    valid = [(p, s, prev) for p, s, prev in items
             if not is_raw(p) and not (prev is None and sidecar_rating(p) is not None)]
    if not valid:
        return True
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(RATED_LOG, 'a', encoding='utf-8') as f:
        for p, _, _ in valid:
            f.write(p + '\n')
    args = []
    for path, stars, prev in valid:
        cond = ['-userParam', f'PREV={"" if prev is None else prev}', '-if',
                '(not $XMP-xmp:Rating and not $XMP-xap:Rating and not $EXIF:Rating and not $XMP-microsoft:RatingPercent) '
                'or ($PREV ne "" and $XMP-xmp:Rating eq $PREV)']
        vals = ([f'-XMP-xmp:Rating={stars}', f'-XMP-microsoft:RatingPercent={[0, 1, 25, 50, 75, 99][max(stars, 0)]}']
                if stars else ['-XMP-xmp:Rating=', '-XMP-microsoft:RatingPercent='])
        args += [*cond, *vals, path, '-execute']
    return run_exiftool(args, originals=True)


# ---------------------------------------------------------------- output + review server

@lru_cache(maxsize=None)
def watermark_font(size):
    from PIL import ImageFont
    for f in ('segoeui.ttf', '/mnt/c/Windows/Fonts/segoeui.ttf', 'DejaVuSans.ttf', 'arial.ttf'):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def stamp(im, text):
    """Picasa-style signature in the bottom-right corner: black over a light corner, white over a dark one."""
    from PIL import ImageDraw
    short = min(im.size)
    size = max(12, round(short * 0.022))
    font, gap, margin = watermark_font(size), size // 4, round(short * 0.025)
    l, t, r, b = ImageDraw.Draw(im).multiline_textbbox((0, 0), text, font=font, align='right', spacing=gap)
    l, t, r, b = int(np.floor(l)), int(np.floor(t)), int(np.ceil(r)), int(np.ceil(b))  # floats in Pillow 12
    x0, y0 = im.width - margin - r, im.height - margin - b  # text origin, so the ink ends at the margin
    box = (x0 + l, y0 + t, x0 + r, y0 + b)
    patch = im.crop(box).convert('RGBA')
    light = np.asarray(patch.convert('L')).mean() > 150
    ink = Image.new('RGBA', patch.size, (0, 0, 0, 0))
    ImageDraw.Draw(ink).multiline_text((-l, -t), text, font=font, align='right', spacing=gap,
                                       fill=(0, 0, 0, 190) if light else (255, 255, 255, 215))
    im.paste(Image.alpha_composite(patch, ink).convert(im.mode), box[:2])
    return im


def picasa_edits(path):
    """Picasa's non-destructive edits for one photo: {'crop64': '1,<hex>', 'autocolor': '1', ...}."""
    filters = picasa_ini(os.path.dirname(path)).get(os.path.basename(path), 'filters', fallback='') or ''
    return dict(item.partition('=')[::2] for item in filters.split(';') if item)


def export(src, dst, watermark, size=0):
    """Share copy: upright, shortest side <= MAX_SHORT (long edge <= size, if given), signed; EXIF, ICC
    profile and XMP carried over.

    Rotated into its pixels (exif_transpose resets the orientation tags) so the signature lands in the
    corner the viewer sees. The source's timestamp is kept, so viewers still sort by when it was shot.
    """
    st = os.stat(src)
    edits = picasa_edits(src)  # the share copy should look the way you left it in Picasa
    with open_image(src, full=True) as im:
        # Skip DCT draft downscale when Picasa crop64 is active, so cropped exports keep full target resolution.
        if size and 'crop64' not in edits:
            im.draft('RGB', (round(im.width * size / max(im.size)), round(im.height * size / max(im.size))))
        im = ImageOps.exif_transpose(im)
    if im.mode not in ('RGB', 'L'):
        im = im.convert('RGB')
    if 'crop64' in edits:  # rect64: left, top, right, bottom as 16-bit fractions of the frame
        hexes = edits['crop64'].split(',')[-1].rjust(16, '0')
        l, t, r, b = (int(hexes[i:i + 4], 16) / 65535 for i in range(0, 16, 4))
        im = im.crop((round(l * im.width), round(t * im.height), round(r * im.width), round(b * im.height)))
    if 'autocolor' in edits or 'enhance' in edits:  # ~Picasa Auto Color: per-channel stretch, 60% strength
        im = Image.blend(im, ImageOps.autocontrast(im, cutoff=0.5), 0.6)  # (keeps stage lighting's mood)
    s = min(MAX_SHORT / min(im.size), size / max(im.size) if size else 1)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    if watermark:
        im = stamp(im, watermark)
    ex = im.getexif()
    im.save(dst, quality=93, exif=ex, icc_profile=im.info.get('icc_profile'), xmp=im.info.get('xmp'))
    os.utime(dst, (st.st_atime, st.st_mtime))


def out_name(rank, path, tie=None):
    """'007_DSC01234.JPG' (or '007a_DSC01234.JPG' for burst ties): rank first, always JPEG."""
    stem, ext = os.path.splitext(os.path.basename(path))
    return f'{rank:03d}{tie or ""}_{stem}{ext if ext.lower() in (".jpg", ".jpeg") else ".jpg"}'


def clear_output(out_dir):
    """Remove only the files an earlier run's picker.json lists -- anything else in the folder stays
    (including picker_cache.npz, which speeds up re-runs). A Claude pass's agent/ goes too."""
    shutil.rmtree(os.path.join(out_dir, 'agent'), ignore_errors=True)
    try:
        ours = [os.path.basename(p['file']) for p in load_state(out_dir)['photos'] if p.get('file')]
    except (OSError, ValueError, KeyError, TypeError):
        return
    for f in ours + ['picker.json', 'captions.txt']:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(out_dir, f))


def write_captions(out_dir, photos):
    """captions.txt mirrors the output folder: one line per copy that has a caption, in rank order."""
    rows = sorted((p for p in photos if p.get('file') and p.get('caption')),
                  key=lambda p: (p.get('rank', 10**9), p.get('tie') or ''))
    path = os.path.join(out_dir, 'captions.txt')
    if not rows:
        with contextlib.suppress(OSError):
            os.remove(path)
        return
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(f"{p['file']}\t{' '.join(p['caption'].split())}\n" for p in rows)


def public(r):
    keep = ('path', 'file', 'scene', 'event', 'genre', 'score', 'final', 'aesthetic', 'nima', 'musiq', 'fgaes', 'allure', 'taste', 'rating',
            'stars', 'caption', 'keywords', 'written', 'rated', 'flags', 'vlm', 'pick', 'rank', 'tie', 'close_call',
            'time', 'n_scene', 'n_main', 'smile', 'eyes_open', 'eyes_open_min', 'eyes_open_med', 'n_eyes',
            'face_box_norm', 'parts', 'non_photo')
    return {k: None if isinstance(r[k], float) and not np.isfinite(r[k]) else r[k] for k in keep if k in r}


def load_state(out_dir):
    with open(os.path.join(out_dir, 'picker.json'), encoding='utf-8') as f:
        return json.load(f)


def rejected(p):
    """Rejected on the review page (stars) or in Lightroom / Bridge / an earlier run (rating)."""
    return -1 in (p.get('stars'), p.get('rating'))


def kept(p):
    """In the output folder: picked, and not rejected."""
    return bool(p.get('pick')) and not rejected(p)


def mirror(out_dir, state, tag_originals):
    """Make the output folder match the kept picks, with as little work as possible: a copy whose photo
    only changed rank is renamed; new ones are exported in parallel (a failure skips that photo, keeps the
    rest); a caption that changed since picker last wrote it is written again (see exiftool)."""
    photos, wm, size = state['photos'], state.get('watermark', ''), state.get('size', 0)
    want = [out_name(p['rank'], p['path'], p.get('tie')) if kept(p) else None for p in photos]
    moves = []
    for p, w in zip(photos, want):
        f = p.get('file') and os.path.basename(p['file'])
        if f and f != w:
            if w and os.path.exists(os.path.join(out_dir, f)) and os.path.splitext(f)[1] == os.path.splitext(w)[1]:
                os.replace(os.path.join(out_dir, f), os.path.join(out_dir, f + '.move'))
                moves.append((p, f + '.move', w))
            else:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(out_dir, f))
                p['file'] = None
    for p, tmp, w in moves:  # two steps: two sources with one file name can't overwrite each other
        os.replace(os.path.join(out_dir, tmp), os.path.join(out_dir, w))
        p['file'] = w

    new = [(p, w) for p, w in zip(photos, want) if w and not p.get('file')]
    if new:
        log(f'exporting {len(new)} share copies')

        def one(pw):
            p, w = pw
            try:
                export(p['path'], os.path.join(out_dir, w), wm, size)
                p['file'] = w
            except Exception as e:  # unreadable, odd mode, deleted mid-run: skip it, keep the rest
                print(f'  could not export {os.path.basename(p["path"])}: {e}')
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(out_dir, w))
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as ex:  # decode/resize/encode release the GIL
            list(ex.map(one, new))
    fresh = {id(p) for p, _ in new}
    todo = [p for p in photos if p.get('file') and (id(p) in fresh or p.get('caption') != p.get('written'))]
    if todo:
        tags = [(p['path'], p.get('caption'), p.get('keywords', []), p['genre'], p.get('written')) for p in todo]
        with ThreadPoolExecutor(2) as ex:  # the copies and the originals: two exiftool processes at once
            jobs = [ex.submit(exiftool, [(os.path.join(out_dir, p['file']), *t[1:4], None if id(p) in fresh else t[4]) for p, t in zip(todo, tags)])]
            if tag_originals:
                jobs.append(ex.submit(exiftool, tags, originals=True))
            for j in jobs:
                j.result()
        for p in todo:
            if p.get('caption'):
                p['written'] = p['caption']
    write_captions(out_dir, photos)


def save_state(out_dir, state):
    save_state_raw(out_dir, json.dumps(state, ensure_ascii=False, indent=1))


def save_state_raw(out_dir, raw):
    tmp = os.path.join(out_dir, 'picker.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(raw)
    os.replace(tmp, os.path.join(out_dir, 'picker.json'))


@lru_cache(maxsize=512)
def thumb(path):
    b = io.BytesIO()
    upright(path, 640).save(b, 'JPEG', quality=82)
    return b.getvalue()


@lru_cache(maxsize=16)
def _full_jpeg(path):
    b = io.BytesIO()
    upright(path, 4000).save(b, 'JPEG', quality=92)
    return b.getvalue()


def _relabel_scene_ties(same):
    """Keep tie suffixes ('a','b','c'...) clean when a scene has 1 vs 2+ kept (non-rejected) picks."""
    picked = sorted([q for q in same if kept(q)], key=lambda q: (q.get('tie') or 'z', -q.get('final', 0.0)))
    if len(picked) <= 1:
        for q in same:
            q.pop('tie', None)
    else:
        rank = min(q.get('rank', 10**9) for q in picked)
        for idx_, q in enumerate(picked):
            q['rank'] = rank
            q['tie'] = chr(ord('a') + min(idx_, 25))
        kept_ids = {id(q) for q in picked}
        for q in same:
            if id(q) not in kept_ids:
                q.pop('tie', None)


def _load_embs_for_state(out_dir, photos):
    """Load embeddings from <out_dir>/picker_cache.npz matching ALL state['photos'], for live /api/reselect."""
    cache_path = os.path.join(out_dir, FEATURE_CACHE)
    if not os.path.isfile(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as zf:
            meta = json.loads(zf['index_json'].tobytes().decode('utf-8'))
            emb = zf['emb'].astype(np.float32)
            by_norm = {e['norm']: emb[i] for i, e in enumerate(meta.get('entries', []))}
        out = {}
        for i, p in enumerate(photos):
            e = by_norm.get(os.path.normcase(p['path']))
            if e is not None:
                out[i] = e
        return out if len(out) == len(photos) else None
    except Exception:
        return None


def select_and_tag(order, n_total, topk_spec, diversity=1.0, burst_ties=False):
    """Pick heroes across scenes, tag pick/rank/tie/close_call on rows in order.
    Returns (picks, tie_added, topk_val, n_heroes)."""
    for g in order:
        for r in g:
            r['pick'] = False
            r.pop('rank', None)
            r.pop('tie', None)
            r.pop('close_call', None)
    heroes = [max(c, key=lambda r: r.get('final', 0.0)) for g in order if (c := [r for r in g if not rejected(r)])]
    topk_val = parse_topk(topk_spec, n_total, len(heroes))
    picks = select(heroes, topk_val, diversity=diversity)
    for rank, r in enumerate(picks, 1):
        r['pick'], r['rank'] = True, rank
    tie_added = apply_burst_ties(order, picks) if burst_ties else []
    if not burst_ties:
        find_close_calls(order, picks)
    return picks, tie_added, topk_val, len(heroes)


def _run_reselect(photos, embs, topk_spec, diversity=1.0, burst_ties=False):
    """Run select_and_tag() on state photos using cached embeddings.
    Returns (picks_list, close_call_ids)."""
    by_scene = {}
    for i, p in enumerate(photos):
        if i in embs:
            by_scene.setdefault(p['scene'], []).append(dict(p, _idx=i, emb=embs[i]))
    order = []
    for g in by_scene.values():
        g.sort(key=lambda r: -r.get('final', 0.0))
        order.append(g)
    order.sort(key=lambda g: -g[0].get('final', 0.0))
    picks, extra, _, _ = select_and_tag(order, len(photos), topk_spec, diversity=diversity, burst_ties=burst_ties)
    cc_ids = {r['_idx'] for g in order for r in g if r.get('close_call')}
    selected = sorted(picks + extra, key=lambda r: (r['rank'], r.get('tie') or ''))
    return [dict(id=r['_idx'], rank=r['rank'], tie=r.get('tie')) for r in selected], cc_ids


def serve(out_dir, write_meta=False):
    """Local-only review server: thumbnails on the fly, async coalesced disk/ExifTool sync (instant keypresses),
    and live Top-K/diversity re-selection from <out_dir>/picker_cache.npz."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = load_state(out_dir)
    photos = state['photos']
    by_scene = {}
    for idx_, q in enumerate(photos):
        by_scene.setdefault(q['scene'], []).append(idx_)
    embs = _load_embs_for_state(out_dir, photos)
    state_lock = threading.Lock()
    sync_cond = threading.Condition(state_lock)
    sync_state = dict(rev=0, dirty=False, busy=False, stop=False, pending_ratings={}, in_flight_ratings=set())

    def sync_worker():
        while True:
            with sync_cond:
                while not sync_state['dirty'] and not sync_state['pending_ratings'] and not sync_state['stop']:
                    sync_cond.wait()
                if not sync_state['dirty'] and not sync_state['pending_ratings'] and sync_state['stop']:
                    return
                batch_ratings = []
                for idx_, stars_ in list(sync_state['pending_ratings'].items()):
                    p = photos[idx_]
                    # Guard against overwriting a pre-existing user rating (e.g., from .xmp sidecar or file).
                    if p.get('rating') is not None and p.get('rated') is None:
                        continue
                    batch_ratings.append((idx_, p['path'], stars_, p.get('rated')))
                sync_state['pending_ratings'].clear()
                sync_state['in_flight_ratings'] = {idx_ for idx_, _, _, _ in batch_ratings}
                sync_state['dirty'] = False
                sync_state['busy'] = True
                snap = dict(watermark=state.get('watermark', ''), size=state.get('size', 0),
                            photos=[dict(p) for p in photos])
            # Run ExifTool & JPEG exports outside state_lock so browser keypresses never block.
            rated_ok = False
            if write_meta and batch_ratings:
                try:
                    rated_ok = bool(exif_ratings_batch([(path, s, prev) for _, path, s, prev in batch_ratings]))
                except Exception as e:
                    print(f'  review exiftool sync error: {e}')
            try:
                mirror(out_dir, snap, write_meta)
            except Exception as e:
                print(f'  review mirror sync error: {e}')
            with sync_cond:
                for p_live, p_snap in zip(photos, snap['photos']):
                    p_live['file'] = p_snap.get('file')
                    if p_snap.get('written') is not None:
                        p_live['written'] = p_snap['written']
                if rated_ok:
                    for idx_, _, stars_, _ in batch_ratings:
                        photos[idx_]['rated'] = stars_ or None
                sync_state['in_flight_ratings'] = set()
                state_raw = json.dumps(state, ensure_ascii=False, indent=1)
            try:
                save_state_raw(out_dir, state_raw)
            except OSError as e:
                print(f'  review state save error: {e}')
            with sync_cond:
                sync_state['busy'] = False

    worker = threading.Thread(target=sync_worker, daemon=True)
    worker.start()

    def queue_rating_locked(i, stars):
        p = photos[i]
        if not write_meta:
            return
        if stars or p.get('rated') is not None or i in sync_state['pending_ratings'] or i in sync_state['in_flight_ratings']:
            sync_state['pending_ratings'][i] = stars

    def is_syncing():
        return bool(sync_state['busy'] or sync_state['dirty'] or sync_state['pending_ratings'])

    def state_payload():
        return dict(state, rev=sync_state['rev'], syncing=is_syncing(), has_cache=embs is not None)

    def delta_payload(indices):
        return dict(rev=sync_state['rev'], syncing=is_syncing(),
                    updated={str(idx_): photos[idx_] for idx_ in indices})

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def _ours(self):  # the Host check stops DNS-rebinding pages from reading paths and originals
            host = (self.headers.get('Host') or '').strip().lower()
            return host in (f'127.0.0.1:{port}', f'localhost:{port}')

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            if ctype == 'image/jpeg':  # same photo, same bytes: the browser keeps it, not this process
                self.send_header('Cache-Control', 'max-age=3600')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._ours():
                return self.send_error(403)
            m = re.fullmatch(r'/(thumb|full)/(\d+)', self.path)
            if self.path in ('/', '/index.html'):
                with open(os.path.join(HERE, 'review.html'), 'rb') as f:
                    return self._send(f.read(), 'text/html; charset=utf-8')
            if self.path == '/api/state':
                with state_lock:
                    return self._send(json.dumps(state_payload()).encode(), 'application/json')
            if self.path == '/api/status':
                with state_lock:
                    return self._send(json.dumps(dict(rev=sync_state['rev'], syncing=is_syncing())).encode(),
                                      'application/json')
            if m and int(m.group(2)) < len(photos):
                p = photos[int(m.group(2))]['path']
                try:
                    if m.group(1) == 'thumb':
                        return self._send(thumb(p), 'image/jpeg')
                    if not p.lower().endswith(('.jpg', '.jpeg')):  # TIFF/BMP/PNG/WebP: a big JPEG any browser shows
                        return self._send(_full_jpeg(p), 'image/jpeg')
                    with open(p, 'rb') as f:
                        return self._send(f.read(), 'image/jpeg')
                except OSError:
                    return self.send_error(404)
            return self.send_error(404)

        def do_POST(self):
            # Only our own page: a JSON content type forces a CORS preflight (which we never answer) on
            # any other site's request, and the Host check stops DNS-rebinding tricks.
            ctype = self.headers.get('Content-Type', '').split(';')[0].strip().lower()
            if ctype != 'application/json' or not self._ours():
                return self.send_error(403)
            try:
                clen = int(self.headers.get('Content-Length', 0))
                if not 0 <= clen <= 10_000_000:
                    return self.send_error(400)
                req = json.loads(self.rfile.read(clen))
                if not isinstance(req, dict):
                    return self.send_error(400)
            except (ValueError, TypeError):
                return self.send_error(400)

            if self.path == '/api/reselect':
                if embs is None:
                    return self.send_error(409, 'Feature cache not available for live re-selection')
                try:
                    topk_spec = req.get('topk')
                    diversity = float(req.get('diversity', 1.0))
                    bties = bool(req.get('burst_ties', False))
                    do_apply = bool(req.get('apply', False))
                    with state_lock:
                        sel, cc_ids = _run_reselect(photos, embs, topk_spec, diversity=diversity, burst_ties=bties)
                        if not do_apply:
                            return self._send(json.dumps(dict(picks=sel, count=len(sel))).encode(), 'application/json')
                        state['diversity'] = diversity
                        state['burst_ties'] = bties
                        for idx_, q in enumerate(photos):
                            q['pick'] = False
                            q.pop('rank', None)
                            q.pop('tie', None)
                            if idx_ in cc_ids:
                                q['close_call'] = True
                            else:
                                q.pop('close_call', None)
                        for item in sel:
                            q = photos[item['id']]
                            q['pick'], q['rank'] = True, item['rank']
                            if item.get('tie'):
                                q['tie'] = item['tie']
                        sync_state['rev'] += 1
                        sync_state['dirty'] = True
                        sync_cond.notify()
                        return self._send(json.dumps(state_payload()).encode(), 'application/json')
                except (ValueError, TypeError):
                    return self.send_error(400)

            if self.path == '/api/export-subset':
                try:
                    count = max(1, int(req.get('count', 25)))
                    size = max(0, int(req.get('size', 2160)))
                except (ValueError, TypeError):
                    return self.send_error(400)
                with state_lock:
                    wm = state.get('watermark', '')
                    picks_sorted = sorted([dict(q) for q in photos if kept(q)],
                                          key=lambda q: (q.get('rank', 10**9), q.get('tie') or ''))[:count]
                if not picks_sorted:
                    return self.send_error(400, 'No kept picks to export')
                sub_dir = os.path.join(os.path.dirname(out_dir),
                                       f'{os.path.basename(out_dir)} - top {len(picks_sorted)}' + (f' ({size}px)' if size else ''))
                os.makedirs(sub_dir, exist_ok=True)
                # Remove only prior subset rank-named JPEGs we created so stale ranks don't mix.
                for old_f in os.listdir(sub_dir):
                    if re.match(r'^\d{3}[a-z]?_.*\.jpe?g$', old_f, re.I):
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(sub_dir, old_f))
                def _exp(item):
                    r_idx, q = item
                    dst = os.path.join(sub_dir, out_name(r_idx, q['path']))
                    try:
                        export(q['path'], dst, wm, size)
                        return 1
                    except Exception as e:
                        print(f'  subset export skipped {os.path.basename(q["path"])}: {e}')
                        return 0
                with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as ex:
                    exported = sum(ex.map(_exp, enumerate(picks_sorted, 1)))
                return self._send(json.dumps(dict(dir=sub_dir, count=exported)).encode(), 'application/json')

            if self.path == '/api/undo':
                patch = req.get('patch')
                if not isinstance(patch, list):
                    return self.send_error(400)
                try:
                    validated = []
                    for item in patch:
                        if not isinstance(item, dict) or isinstance(item['id'], bool):
                            return self.send_error(400)
                        i = int(item['id'])
                        if not 0 <= i < len(photos):
                            return self.send_error(400)
                        st_v = item.get('stars')
                        if st_v is not None:
                            if isinstance(st_v, bool):
                                return self.send_error(400)
                            st_v = int(st_v)
                            if st_v not in range(-1, 6):
                                return self.send_error(400)
                        rk_v = int(item['rank']) if item.get('rank') is not None else None
                        validated.append((i, bool(item.get('pick', False)), rk_v,
                                          str(item['tie']) if item.get('tie') else None, st_v))
                except (KeyError, ValueError, TypeError):
                    return self.send_error(400)
                with state_lock:
                    touched_scenes = set()
                    for i, pick_v, rk_v, tie_v, st_v in validated:
                        q = photos[i]
                        touched_scenes.add(q['scene'])
                        q['pick'] = pick_v
                        if rk_v is not None:
                            q['rank'] = rk_v
                        else:
                            q.pop('rank', None)
                        if tie_v:
                            q['tie'] = tie_v
                        else:
                            q.pop('tie', None)
                        old_s = q.get('stars')
                        q['stars'] = st_v or None
                        if old_s != q['stars']:
                            queue_rating_locked(i, q['stars'] or 0)
                    touched_ids = []
                    for sc in touched_scenes:
                        sc_ids = by_scene[sc]
                        _relabel_scene_ties([photos[idx_] for idx_ in sc_ids])
                        touched_ids.extend(sc_ids)
                    sync_state['rev'] += 1
                    sync_state['dirty'] = True
                    sync_cond.notify()
                    return self._send(json.dumps(delta_payload(touched_ids)).encode(), 'application/json')

            try:
                raw_id = req['id']
                raw_stars = req.get('stars', 0)
                if isinstance(raw_id, bool) or isinstance(raw_stars, bool):
                    return self.send_error(400)
                i = int(raw_id)
                if not 0 <= i < len(photos):
                    return self.send_error(400)
                p = photos[i]
                stars = int(raw_stars)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                return self.send_error(400)

            with state_lock:
                sc_ids = by_scene[p['scene']]
                same = [photos[idx_] for idx_ in sc_ids]
                if self.path == '/api/rate':  # stars 1-5, -1 reject, 0 clear
                    if stars not in range(-1, 6):
                        return self.send_error(400)
                    p['stars'] = stars or None
                    queue_rating_locked(i, stars)
                    _relabel_scene_ties(same)
                elif self.path == '/api/hero':  # swap this frame in as the scene's primary pick
                    if p.get('stars') == -1:  # promoting a rejected frame un-rejects it
                        p['stars'] = None
                        queue_rating_locked(i, 0)
                    old = next((q for q in same if kept(q) and q.get('tie') in (None, 'a')), None)
                    if old is None:
                        old = next((q for q in same if kept(q)), None)
                    if old is p:
                        return self._send(json.dumps(delta_payload(sc_ids)).encode(), 'application/json')
                    if old is None:  # promoting a near miss: joins end of ranking
                        p['pick'], p['rank'] = True, 1 + max((q.get('rank', 0) for q in photos), default=0)
                    else:
                        rank = old.pop('rank', 1 + max((q.get('rank', 0) for q in photos), default=0))
                        old['pick'] = False
                        p['pick'], p['rank'] = True, rank
                        for k in ('caption', 'keywords'):
                            if k in old and k not in p:
                                p[k] = old[k]
                    _relabel_scene_ties(same)
                elif self.path == '/api/keep':  # toggle keeping this frame independently (allows 2+ per burst)
                    want_keep = bool(req.get('keep', not kept(p)))
                    if want_keep:
                        if p.get('stars') == -1:
                            p['stars'] = None
                            queue_rating_locked(i, 0)
                        existing = next((q for q in same if kept(q)), None)
                        p['pick'] = True
                        p['rank'] = existing['rank'] if existing else 1 + max((q.get('rank', 0) for q in photos), default=0)
                        if existing:
                            for k in ('caption', 'keywords'):
                                if k in existing and k not in p:
                                    p[k] = existing[k]
                    else:
                        p['pick'] = False
                        p.pop('rank', None)
                        p.pop('tie', None)
                    _relabel_scene_ties(same)
                else:
                    return self.send_error(404)
                sync_state['rev'] += 1
                sync_state['dirty'] = True
                sync_cond.notify()
                payload = json.dumps(delta_payload(sc_ids)).encode()
            self._send(payload, 'application/json')

    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)  # any free port
    port = srv.server_port
    url = f'http://127.0.0.1:{port}/'
    print(f'\nReview at {url}  (Ctrl+C to stop; changes sync in the background)')
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        with sync_cond:
            sync_state['stop'] = True
            sync_cond.notify()
        worker.join(timeout=60)


# ---------------------------------------------------------------- main

# ---------------------------------------------------------------- optional Claude pass

SHEET_W = 1560   # Claude downsamples images past ~1568px
SHEET_COLS = 5   # 5 across keeps tiles big enough to judge and ids legible
SHEET_N = 15     # 5x3 tiles a sheet


def contact_sheet(photos, ids, path, cols=SHEET_COLS):
    """Numbered thumbnail grid; picks are labelled in yellow with their rank. Returns the sheet's size."""
    from PIL import ImageDraw
    tw = SHEET_W // cols
    th, lab, bg = tw * 2 // 3, 22, (24, 24, 24)

    def tile(i):
        with contextlib.suppress(OSError):
            return ImageOps.pad(upright(photos[i]['path'], tw), (tw - 4, th - 4), color=bg)
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:  # decode releases the GIL
        tiles = list(ex.map(tile, ids))
    im = Image.new('RGB', (cols * tw, -(-len(ids) // cols) * (th + lab)), bg)
    draw, font = ImageDraw.Draw(im), watermark_font(17)
    for k, (i, t) in enumerate(zip(ids, tiles)):
        x, y = k % cols * tw, k // cols * (th + lab)
        if t:
            im.paste(t, (x + 2, y + lab + 2))
        p = photos[i]
        rank_lbl = f'#{p["rank"]}{p.get("tie") or ""}' if kept(p) else ''
        draw.text((x + 4, y + 2), f'{i}  {rank_lbl}' if rank_lbl else f'{i}', font=font,
                  fill=(255, 220, 0) if kept(p) else (225, 225, 225))
    im.save(path, quality=85)
    return im.size


def agent_pack(out_dir, max_bench=0):
    """What an optional LLM pass reads instead of the photos: agent/manifest.tsv and numbered sheets.

    One row and one tile per scene: its pick(s), or else its best frame (the 'bench'); its other frames
    are listed by id in 'alts'. Picks in shooting order, the bench best first (optionally capped by
    max_bench while still keeping high-smile/group rescue shots); both split by calendar day. Also writes
    ties-NN.jpg (3-across closer looks) when close-call burst alternates exist."""
    photos = load_state(out_dir)['photos']
    d = os.path.join(out_dir, 'agent')
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    by_scene = {}
    for i, p in enumerate(photos):
        if not rejected(p):
            by_scene.setdefault(p['scene'], []).append(i)
    rows = []  # (id, alternates)
    for ids in by_scene.values():
        lead = [i for i in ids if kept(photos[i])] or [max(ids, key=lambda i: photos[i]['final'])]
        rows += [(i, [j for j in ids if j not in lead]) for i in lead]
    when = {i: datetime.fromtimestamp(photos[i]['time']) for i, _ in rows}
    days = sorted({w.date() for w in when.values()})
    day = {i: days.index(w.date()) + 1 for i, w in when.items()}
    rows.sort(key=lambda r: when[r[0]])

    def cell(v, f='{:.1f}'):
        return '' if v is None else f.format(v)
    with open(os.path.join(d, 'manifest.tsv'), 'w', encoding='utf-8') as f:
        f.write('id\tday\ttime\tpick\tgenre\tscore\trated\tfaces\tsmile\teyes\tflags\talts\tcaption\n')
        for i, alts in rows:
            p = photos[i]
            pick_str = f'{p["rank"]}{p.get("tie") or ""}' if kept(p) else ''
            rat = p['stars'] if p.get('stars') is not None else p.get('rating')
            f.write('\t'.join([str(i), str(day[i]), f'{when[i]:%H:%M}', pick_str,
                               p['genre'], cell(p['final']), cell(rat, '{}'),
                               cell(p.get('n_main'), '{}'), cell(p.get('smile')), cell(eyes_basis(p)),
                               ','.join(p.get('flags', [])), ','.join(map(str, alts)),
                               ' '.join((p.get('caption') or '').split())]) + '\n')
    jobs = []  # (sheet path, ids, cols)
    total_bench = sum(1 for i, _ in rows if not kept(photos[i]))
    for n in range(1, len(days) + 1):
        ids = [i for i, _ in rows if day[i] == n]
        picks = [i for i in ids if kept(photos[i])]
        bench = sorted(set(ids) - set(picks), key=lambda i: -photos[i]['final'])
        if max_bench and total_bench > max_bench:
            day_cap = max(1, round(max_bench * len(bench) / total_bench))
            if len(bench) > day_cap:
                # Keep top bench + high-smile / group-shot rescue candidates that models under-pick.
                rescue = [i for i in bench[day_cap:]
                          if (photos[i].get('n_main') or 0) >= 3 or (photos[i].get('smile') or 0) >= 0.6][:max(3, day_cap // 4)]
                bench = bench[:day_cap] + rescue
        for kind, sel in (('picks', picks), ('bench', bench)):
            jobs += [(os.path.join(d, f'{kind}-d{n}-{k // SHEET_N + 1:02d}.jpg'), sel[k:k + SHEET_N], SHEET_COLS)
                     for k in range(0, len(sel), SHEET_N)]
    # Dedicated closer-look burst tie-break sheets when close calls exist.
    tie_ids = []
    for ids in by_scene.values():
        cc = [i for i in ids if photos[i].get('close_call')]
        if len(cc) >= 2:
            tie_ids.extend(sorted(cc, key=lambda i: (not kept(photos[i]), -photos[i]['final']))[:3])
    for k in range(0, len(tie_ids), 9):
        jobs.append((os.path.join(d, f'ties-{k // 9 + 1:02d}.jpg'), tie_ids[k:k + 9], 3))
    px = sum(w * h for w, h in (contact_sheet(photos, ids, path, cols=cols) for path, ids, cols in jobs))
    n_picks = sum(kept(photos[i]) for i, _ in rows)
    manifest = os.path.getsize(os.path.join(d, 'manifest.tsv'))
    est_tokens = int(px / 750 + manifest / 4)
    log(f'{d}: manifest.tsv ({len(rows)} scenes: {n_picks} picks, {len(rows) - n_picks} bench) + {len(jobs)} sheets; '
        f'reading all of it is ~{est_tokens / 1000:.0f}k tokens')  # image tokens ~ w*h/750
    return dict(dir=d, sheets=[p for p, _, _ in jobs], n_scenes=len(rows), n_picks=n_picks, est_tokens=est_tokens)


def look(out_dir, ids):
    """A closer look at a few photos: 3 across, larger tiles."""
    photos = load_state(out_dir)['photos']
    if bad := [i for i in ids if not 0 <= i < len(photos)]:
        sys.exit(f'no such ids {bad}')
    os.makedirs(os.path.join(out_dir, 'agent'), exist_ok=True)
    path = os.path.join(out_dir, 'agent', 'look-' + '-'.join(map(str, ids[:8])) + '.jpg')
    contact_sheet(photos, ids, path, cols=3)
    print(path)


def apply_edits(out_dir, edits_path, tag_originals):
    """Apply an LLM pass's edits.json (schema: .claude/skills/photo-roundup/SKILL.md), then remove agent/.
    Supports optional 'swap': {'old_id': new_id} to replace a hero in-place (preserving rank & caption)."""
    state = load_state(out_dir)
    photos = state['photos']
    with open(edits_path, encoding='utf-8') as f:
        e = json.load(f)

    def ids(v):
        v = [int(i) for i in v]
        if bad := [i for i in v if not 0 <= i < len(photos)]:
            sys.exit(f'{edits_path}: no such ids {bad}')
        return v
    drop, add = set(ids(e.get('drop') or [])), ids(e.get('add') or [])
    raw_swap = e.get('swap') or {}
    swaps = {int(k): int(v) for k, v in (raw_swap.items() if isinstance(raw_swap, dict) else raw_swap)}
    ids(list(swaps.keys()) + list(swaps.values()))
    if both := drop.intersection(add) | drop.intersection(swaps.values()):
        sys.exit(f'{edits_path}: ids both dropped and added/swapped: {sorted(both)}')
    if bad := [i for i in add + list(swaps.values()) if rejected(photos[i])]:
        sys.exit(f'{edits_path}: rejected on the review page, not added: {bad}')
    for key, field in (('captions', 'caption'), ('keywords', 'keywords')):
        m = e.get(key) or {}
        for i, v in zip(ids(m), m.values()):
            photos[i][field] = v

    was = sorted((i for i, p in enumerate(photos) if kept(p)), key=lambda i: (photos[i]['rank'], photos[i].get('tie') or ''))
    was_set = set(was)
    active_swaps = {oi: ni for oi, ni in swaps.items() if oi in was_set and oi not in drop}
    for old_i, new_i in active_swaps.items():
        for k in ('caption', 'keywords'):
            if k in photos[old_i] and k not in photos[new_i]:
                photos[new_i][k] = photos[old_i][k]
    picks = [active_swaps.get(i, i) for i in was if i not in drop] + add
    picks = list(dict.fromkeys([i for i in ids(e.get('order') or []) if i in picks] + picks))
    for p in photos:
        p['pick'] = False
        p.pop('rank', None)
        p.pop('tie', None)
    for r, i in enumerate(picks, 1):
        photos[i].update(pick=True, rank=r)
    by_sc = {}
    for i in picks:
        if 'scene' in photos[i]:
            by_sc.setdefault(photos[i]['scene'], []).append(photos[i])
    for same in by_sc.values():
        if len(same) > 1:
            _relabel_scene_ties(same)
    mirror(out_dir, state, tag_originals)
    save_state(out_dir, state)
    shutil.rmtree(os.path.join(out_dir, 'agent'), ignore_errors=True)
    log(f'{len(picks)} picks: {len(set(was) - set(picks))} dropped, {len(set(picks) - set(was))} added, '
        f'{len(active_swaps)} swapped, {len(e.get("captions") or {})} recaptioned -> {out_dir}')


def pick_folder():
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
    except Exception:  # no tkinter or no display (headless Linux): the folder must be given
        return None
    try:
        return filedialog.askdirectory(title='Select photo folder')
    finally:
        root.destroy()


def main():
    sys.stdout.reconfigure(errors='replace')  # Hebrew/Japanese folder names in a cp1252 console or log
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', nargs='?')
    p.add_argument('--topk', type=str, default=None,
                   help='max picks: a number (50), a share of scenes (25%%), or 0 (one per scene). '
                        'Default: half up to 500 photos, then slower growth up to 450')
    p.add_argument('--profile', choices=sorted(PROFILES), default='default',
                   help='optional preset: default (tuned weights), general (turns allure bonus off), '
                        'social (stronger appeal/smiles), landscape (no face/allure bias)')
    p.add_argument('--burst-ties', action='store_true',
                   help='also keep the runner-up frame (007a/007b) when two frames of a burst are too close to call')
    p.add_argument('--diversity', type=float, default=1.0,
                   help='how strongly repeats are penalised (default: 1.0; >1 for more variety, <1 for more shots of one subject)')
    p.add_argument('--scene-sim', type=float, default=SCENE_SIM, help='SigLIP similarity floor to stay in a scene')
    p.add_argument('--blur', type=float, default=BLUR, help='hard-reject below this focus of the sharpest '
                   'region (0 = off; never applied to intentional blur / long exposures)')
    p.add_argument('--vlm-images', type=int, default=800,
                   help='how many photos the VLM judges (~0.25s each): scene heroes + close-call burst alternates; '
                        'the rest still compete, on score alone')
    p.add_argument('--no-vlm', action='store_true', help='skip the VLM stages (fast, no captions)')
    p.add_argument('--no-captions', action='store_true', help='skip VLM caption generation for picks (faster)')
    p.add_argument('--vlm-backend', choices=('auto', 'gguf', 'gguf-fast', 'hf'), default='auto',
                   help='local VLM backend: auto (Qwen3.5-9B GGUF via llama-server if present, else PyTorch NF4), '
                        'gguf (Qwen3.5-9B), gguf-fast (Qwen3.5-4B, 7GB VRAM), or hf (Qwen3-VL-8B NF4)')
    p.add_argument('--no-cache', action='store_true',
                   help='ignore/skip <out>/picker_cache.npz (cache lives only inside the output folder)')
    p.add_argument('--tag-originals', action=argparse.BooleanOptionalAction, default=True,
                   help='write caption/keywords (and review stars/rejects) into the picks\' originals, empty fields only; '
                        'pixels, file dates and existing fields are never changed (default: on; a run made with '
                        '--no-tag-originals stays that way for its --review and --apply)')
    p.add_argument('--out', help='output folder (default: "<folder> (picker)" on the Desktop)')
    p.add_argument('--watermark', default=WATERMARK, type=lambda v: v.replace('\\n', '\n'),
                   help='signature on the share copies, \\n for a new line (default: $PICKER_WATERMARK, else none)')
    p.add_argument('--size', type=int, default=0, metavar='PX',
                   help='long edge of the share copies (default: full size; 2160 is plenty for Instagram or a phone)')
    p.add_argument('--sheets-max-bench', type=int, default=None, metavar='N',
                   help='cap bench scenes on contact sheets (0 = all; default 0 for --sheets, 150 for --llm)')
    p.add_argument('--llm-model', help='override model name for --llm (e.g. gemini-3.5-flash-lite, claude-sonnet-5-5, gpt-4.1-mini)')
    p.add_argument('--llm-brief', default='', help='custom curation brief for --llm (e.g. "best travel highlights")')
    p.add_argument('--llm-max-cost', type=float, default=2.0, help='max estimated USD for --llm before aborting')
    p.add_argument('--yes', action='store_true', help='skip interactive confirmation prompts (e.g. for --llm)')
    mode = p.add_mutually_exclusive_group()  # instead of a new run, work on an earlier one
    mode.add_argument('--review', action='store_true', help="reopen an earlier run's review page")
    mode.add_argument('--sheets', nargs='?', const=[], metavar='IDS',
                      type=lambda v: [int(i) for i in v.split(',') if i.strip()],
                      help='optional LLM pass: write <out>/agent/ (manifest.tsv + numbered contact sheets); '
                           'with ids, e.g. 12,40,41, a larger look at just those')
    mode.add_argument('--apply', metavar='EDITS_JSON', help="apply an LLM pass's edits, then remove <out>/agent/ "
                      '(schema: .claude/skills/photo-roundup/SKILL.md)')
    mode.add_argument('--llm', choices=('gemini', 'claude', 'openai'),
                      help='run an automated commercial VLM second pass on an earlier run (requires API key env var)')
    mode.add_argument('--demo', action='store_true', help='self-check (no GPU or models needed); prints ok')
    a = p.parse_args()
    if a.demo:
        return demo()

    folder = a.folder or pick_folder()
    if not folder or not os.path.isdir(folder):
        sys.exit(f'Not a folder: {folder}' if folder else 'No folder selected (usage: uv run picker.py <folder>).')
    out_dir = os.path.abspath(a.out or default_out(folder))
    earlier = a.review or a.sheets is not None or a.apply or a.llm
    if earlier and not os.path.exists(os.path.join(out_dir, 'picker.json')):
        sys.exit(f'No earlier run in {out_dir}: run picker on the folder first (or pass that run\'s --out).')
    if earlier and a.sheets is None:  # a run made with --no-tag-originals stays hands-off
        a.tag_originals = a.tag_originals and load_state(out_dir).get('tag_originals', True)
    if a.review:
        return serve(out_dir, write_meta=a.tag_originals)
    if a.sheets is not None:
        return look(out_dir, a.sheets) if a.sheets else agent_pack(out_dir, max_bench=a.sheets_max_bench or 0)
    if a.apply:
        return apply_edits(out_dir, a.apply, a.tag_originals)
    if a.llm:
        import llm_roundup
        mb = 150 if a.sheets_max_bench is None else a.sheets_max_bench
        return llm_roundup.run(out_dir, provider=a.llm, model=a.llm_model, brief=a.llm_brief,
                               max_bench=mb, max_cost=a.llm_max_cost,
                               yes=a.yes, tag_originals=a.tag_originals)
    src = os.path.abspath(folder)
    with contextlib.suppress(ValueError):  # different drives (D: photos, C: Desktop) can't nest
        if os.path.commonpath([src, out_dir]) in (src, out_dir):
            sys.exit(f'Output folder must be outside the photo folder (and not contain it): {out_dir}')
    bundle = load_taste_model()
    adopt(bundle)  # learned weights and VLM questions, if the bundle has them
    if a.profile != 'default':
        W.update(PROFILES[a.profile])
    vlm_spec = resolve_vlm_spec(a.vlm_backend)
    cur_vlm_key = vlm_key(vlm_spec)
    prior, reuse = {}, False  # a re-run of this folder keeps your stars and rejects, and (reuse: the same
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # model and questions) the VLM's answers and captions
        old = load_state(out_dir)
        prior, reuse = {p['path']: p for p in old['photos']}, old.get('vlm_key') == cur_vlm_key
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not any(
            os.path.exists(os.path.join(out_dir, m)) for m in ('picker.json', FEATURE_CACHE)):
        sys.exit(f'{out_dir} already has files not made by picker; choose another --out.')

    paths = list_images(folder)
    log(f'{len(paths)} images found')
    if not paths:
        sys.exit(0)

    need_crop = bool(bundle and 'crop' in bundle.get('blocks', ()))
    rows = embed_all(paths, need_crop=need_crop) if a.no_cache else embed_cached(paths, out_dir, need_crop=need_crop)
    log(f'analysed {len(rows)} on {device()}')

    stars = picasa_stars(folder)
    for r in rows:  # you already chose it: it ranks higher here too
        if r['rating'] is None and liked(r['path'], stars):
            r['rating'] = 4
        r.update({k: prior.get(r['path'], {}).get(k) for k in ('stars', 'rated')})  # last run's review-page stars / rejects

    ok = [r for r in rows if not r['junk'] and in_focus(r, a.blur)]
    n_junk = sum(r['junk'] for r in rows)
    log(f'{n_junk} black/white frames, {len(rows) - len(ok) - n_junk} out of focus')
    if not ok:
        sys.exit('Everything failed the blur threshold; lower --blur.')
    n_scenes = scenes(ok, SCENE_GAP, a.scene_sim)
    events(ok)
    if bundle:  # the trained model (train_taste.py)
        c = bundle['spec'].get('clean')
        log(f"taste model {bundle['spec']['name']}, trained {bundle['spec']['trained'][:10]}, weight {W['taste']:.1f}"
            + (f" (AUC {c['taste_auc']:.2f} on {c['events']} shoots you starred)" if c else ''))
        score(ok, taste=taste_predict(bundle, ok))
    else:
        log('no taste model: run train_taste.py to learn your picks')
        score(ok)
    order = scene_order(ok)
    log(f'{n_scenes} scenes, {len({r["event"] for r in ok})} outings')
    cands = candidates(order, a.vlm_images, alt_margin=1.5)
    vlm, use_vlm = None, not a.no_vlm and device() == 'cuda'
    try:
        if use_vlm:
            for r in cands:  # answers from the last run of this folder, if the model and questions match
                if reuse and 'vlm' in prior.get(r['path'], {}):
                    r['vlm'] = prior[r['path']]['vlm']
            ask = [r for r in cands if 'vlm' not in r]
            if ask:
                import torch
                log(f'loading VLM {vlm_id_str(vlm_spec)}')
                try:
                    vlm = open_vlm(a.vlm_backend)
                    log(f'VLM judging {len(ask)} candidates' + (f' ({len(cands) - len(ask)} answered last run)' if len(ask) < len(cands) else ''))
                    vlm_score(vlm, ask)
                except torch.OutOfMemoryError:  # a smaller GPU, or another app holding it: rank without the VLM
                    if vlm is not None:
                        vlm.close()
                    vlm, use_vlm = None, False
                    for r in cands:
                        r.pop('vlm', None)
                    torch.cuda.empty_cache()
                    log('the VLM ran out of GPU memory: ranking without it, and no captions '
                        '(close other GPU apps and run again)')
            else:
                log(f'VLM: all {len(cands)} candidates answered last run')
        if use_vlm:
            vlm_combine(cands)
        for r in ok:  # scenes past --vlm-images rank on score alone (vlm_total is centred, so 0 = typical)
            r['final'] = r['score'] + r.get('vlm_total', 0.0)
        # Rejected frames (review page, Lightroom) stay on the review page but can't be picked.
        picks, tie_added, topk_val, n_heroes = select_and_tag(
            order, len(paths), a.topk, diversity=a.diversity, burst_ties=a.burst_ties)
        all_picks = picks + tie_added
        if use_vlm and vlm is not None:
            import torch
            try:
                swapped, checked = vlm_tiebreak_bursts(vlm, order, picks, burst_ties=a.burst_ties)
                if checked:
                    log(f'VLM burst tie-breaker: checked {checked} close calls, swapped {swapped} heroes')
                    all_picks = sorted([r for g in order for r in g if kept(r)],
                                       key=lambda r: (r.get('rank', 10**9), r.get('tie') or ''))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                log('the VLM ran out of GPU memory during burst tie-breaking: keeping single-frame picks')
        log(f'{len(picks)} picks' + (f' (+{len(tie_added)} burst tie-break frames)' if tie_added else '')
            + (f' (stopped short of {topk_val}: the rest were weak or repeats)'
               if topk_val and len(picks) < min(topk_val, n_heroes) else ''))

        if use_vlm and not a.no_captions:
            for r in all_picks if reuse else []:  # last run's captions, including ones a Claude pass corrected
                r.update({k: v for k, v in prior.get(r['path'], {}).items() if k in ('caption', 'keywords', 'written')})
            need = [r for r in all_picks if not r.get('caption')]
            if need:
                log(f'captioning {len(need)} picks')
                import torch
                try:
                    vlm = vlm or open_vlm(a.vlm_backend)
                    for r, (cap, kws) in zip(need, vlm.captions([r['path'] for r in need])):
                        r['caption'], r['keywords'] = cap, kws
                except torch.OutOfMemoryError:
                    log('the VLM ran out of GPU memory while captioning: these picks have no captions')
    finally:
        if vlm is not None:
            vlm.close()
            vlm = None

    os.makedirs(out_dir, exist_ok=True)
    clear_output(out_dir)
    shown = [r for g in order for r in g]  # review set: every scene, hero first, alternates after
    for r in shown:
        r['flags'] = flags(r)
    state = dict(folder=folder, n_total=len(paths), n_scenes=n_scenes, watermark=a.watermark, size=a.size,
                 tag_originals=a.tag_originals, profile=a.profile, diversity=a.diversity, burst_ties=a.burst_ties,
                 vlm_key=cur_vlm_key if use_vlm else None,
                 photos=[public(r) for r in shown])
    mirror(out_dir, state, a.tag_originals)  # share copies, captions.txt, originals' captions
    save_state(out_dir, state)
    log(f'-> {out_dir}')
    if os.name == 'nt' and sys.stdout.isatty():
        os.startfile(out_dir)  # straight to the picks, ready to share
    if sys.stdin.isatty() and input('Open the review page to swap or rate picks? [y/N] ').strip().lower()[:1] == 'y':
        return serve(out_dir, write_meta=a.tag_originals)
    print(f'Review later: uv run picker.py --review "{folder}"' + (f' --out "{out_dir}"' if a.out else '')
          + ('  (your stars go into the files, for train_taste.py)' if a.tag_originals else ''))


def demo():
    import cv2
    rng = np.random.default_rng(0)

    def unit(v):
        return v / np.linalg.norm(v)

    base = unit(rng.normal(size=16))
    other = unit(rng.normal(size=16))

    def row(time, emb, sharp=500.0, **kw):
        r = dict(path=f'{time}.jpg', time=time, emb=emb, sharp=sharp, contrast=50.0, entropy=7.0,
                 colorfulness=30.0, clipped=0.0, n_faces=0, face_area=0.0, face_sharp=None, aesthetic=5.0,
                 genre='street', exposure=1 / 250, rating=None, edited=False, scene=0)
        r.update(kw)
        return r

    rows = [row(0, base), row(2, base), row(60, base), row(61, other)]
    assert scenes(rows, 10, 0.85) == 3, 'burst joins, time gap splits, new subject splits'
    assert [r['scene'] for r in rows] == [0, 0, 1, 2]

    pair = [row(0, base, 100.0), row(1, base, 9000.0)]
    score(pair)
    assert pair[1]['score'] > pair[0]['score'], 'sharper wins'
    pair = [row(0, base, 100.0, genre='abstract'), row(1, base, 9000.0, genre='abstract')]
    score(pair)
    assert abs(pair[1]['score'] - pair[0]['score']) < 1e-9, 'sharpness ignored for intentional blur'
    t = score_terms([row(0, base, allure=0.10), row(1, base, allure=-0.05), row(2, base, allure=-0.01)])['allure']
    assert t[0] > 2 and t[1] == t[2] == 0, 'allure: a bonus above the library mean, never a penalty'
    assert intentional_blur(row(0, base, exposure=0.5))

    pair = [row(0, base, clipped=0.5), row(1, base)]
    score(pair)
    assert pair[1]['score'] > pair[0]['score'], 'blown highlights lose'
    # Same frame twice, focus on the eye vs on the ear: the sharp eye wins.
    pair = [row(0, base, n_faces=1, face_area=0.1, eye_focus=0.05), row(1, base, n_faces=1, face_area=0.1, eye_focus=0.5)]
    score(pair)
    assert pair[1]['score'] > pair[0]['score'], 'sharp eyes win'
    # Blur gate: an f/1.4 portrait (soft frame, sharp eye) passes; so does an unmeasurable low-key frame.
    assert in_focus(row(0, base, sharp=0.01, eye_focus=0.3), 0.04)
    assert in_focus(row(0, base, sharp=float('nan')), 0.04)
    assert not in_focus(row(0, base, sharp=0.01), 0.04)
    # Dark subject costs; a spot-lit subject on a black stage and a candle-lit face (~80) don't.
    trio = [row(0, base, n_faces=1, face_lum=25.0), row(1, base, n_faces=1, face_lum=140.0), row(2, base, n_faces=1, face_lum=80.0)]
    score(trio)
    assert trio[0]['score'] < trio[1]['score'] == trio[2]['score']
    pair = [row(0, base, eyes_open=0.9, eyes_open_min=0.1, n_eyes=2), row(1, base, eyes_open=0.9, eyes_open_min=0.9, n_eyes=2),
            row(2, base)]
    score(pair)
    assert pair[0]['score'] < pair[1]['score'] == pair[2]['score'], 'a shut pair of eyes costs; open or no face does not'
    # A group of 5 with one blinker (main face open) isn't penalised; a pair with one blinker is.
    grp = [row(0, base, eyes_open=0.9, eyes_open_min=0.1, eyes_open_med=0.9, n_eyes=5),
           row(1, base, eyes_open=0.9, eyes_open_min=0.9, eyes_open_med=0.9, n_eyes=5),
           row(2, base, eyes_open=0.9, eyes_open_min=0.1, eyes_open_med=0.2, n_eyes=5)]
    score(grp)
    assert grp[0]['score'] == grp[1]['score'] > grp[2]['score'], 'one blinker in a group is normal; half the group is not'
    # Darkness, same rule: one face in shadow in a group is fine; a dark main face, or one of a pair, isn't.
    lit = dict(n_faces=5, face_lum=140.0, face_lum_med=130.0, n_main=5)
    d = [row(0, base, face_lum_min=20.0, **lit), row(1, base, face_lum_min=120.0, **lit),
         row(2, base, n_faces=2, face_lum=140.0, face_lum_min=25.0, face_lum_med=82.5, n_main=2)]
    score(d)
    assert d[0]['score'] == d[1]['score'] > d[2]['score']

    # Per-genre z-scoring: a mediocre landscape must not outrank the best street shot.
    g = [row(0, base, genre='landscape', nima=7.0, musiq=7.0), row(1, base, genre='landscape', nima=6.5, musiq=6.5),
         row(2, base, genre='street', nima=5.5, musiq=5.5), row(3, base, genre='street', nima=4.0, musiq=4.0)]
    score(g)
    assert g[2]['score'] > g[1]['score']

    # VLM candidates: each scene's best frame comes before any scene's second-best, then by score.
    g1 = [row(0, base, score=5.0), row(1, base, score=4.9), row(2, base, score=4.8)]
    g2 = [row(3, other, score=1.0), row(4, other, score=0.5)]
    assert candidates([g1, g2], 4) == [g1[0], g2[0], g1[1], g1[2]]

    # Selection: the redundant twin loses to a slightly worse but different photo; quotas share events.
    a_, b_, c_, d_ = row(0, base, event=0), row(1, base, event=0), row(2, other, event=0), row(3, unit(rng.normal(size=16)), event=0)
    a_['final'], b_['final'], c_['final'], d_['final'] = 3.0, 2.9, 2.5, 0.0
    assert select([a_, b_, c_, d_], 2) == [a_, c_]

    # One long portrait session (similar, not identical, frames) may take several slots but must not
    # crowd out the rest.
    session = [row(i, unit(base + 0.12 * rng.normal(size=16)), event=0) for i in range(6)]  # pairwise ~0.8
    others = [row(100 + i, unit(rng.normal(size=16)), event=0) for i in range(4)]
    for i, r in enumerate(session):
        r['final'] = 3.0 - 0.1 * i
    for i, r in enumerate(others):
        r['final'] = 1.0 - 0.1 * i
    got = select(session + others, 8)
    assert all(r in got for r in others), [r['path'] for r in got]
    # A near-twin (0.89) of a pick shot a minute later loses to a distinct photo 1.5 spreads behind it;
    # shot an hour later, it beats that photo and stays.
    o = rng.normal(size=16)
    s2 = 0.89 * base + np.sqrt(1 - 0.89 ** 2) * unit(o - (o @ base) * base)  # similarity exactly 0.89
    for gap, both in ((60, False), (3600, True)):
        pair = [row(0, base, event=0), row(gap, s2, event=0)]
        rest = [row(9000 + i, unit(rng.normal(size=16)), event=0) for i in range(4)]
        for r, f in zip(pair + rest, (3.0, 2.9, 2.4, 2.3, 2.2, 2.1)):
            r['final'] = f
        assert (pair[1] in select(pair + rest, 2)) == both, gap
    # A con: many distinct shots that all look alike to SigLIP (pairwise ~0.63) must not stop it early
    # (the old sum over every similar pick took 11 of 15 here, and 89 of 110 on Icon 2026 day 3).
    r2 = np.random.default_rng(0)
    b2 = unit(r2.normal(size=16))
    con = [dict(path=str(i), event=0, time=60.0 * i, emb=unit(b2 + 0.2 * r2.normal(size=16)), final=3.0 - 0.15 * i) for i in range(20)]
    assert len(select(con, 15)) >= 13
    e0 = [row(i, unit(rng.normal(size=16)), event=0) for i in range(8)]
    e1 = [row(100 + i, unit(rng.normal(size=16)), event=1) for i in range(2)]
    for i, r in enumerate(e0 + e1):
        r['final'] = 10.0 - i
    assert any(r['event'] == 1 for r in select(e0 + e1, 4)), 'small outing still represented'
    saved = dict(W)
    adopt(dict(spec=dict(auc=0.5)))
    assert W['taste'] == 0, 'an untuned model at chance counts for nothing'
    W.update(saved)
    W['allure'] = 0
    adopt(dict(W=dict(allure=1.5, taste=5.0)))
    assert W['allure'] == 0 and W['taste'] == 5.0, 'a term switched off by hand stays off'
    W.clear(), W.update(saved)


    # Harvest: a pick is 4, a deletion 0, the rest of that folder 2 -- except the pick's own original
    # (exact duplicate); a near-identical burst frame stays a negative; uncurated folders give nothing.
    lib = [row(i, unit(rng.normal(size=16)), path=os.path.join('shoot', f'DSC{i}.JPG')) for i in range(5)]
    lib[0]['path'] = os.path.join('shoot', 'Picks 01.JPG')
    lib[1]['emb'] = lib[0]['emb']  # the original that pick was exported from (same second, same image)
    lib[3]['emb'] = unit(lib[0]['emb'] + 0.05 * rng.normal(size=16))  # a burst frame you passed over, 3 s later
    lib[2]['path'] = os.path.join('shoot', '.trashed-1-DSC2.JPG')
    lib += [row(9, unit(rng.normal(size=16)), path=os.path.join('uncurated', 'DSC9.JPG')),
            row(10, unit(rng.normal(size=16)), path=os.path.join('uncurated', '.trashed-1-DSC10.JPG'))]  # no stars/picks there
    import train_taste as T  # its labels and sampling are checked here too: one self-check for the repo
    got = {os.path.basename(r['path']): y for r, y in T.harvest(lib, set())}
    assert got == {'Picks 01.JPG': 4, '.trashed-1-DSC2.JPG': 0, 'DSC3.JPG': 2, 'DSC4.JPG': 2}, got
    assert T.spread(list(range(10)), 3) == [0, 3, 6] and T.spread([1, 2], 5) == [1, 2] and len(T.spread(list(range(151)), 150)) == 150
    # RAW+JPEG: one photo, kept once (as the JPEG); a RAW on its own is kept. Share copies are JPEGs.
    assert skip_raw_twins(['a.JPG', 'a.CR2', 'b.NEF', 'c.png', 'notes.txt']) == ['a.JPG', 'b.NEF', 'c.png']
    assert out_name(7, 'x/b.NEF') == '007_b.jpg' and out_name(1, 'x/a.JPG') == '001_a.JPG'

    # Focus: blur is caught, bokeh (sharp subject on a flat background) and low contrast are not.
    sharp_img = np.full((600, 800, 3), 128, np.uint8)
    for _ in range(300):  # hard edges, like a real in-focus scene (white noise would survive any blur)
        x, y = rng.integers(0, 800), rng.integers(0, 600)
        c = int(rng.integers(0, 255))
        cv2.rectangle(sharp_img, (int(x), int(y)), (int(x + rng.integers(5, 60)), int(y + rng.integers(5, 60))), (c, c, c), -1)
    blurred = cv2.GaussianBlur(sharp_img, (0, 0), 2)
    bokeh = np.full_like(sharp_img, 90)
    bokeh[200:400, 300:500] = sharp_img[200:400, 300:500]
    faint = (sharp_img // 6 + 100).astype(np.uint8)
    f = {k: measure(v)['sharp'] for k, v in dict(sharp=sharp_img, blurred=blurred, bokeh=bokeh, faint=faint).items()}
    assert f['blurred'] < 0.04 < f['bokeh'] and f['faint'] > 0.04, f
    assert measure(np.full((600, 800, 3), 5, np.uint8))['junk'], 'black frame is junk'
    # Face models outlive the loader threads: batch after batch reuses them (their destructor deadlocked).
    import gc
    for _ in range(2):
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(measure, [sharp_img] * 2))
        gc.collect()
    assert _face_pool.qsize() == 2, 'two face-model sets, shared by every thread'
    # Candle-lit: dark frame, a small flame, a dim but sharp textured face -> focus still measurable.
    candle = np.full((600, 800, 3), 6, np.uint8)
    candle[250:350, 350:450] = (sharp_img[250:350, 350:450] // 8 + 4)  # low-contrast detail
    candle[200:215, 395:405] = 255  # the flame
    mc = measure(candle)
    assert not mc['junk'] and np.isfinite(mc['sharp']) and mc['sharp'] > 0.04, mc['sharp']
    night = np.full((600, 800, 3), 10, np.uint8)
    night[100:120, 100:300] = 255  # street lights
    assert not measure(night)['junk'], 'night scene with lights is kept'

    # An unknown score (FGAesQ unavailable) counts as average, and picker.json stays valid JSON for the page.
    assert list(z([1.0, np.nan, 3.0])) == [-1.0, 0.0, 1.0] and public(dict(fgaes=float('nan')))['fgaes'] is None
    # FGAesQ is someone else's code, fetched at run time: if it breaks, its scores are unknown, not fatal.
    global _fgaesq
    real = _fgaesq
    fgaesq.cache_clear()
    _fgaesq = lambda: 1 / 0
    with contextlib.redirect_stdout(io.StringIO()):
        assert np.isnan(fg_scores([None, None], ['a', 'b'])).all()
    _fgaesq = real
    fgaesq.cache_clear()

    assert human_pick(os.path.join('x', 'Tokyo Picks', 'a.jpg')) and human_pick('Selects 2024/a.jpg')
    assert human_pick('Kyoto/Kyoto picks 01.jpg') and not human_pick('Picker/a.jpg') and not human_pick('x/a.jpg')
    assert human_pick('Icon 2016/Icon_2016_picks-001.jpg') and human_pick('NYCC_picks/a.jpg')
    assert human_pick('Glasgow/Worldcon 09-06-2025 20-40-01.JPG') and not human_pick('x/DSC09-06.JPG')

    # Share copies: shortest side capped, rotated upright, signed in the viewer's bottom-right corner
    # in a colour that contrasts with it, capture date and file time carried over.
    with tempfile.TemporaryDirectory() as td:
        # A phone's HEIC decodes, measures and exports like a JPEG.
        heic = os.path.join(td, 'phone.heic')
        Image.new('RGB', (640, 480), (90, 120, 160)).save(heic)
        assert load(heic) is not None
        export(heic, os.path.join(td, out_name(1, heic)), '')
        with Image.open(os.path.join(td, '001_phone.jpg')) as im:
            assert im.format == 'JPEG' and im.size == (640, 480)

        global MAX_SHORT
        saved_max_short = MAX_SHORT
        MAX_SHORT = 400
        try:
            def made(fill, size, orientation=1, long_edge=0):
                ex = Image.Exif()
                ex[274] = orientation
                ex.get_ifd(0x8769)[36867] = '2024:05:06 07:08:09'
                src = os.path.join(td, f'{fill}_{orientation}.jpg')
                Image.new('RGB', size, (fill,) * 3).save(src, exif=ex)
                os.utime(src, (1e9, 1e9))
                dst = src + '.out.jpg'
                export(src, dst, 'Test Name\n@test', long_edge)
                with Image.open(dst) as im:
                    im.load()
                    return im
            out = made(235, (600, 500))  # downscaled to 480x400 by MAX_SHORT
            assert min(out.size) == MAX_SHORT and out.size[0] > out.size[1] and os.path.getmtime(out.filename) == 1e9
            assert out.getexif().get_ifd(0x8769)[36867] == '2024:05:06 07:08:09'
            px = np.asarray(out.convert('L'))
            assert px[-100:, -200:].min() < 100 and px[:100, :200].min() > 200, 'dark ink, bottom-right only'
            out = made(20, (600, 400), long_edge=270)  # --size caps long edge + white ink on dark corner
            assert out.size == (270, 180), '--size caps the long edge'
            assert np.asarray(out.convert('L'))[-80:, -150:].max() > 150, 'white ink on a dark corner'
            out = made(235, (360, 240), orientation=6)  # stored sideways: shown 240 wide, 360 tall (not upscaled)
            assert out.size == (240, 360) and out.getexif().get(274, 1) == 1
            px = np.asarray(out.convert('L'))
            assert px[-100:, -150:].min() < 100 and px[:100, -150:].min() > 200
            with open(os.path.join(td, '.picasa.ini'), 'w') as f:  # a Picasa auto-colour edit keeps metadata & small size
                f.write('[120_1.jpg]\nfilters=autocolor=1;\n')
            picasa_ini.cache_clear()
            out = made(120, (360, 240))
            assert out.size == (360, 240), 'small photos are not upscaled'
            assert out.getexif().get_ifd(0x8769)[36867] == '2024:05:06 07:08:09', 'auto colour kept EXIF'
        finally:
            MAX_SHORT = saved_max_short

        # Share copies keep the photo's own metadata (GPS, XMP face tags, capture date).
        ex = Image.Exif()
        ex.get_ifd(0x8825)[2] = (32.0, 4.0, 0.0)
        ex.get_ifd(0x8769)[36867] = '2024:05:06 07:08:09'
        src, dst = os.path.join(td, 'gps.jpg'), os.path.join(td, 'gps.out.jpg')
        Image.new('RGB', (100, 80)).save(src, exif=ex, xmp=b'<x:xmpmeta><mwg-rs:Name>Alice</mwg-rs:Name></x:xmpmeta>')
        export(src, dst, '')
        with Image.open(dst) as out:
            assert out.getexif().get_ifd(0x8825) and b'Alice' in out.info.get('xmp', b'')
            assert out.getexif().get_ifd(0x8769)[36867] == '2024:05:06 07:08:09'

        # Cleanup only removes what the previous run's manifest lists; a folder without one is left alone.
        od = os.path.join(td, 'out')
        os.makedirs(od)
        for f in ('001_ours.jpg', '002_yours.jpg', 'notes.txt'):
            open(os.path.join(od, f), 'w').close()
        clear_output(od)
        assert len(os.listdir(od)) == 3, 'no manifest: nothing deleted'
        save_state(od, dict(photos=[dict(file='001_ours.jpg')]))
        clear_output(od)
        assert sorted(os.listdir(od)) == ['002_yours.jpg', 'notes.txt']

        # --tag-originals on a photo you already captioned and rated: pixels, file time and every
        # existing field stay exactly as they were; only the empty fields (keywords here) are filled.
        exe = shutil.which('exiftool')
        global RATED_LOG
        RATED_LOG = os.path.join(td, 'rated.txt')  # not the real log
        if exe:
            orig = os.path.join(td, 'orig.jpg')
            ex_orig = Image.Exif()
            ex_orig[315] = 'Me'  # EXIF:Artist
            xmp_orig = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
                        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                        b'<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="5">'
                        b'<dc:description><rdf:Alt><rdf:li xml:lang="x-default">My caption</rdf:li></rdf:Alt></dc:description>'
                        b'</rdf:Description></rdf:RDF></x:xmpmeta>')
            Image.new('RGB', (64, 48), (200, 40, 40)).save(orig, quality=95, exif=ex_orig, xmp=xmp_orig)
            os.utime(orig, (1e9, 1e9))
            mine = os.path.join(td, 'mine.jpg')
            mine2 = os.path.join(td, 'mine2.jpg')
            exifonly = os.path.join(td, 'exifonly.jpg')
            Image.new('RGB', (64, 48)).save(mine)
            Image.new('RGB', (64, 48)).save(mine2)
            ex_only = Image.Exif()
            ex_only[270] = 'Grandma at 90'  # EXIF:ImageDescription
            Image.new('RGB', (64, 48)).save(exifonly, exif=ex_only)
            dump_all = lambda *fs: json.loads(subprocess.run(
                [exe, '-j', '-G1', '-XMP:all', '-EXIF:all', '-IPTC:all', *fs],
                capture_output=True, text=True, check=True).stdout)
            before, px_before = dump_all(orig)[0], np.asarray(Image.open(orig)).copy()
            assert before['XMP-dc:Description'] == 'My caption' and before['XMP-xmp:Rating'] == 5 and before['IFD0:Artist'] == 'Me'
            # Batch caption/keyword writes across orig, mine (1st write) and exifonly in one process, then test picker caption replace.
            exiftool([(orig, 'A new caption', ['cosplay'], 'cosplay', 'Old "picker" $caption'),
                      (mine, 'Old "picker" $caption', [], None, None),
                      (exifonly, 'A new caption', [], None, None)], originals=True)
            exiftool([(mine, 'Fixed caption', [], None, 'Old "picker" $caption')], originals=True)
            # Batch review-page ratings: orig stays 5, mine corrects -1 -> 4, mine2 clears 4 -> 0.
            exif_ratings_batch([(orig, 3, None), (mine, -1, None), (mine2, 4, None)])
            exif_ratings_batch([(mine, 4, -1), (mine2, 0, 4)])
            after_orig, after_mine, after_mine2, after_exif = dump_all(orig, mine, mine2, exifonly)
            assert np.array_equal(np.asarray(Image.open(orig)), px_before), 'pixels untouched'
            assert os.path.getmtime(orig) == 1e9, 'file time kept'
            changed = {k for k in before if k != 'SourceFile' and after_orig.get(k) != before[k]}
            assert not changed, f'existing fields changed: {changed}'
            assert after_orig['XMP-dc:Description'] == 'My caption' and after_orig['XMP-xmp:Rating'] == 5
            assert after_orig.get('XMP-dc:Subject') == 'cosplay', 'empty keyword field filled'
            assert after_mine.get('XMP-dc:Description') == 'Fixed caption'
            assert after_mine.get('XMP-xmp:Rating') == 4
            assert after_mine2.get('XMP-xmp:Rating') is None
            assert after_exif.get('IFD0:ImageDescription') == 'Grandma at 90' and after_exif.get('XMP-dc:Description') is None

    assert parse_caption('A cat on a wall.\nKeywords: cat, wall, Sun.') == ('A cat on a wall.', ['cat', 'wall', 'sun'])
    im = Image.new('RGB', (1, 1))
    im.info['xmp'] = b'<x xmp:Rating="-1"/>'
    assert file_rating(im) == -1
    # Optional Claude pass: sheets + manifest show one tile per scene, and edits round-trip into the
    # output folder (a moved pick is renamed, not re-exported; agent/ is removed afterwards).
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, 'src'), os.path.join(td, 'out')
        os.makedirs(src), os.makedirs(out)
        day1, day2 = datetime(2026, 10, 3, 12).timestamp(), datetime(2026, 10, 4, 12).timestamp()
        photos = []
        for i, (scene, t, pick) in enumerate([(0, day1, 1), (0, day1 + 2, 0), (1, day1 + 99, 2), (2, day2, 3), (3, day2 + 99, 0)]):
            path = os.path.join(src, f'p{i}.jpg')
            Image.new('RGB', (300, 200), (40 * i, 90, 160)).save(path)
            photos.append(dict(path=path, scene=scene, time=t, genre='cosplay', final=5.0 - i, pick=bool(pick)))
            if pick:
                photos[-1].update(rank=pick, file=out_name(pick, path), caption=f'cap{i}', written=f'cap{i}')
                export(path, os.path.join(out, photos[-1]['file']), '')
        save_state(out, dict(photos=photos, watermark=''))
        agent_pack(out)
        rows = [l.split('\t') for l in open(os.path.join(out, 'agent', 'manifest.tsv'), encoding='utf-8').read().splitlines()[1:]]
        assert [(r[0], r[1], r[3], r[11]) for r in rows] == [('0', '1', '1', '1'), ('2', '1', '2', ''), ('3', '2', '3', ''), ('4', '2', '', '')]
        assert sorted(os.listdir(os.path.join(out, 'agent'))) == ['bench-d2-01.jpg', 'manifest.tsv', 'picks-d1-01.jpg', 'picks-d2-01.jpg']
        before = os.path.getmtime(os.path.join(out, '001_p0.jpg'))
        edits = os.path.join(td, 'edits.json')
        with open(edits, 'w', encoding='utf-8') as f:
            json.dump(dict(drop=[2], add=[4], captions={'4': 'new four'}, order=[4]), f)
        apply_edits(out, edits, tag_originals=False)
        assert sorted(f for f in os.listdir(out) if f.endswith('.jpg')) == ['001_p4.jpg', '002_p0.jpg', '003_p3.jpg']
        assert os.path.getmtime(os.path.join(out, '002_p0.jpg')) == before, 'renamed, not re-exported'
        assert not os.path.exists(os.path.join(out, 'agent'))
        assert open(os.path.join(out, 'captions.txt'), encoding='utf-8').read().splitlines()[0] == '001_p4.jpg\tnew four'
        # A review-page reject leaves the folder and can't be re-added by a pass.
        st = load_state(out)
        st['photos'][3]['stars'] = -1
        mirror(out, st, False)
        save_state(out, st)
        assert sorted(f for f in os.listdir(out) if f.endswith('.jpg')) == ['001_p4.jpg', '002_p0.jpg']
        agent_pack(out)
        assert '3' not in [l.split('\t')[3] for l in open(os.path.join(out, 'agent', 'manifest.tsv'), encoding='utf-8')][1:]
        clear_output(out)
        assert not os.path.exists(os.path.join(out, 'agent')), 're-run clears a stale pass'

    # New upgrades self-check: parse_topk (% + sublinear), burst ties, anchor-bounded scenes,
    # high-ISO noise-robust focus, XMP sidecar, SubSecTimeOriginal, feature cache inside out_dir.
    assert parse_topk(None, 234, 200) == 117 and parse_topk(None, 500, 400) == 250
    assert parse_topk(None, 3000, 1200) == 450 and parse_topk('25%', 1000, 200) == 50 and parse_topk('0', 500, 200) == 0
    assert out_name(7, 'x/a.JPG', 'a') == '007a_a.JPG' and out_name(7, 'x/b.NEF', 'b') == '007b_b.jpg'
    noisy_blur = np.clip(blurred.astype(np.float32) + rng.normal(0, 10.0, blurred.shape), 0, 255).astype(np.uint8)
    assert measure(noisy_blur)['sharp'] < 0.04, f'high-ISO blur must not fake sharpness: {measure(noisy_blur)["sharp"]}'
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, 'burst1.jpg')
        ex = Image.Exif()
        ex.get_ifd(0x8769)[36867] = '2026:05:06 07:08:09'
        ex.get_ifd(0x8769)[0x9291] = '5'  # 0.5s, NOT 0.005s
        Image.new('RGB', (100, 80)).save(p1, exif=ex)
        with open(os.path.join(td, 'burst1.xmp'), 'w', encoding='utf-8') as f:
            f.write('<x:xmpmeta><rdf:Description xap:Rating="5"/></x:xmpmeta>')
        with Image.open(p1) as im_:
            m_ = read_meta(im_, p1)
        assert abs((m_['time'] % 1.0) - 0.5) < 1e-6 and m_['rating'] == 5, m_
        assert sidecar_rating(p1) == 5

        # Vectorized noise/sharpness on non-divisible dims + zgroup edge cases.
        odd = np.full((599, 797, 3), 120, np.uint8)
        odd[100:300, 100:400] = sharp_img[100:300, 100:400]
        odd_sharp = measure(odd)['sharp']
        assert np.isfinite(odd_sharp) and odd_sharp > 0.04
        zg = zgroup([1.0, 3.0, np.nan, 5.0, 2.0, 2.0], ['a', 'a', 'a', 'b', 'c', 'c'])
        assert np.allclose(zg, [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), zg

        # Feature cache round-trip (NaN fields, need_crop=False) + _load_embs_for_state.
        cd = os.path.join(td, 'cache_out')
        crows = [dict(path=p1, emb=base.astype(np.float32), genre_sim=np.ones(len(GENRES), np.float32),
                      trait_sim=np.zeros(len(TRAITS), np.float32), sharp=float('nan'), aesthetic=6.0,
                      nima=float('nan'), musiq=5.5, fgaes=float('nan'), allure=0.1, face_box=(1, 2, 3, 4))]
        save_feature_cache(cd, crows, need_crop=False)
        loaded = load_feature_cache(cd, need_crop=False)
        assert len(loaded) == 1 and next(iter(loaded.values()))['face_box'] == (1, 2, 3, 4)
        embs_loaded = _load_embs_for_state(cd, [dict(path=p1)])
        assert embs_loaded is not None and np.allclose(embs_loaded[0], base, atol=1e-2)

        # Picasa crop64 + --size must not under-resolve via premature JPEG DCT draft decode.
        cdir = os.path.join(td, 'crop_test')
        os.makedirs(cdir)
        csrc, cdst = os.path.join(cdir, 'big.jpg'), os.path.join(cdir, 'big.out.jpg')
        Image.new('RGB', (800, 600), (100, 140, 180)).save(csrc)
        with open(os.path.join(cdir, '.picasa.ini'), 'w') as f:
            f.write('[big.jpg]\nfilters=crop64=1,4000400080008000;\n')
        picasa_ini.cache_clear()
        export(csrc, cdst, '', size=150)
        with Image.open(cdst) as cim:
            assert max(cim.size) == 150, cim.size

    # Cloud LLM pass helpers (json-repair, sanitize_edits guards, model-aware cost estimate, sheet grouping).
    import llm_roundup as LR
    assert LR.parse_json_response('```json\n{"drop": [1,], "notes": "ok"}\n```') == {'drop': [1], 'notes': 'ok'}
    assert LR.parse_json_response('{"drop": [1], "captions": {"2": "a \\"quoted\\" cat"') == {
        'drop': [1], 'captions': {'2': 'a "quoted" cat'}}
    fake_photos = [dict(pick=(i < 6), stars=(-1 if i == 7 else None)) for i in range(10)]
    san = LR.sanitize_edits(
        dict(drop=[0, 99, True], add=[6, 7], swap={1: 8}, keywords={'6': [None, 'Cat', ' ']}),
        fake_photos, rejected)
    assert san['drop'] == [0] and san['add'] == [6] and san['swap'] == {'1': 8} and san['keywords'] == {'6': ['cat']}, san
    try:
        LR.sanitize_edits(dict(drop=[0, 1, 2, 3, 4, 5]), fake_photos, rejected)
        raise AssertionError('expected mass-drop safety guard')
    except RuntimeError:
        pass
    assert LR.estimate_cost_usd('claude', 100_000, model='claude-opus-4') > LR.estimate_cost_usd('claude', 100_000)
    assert [d for d, _ in LR._group_sheets_by_day(['bench-d1-01.jpg', 'picks-d1-01.jpg', 'ties-01.jpg'])] == [1, 'ties']

    print('ok')


if __name__ == '__main__':
    main()
