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
import argparse, contextlib, io, json, os, queue, re, shutil, subprocess, sys, tempfile, threading, time, warnings, webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache

import cv2
import numpy as np

os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')  # model-config chatter, not the user's problem
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')  # Windows without Developer Mode: harmless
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
VLM = 'Qwen/Qwen3-VL-8B-Instruct'  # loaded 4-bit (NF4) to fit 16GB; ~1.7x slower than 4B, clearly better judge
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
         rated=1.5, edited=0.3, vlm=1.5, probe=1.0, blink=1.0, dark_face=1.0)
W_HAND = dict(W)  # as above: adopt() scales taste from here, so calling it twice is the same as once
EYES_SHUT = 0.5  # MediaPipe eyes-open below this = a blink: the blink term and the 'eyes closed' flag
DARK_FACE = 70   # subject brightness (0-255) where the dark_face term starts; full 40 levels lower

# Grouping (scenes(), events()) and the diverse top-K (select()). Similarities are SigLIP so400m cosines:
# one person in one session 0.75-0.9, unrelated photos from the same day ~0.5.
BLUR = 0.04         # focus gate: clearly blurred frames score ~0.03 or less; 0.06 cut usable soft portraits
SCENE_SIM = 0.90    # SigLIP cosine floor to stay in a scene
SCENE_GAP = 30                         # s: a longer gap between frames starts a new scene
OUTING_GAP = 7200                      # s: a longer gap starts a new outing, with its own share of picks
DUP_SIM = 0.90                         # this close to a pick: skipped outright, whenever it was shot
NEAR_SIM, NEAR_SPREAD = 0.65, 0.2      # the nearest pick costs (sim - NEAR_SIM) / NEAR_SPREAD score spreads
SESSION_SIM, SESSION_K = 0.75, 0.3     # each same-session pick adds (sim - SESSION_SIM) / SESSION_K more
REVISIT_GAP, REVISIT_COST = 600, 0.5   # a similar pick shot over REVISIT_GAP s away costs only this share
STOP_SD = 1.5                          # stop short once the best left is this many spreads below the mean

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
CAPTION_Q = ('Write a short caption for sharing this photo: at most 10 words, plain and specific'
             '. Then a line starting "Keywords:" with '
             'up to 8 lowercase comma-separated keywords.')

_download = threading.Lock()


def model_file(url, sub=''):
    """A small model file, downloaded once into CACHE_DIR."""
    path = os.path.join(CACHE_DIR, sub, os.path.basename(url))
    with _download:
        if not os.path.exists(path):
            import urllib.request
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(url, path + '.part')
            os.replace(path + '.part', path)
    return path


# Face models live for the whole process in a pool shared by all loader threads. Per-thread copies
# died with their threads, and MediaPipe's destructor then deadlocked (seen when embedding folder by
# folder); building several at once can hang too, hence the lock.
_face_pool = queue.Queue()  # at most 2 model sets, built on first use: see faces()
for _ in range(2):
    _face_pool.put(None)
_build = threading.Lock()


def new_face_models():
    from mediapipe.tasks.python import BaseOptions, vision
    # Pooled models live until the process ends; MediaPipe's destructor would only deadlock (in a worker
    # thread) or throw (at interpreter shutdown). The OS reclaims everything at exit.
    vision.FaceLandmarker.__del__ = lambda self: None
    with _build:
        return (cv2.FaceDetectorYN.create(model_file(YUNET_URL), '', (320, 320), 0.6),
                vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_file(LANDMARKER_URL)), num_faces=1,
                    output_face_blendshapes=True, output_facial_transformation_matrixes=True)))


def faces(img, gray, lap, big):
    """Faces at 800px: count, the largest one's size and focus, and -- read from each main face's crop
    (MediaPipe needs the face big in its input) -- eyes open, smile, gaze at camera and head yaw.
    eyes_open_min is the worst of the main faces; n_eyes how many main faces were read.

    Two model sets for all 16 loader threads: YuNet and MediaPipe each run their own thread pools, so one
    copy per thread only contends (464 Cyprus ComicCon photos: 136 s with 16 copies, 93 s with 4, 85 s with 2)."""
    models = _face_pool.get() or new_face_models()
    try:
        return _faces(img, gray, lap, big, *models)
    finally:
        _face_pool.put(models)


IRIS, CORNERS = (468, 473), ((33, 133), (362, 263))  # MediaPipe landmarks: iris centres, eye corners


def eye_focus(big, k, pts, eye):
    """Focus of one eye on the 1600px image: a square around the iris, about the eye's width."""
    (cx, cy), (a, b) = pts[IRIS[eye]], CORNERS[eye]
    half = 0.6 * float(np.hypot(*(np.subtract(pts[a], pts[b])))) * k
    if half < 4:
        return None
    x0, y0 = int(cx * k - half), int(cy * k - half)
    patch = big[max(0, y0):y0 + int(2 * half), max(0, x0):x0 + int(2 * half)]
    if min(patch.shape) < 8:
        return None
    return focus(cv2.Laplacian(patch, cv2.CV_64F), patch, 5.0)


def _faces(img, gray, lap, big, det, marks):
    import mediapipe as mp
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
    # Soft face = soft photo; a dim face (little contrast) is unknown, not soft.
    out['face_sharp'] = focus(lap[y:y + fh, x:x + fw], gray[y:y + fh, x:x + fw], texture_floor(gray))
    k = big.shape[1] / w
    reads, lums = [], []
    for x, y, fw, fh in boxes[:6]:
        if fw * fh < 0.25 * boxes[0][2] * boxes[0][3]:
            break  # background faces don't decide the shot
        lums.append(float(gray[y:y + fh, x:x + fw].mean()))
        m = int(0.6 * max(fw, fh))
        x0, y0 = max(0, x - m), max(0, y - m)
        crop = img[y0:y + fh + m, x0:x + fw + m, ::-1]
        ch, cw = crop.shape[:2]
        if min(crop.shape[:2]) < 32:
            continue
        s = 256 / max(crop.shape[:2])
        crop = np.ascontiguousarray(cv2.resize(crop, None, fx=s, fy=s) if s > 1 else crop)
        res = marks.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        if res.face_blendshapes:
            d = {c.category_name: c.score for c in res.face_blendshapes[0]}
            look = max(d[f'eyeLook{a}{b}'] for a in ('In', 'Out', 'Up', 'Down') for b in ('Left', 'Right'))
            R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
            marks_ = res.face_landmarks[0]
            pts = [(x0 + q.x * cw, y0 + q.y * ch) for q in marks_]  # back in 800px frame coordinates
            ef = [f for f in (eye_focus(big, k, pts, e) for e in (0, 1)) if f is not None] if len(pts) > 473 else []
            reads.append((1 - max(d['eyeBlinkLeft'], d['eyeBlinkRight']),
                          (d['mouthSmileLeft'] + d['mouthSmileRight']) / 2, 1 - look,
                          abs(float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))), max(ef, default=None)))
    if reads:
        out.update(eyes_open=reads[0][0], eyes_open_min=min(r[0] for r in reads), eye_focus=reads[0][4], n_eyes=len(reads),
                   eyes_open_med=float(np.median([r[0] for r in reads])),
                   smile=float(np.mean([r[1] for r in reads])), gaze=reads[0][2], yaw=reads[0][3])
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
    photo library, where Picasa would index the copies as duplicates."""
    home = os.path.expanduser('~')
    desks = [os.path.join(home, 'Desktop'), os.path.join(home, 'OneDrive', 'Desktop')]  # OneDrive-backed Windows
    base = next((d for d in desks if os.path.isdir(d)), os.path.dirname(os.path.abspath(folder)))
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


RATING_RE = re.compile(rb'xmp:Rating(?:="|>)(-?\d)')  # in the XMP packet, as an attribute or an element


def file_rating(img, ex=None):
    """Existing star rating (Lightroom/Explorer/Bridge), or None. -1 = rejected; 0 means unrated."""
    m = RATING_RE.search(img.info.get('xmp') or b'')
    v = int(m.group(1)) if m else (ex or img.getexif()).get(Base.Rating)
    return int(v) if v else None


def read_meta(img, path):
    ex = img.getexif()
    sub = ex.get_ifd(IFD.Exif)
    raw = sub.get(Base.DateTimeOriginal) or ex.get(Base.DateTime)
    try:
        t = datetime.strptime(raw, '%Y:%m:%d %H:%M:%S').timestamp()
    except (TypeError, ValueError):
        t = os.path.getmtime(path)

    def num(tag):  # EXIF rationals -> float; some cameras store a tuple (e.g. two ISO values)
        v = sub.get(tag)
        v = v[0] if isinstance(v, tuple) and v else v
        return float(v) if v else None
    sw = str(ex.get(Base.Software) or '')
    return dict(time=t, hour=datetime.fromtimestamp(t).hour, exposure=num(Base.ExposureTime),
                rating=file_rating(img, ex),
                focal=num(Base.FocalLength), fnumber=num(Base.FNumber), iso=num(Base.ISOSpeedRatings),
                edited=bool(re.search(r'lightroom|photoshop|capture one|darktable|snapseed|dxo|luminar|gimp', sw, re.I)))


def load(path):
    """Decode once at reduced size (JPEG DCT scaling) and derive everything the GPU stage needs."""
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
    row['px800'] = rgb  # FGAesQ
    row['px_crop'] = person_crop(rgb, row.get('face_box'))
    row['px'] = np.asarray(im.resize((384, 384), Image.BICUBIC))  # SigLIP squashes, no crop
    im.thumbnail((512, 512), Image.BICUBIC)
    row['px512'] = np.asarray(im)  # NIMA / MUSIQ keep the aspect ratio
    return row


def person_crop(rgb, box):
    """The person under the largest face (about 4 face-widths wide, 7 tall), squashed to SigLIP's 384px:
    costume and pose, without the frame around them diluting it. None without a usable face."""
    if box is None:
        return None
    x, y, w, h = box
    H, W = rgb.shape[:2]
    x0, x1 = max(0, int(x - 1.5 * w)), min(W, int(x + 2.5 * w))
    y0, y1 = max(0, int(y - 0.5 * h)), min(H, int(y + 6.5 * h))
    if x1 - x0 < 48 or y1 - y0 < 48:
        return None
    return cv2.resize(np.ascontiguousarray(rgb[y0:y1, x0:x1]), (384, 384), interpolation=cv2.INTER_AREA)


def focus(lap, gray, min_sd):
    """Laplacian variance over the region's own contrast: dimensionless, so soft light or fog
    doesn't read as blur. Flat regions (sky, bokeh discs) are skipped -- there it's only noise."""
    sd = gray.std()
    return float(lap.var() / sd ** 2) if sd > min_sd else None


def texture_floor(gray):
    """What counts as 'textured' scales with the frame: a candle-lit scene has little absolute contrast."""
    return float(np.clip(0.3 * gray.std(), 3.0, 10.0))


def tile_sharpness(lap, gray, tiles=(6, 8)):
    """Focus of the sharpest textured region, not the frame: bokeh is not a flaw.

    Scale on 800px: a sigma-1.5 Gaussian blur of a sharp photo lands ~0.03; real photos ~0.1-2.
    """
    h, w = gray.shape
    th, tw = h // tiles[0], w // tiles[1]
    floor = texture_floor(gray)
    v = [focus(lap[y:y + th, x:x + tw], gray[y:y + th, x:x + tw], floor)
         for y in range(0, h - th + 1, th) for x in range(0, w - tw + 1, tw)]
    v = [f for f in v if f is not None]
    return float(np.percentile(v, 90)) if v else float('nan')  # nothing textured: unknown, not blurred


def measure(img, big=None):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    b, g, r = cv2.split(img.astype(np.float32))
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    nz = hist[hist > 0]
    return dict(
        sharp=tile_sharpness(lap, gray),
        contrast=float(gray.std()),
        entropy=float(-(nz * np.log2(nz)).sum()),
        colorfulness=float(np.std(np.abs(r - g)) + np.std(np.abs(0.5 * (r + g) - b))),
        clipped=float(hist[250:].sum()),  # blown highlights only: deep shadows are fine at night
        # Pocket shots / lens cap: dark AND not one bright point. A candle flame, a lamp or a lit window
        # (however small) keeps a low-key frame.
        junk=bool((gray.mean() < 25 and gray.max() < 120)
                  or (gray.mean() > 235 and np.percentile(gray, 1) > 200)),
        **faces(img, gray, lap, gray if big is None else big))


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
    txt, traits = text(GENRES.values()), text(TRAITS + ALLURE)
    # Two more aesthetic predictors, from pyiqa. Measured on 1,414 of my photos against my Picasa
    # stars: v2.5 alone swung from AUC 0.66 to 0.37 (worse than chance) by folder; averaging it with
    # NIMA and MUSIQ-AVA held 0.65-0.68 everywhere, for ~+30s per 1,000 photos.
    import pyiqa
    with contextlib.redirect_stdout(io.StringIO()):  # pyiqa prints a line per checkpoint it loads
        iqa = [pyiqa.create_metric(n, device=dev, as_loss=False) for n in ('nima', 'musiq-ava')]
    return model, head, txt, traits, dt, dev, iqa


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
    # Its 'series' mode (patches where two frames of a burst differ) found the frame I chose from a burst no
    # better than this single-photo score (0.588 vs 0.591, 1,265 pairs in 632 bursts) at many times the cost,
    # so it isn't used.
    return model, DiffToken(clip_model=model.clip_model, patch_selection='random')


def fg_scores(imgs, keys, draws=3):
    """FGAesQ scores (~1-10). It looks at 511 random patches, so each photo gets the mean of 3 draws,
    seeded by its path: the same photo scores the same on every run. 800px input: at full resolution
    the draws disagreed almost as much as different photos did (and preparing the input took 0.8 s)."""
    fg = fgaesq()
    if fg is None:
        return np.full(len(imgs), np.nan)
    import random, zlib, torch
    model, pre = fg
    out = []
    for d in range(draws):
        prepped = []
        for im, k in zip(imgs, keys):
            random.seed(zlib.crc32(f'{k}#{d}'.encode()))
            prepped.append(pre.process_image(im))
        P, E, M = (torch.stack([x[j] for x in prepped]).to(device()) for j in range(3))
        with torch.no_grad():
            out.append(model(P, E, M).squeeze(-1).float().cpu().numpy())
    return np.mean(out, 0)


def embed_all(paths, batch=32, keep=False):
    """Stream decode -> SigLIP. Returns rows with emb (L2-normed), aesthetic (~1-10) and genre.

    keep=True leaves the models loaded (train_taste.py and eval_stars.py embed folder by folder)."""
    import torch
    names = list(GENRES)
    rows, buf = [], []

    def flush():
        px = torch.from_numpy(np.stack([r.pop('px') for r in buf])).to(dev).permute(0, 3, 1, 2)
        px = px.to(dt) / 127.5 - 1  # SigLIP: mean 0.5, std 0.5 on every channel
        crops = [r.pop('px_crop') for r in buf]
        has = [i for i, c in enumerate(crops) if c is not None]
        with torch.no_grad():
            e = model.vision_model(pixel_values=px).pooler_output
            e = e / e.norm(dim=-1, keepdim=True)
            aes = head(e).squeeze(-1).float().cpu().numpy()
            gsim = (e @ txt.T).float()
            tsim = (e @ traits.T).float().cpu().numpy()
            ce = None
            if has:
                cx = torch.from_numpy(np.stack([crops[i] for i in has])).to(dev).permute(0, 3, 1, 2).to(dt) / 127.5 - 1
                ce = model.vision_model(pixel_values=cx).pooler_output
                ce = (ce / ce.norm(dim=-1, keepdim=True)).float().cpu().numpy()
            g = gsim.argmax(-1).cpu().numpy()
            by_shape = {}
            for r in buf:  # NIMA / MUSIQ: one call per image size (a shoot has a few aspect ratios)
                by_shape.setdefault(r['px512'].shape, []).append(r)
            for same in by_shape.values():
                x = torch.from_numpy(np.stack([r.pop('px512') for r in same])).to(dev).permute(0, 3, 1, 2).float() / 255
                for k, m in zip(('nima', 'musiq'), iqa):
                    for r, v in zip(same, m(x).flatten().tolist()):
                        r[k] = float(v)
        for r, v in zip(buf, fg_scores([Image.fromarray(r.pop('px800')) for r in buf], [r['path'] for r in buf])):
            r['fgaes'] = float(v)
        nt = len(TRAITS)
        for r, v, ei, gi, gs, ts in zip(buf, aes, e.float().cpu().numpy(), g, gsim.cpu().numpy(), tsim):
            r.update(aesthetic=float(v), emb=ei, genre=names[gi], genre_sim=gs, trait_sim=ts[:nt],
                     allure=float(ts[nt:].mean()), crop_emb=None)
        for k, i in enumerate(has):
            buf[i]['crop_emb'] = ce[k]
        rows.extend(buf)
        buf.clear()
        print(f'\r  {len(rows)}/{len(paths)}', end='', flush=True)

    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:  # PIL/cv2 release the GIL
        loaded = ex.map(load, paths)  # submitted now: the first photos decode while the models load
        # shortcut: every photo is queued at once; on a GPU slower than 16 decoders, finished rows pile up
        # (~2.7 MB each). Bound the prefetch (a deque of ~4 batches) if that ever matters.
        model, head, txt, traits, dt, dev, iqa = siglip()
        fgaesq()
        for r in loaded:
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


# ---------------------------------------------------------------- grouping + scoring

def scenes(rows, gap, sim):
    """Chain shots into scenes: consecutive, close in time, and similar (SigLIP cosine).

    Handheld reframing barely moves a SigLIP embedding, a new subject moves it a lot,
    so similarity is a far better veto than pixels.
    """
    rows.sort(key=lambda r: (r['time'], r['path']))
    sid = 0
    for i, r in enumerate(rows):
        if i and not (r['time'] - rows[i - 1]['time'] <= gap and float(r['emb'] @ rows[i - 1]['emb']) >= sim):
            sid += 1
        r['scene'] = sid
    return sid + 1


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
    if m.sum() > 1 and a[m].std():
        out[m] = (a[m] - a[m].mean()) / a[m].std()
    return out


def zgroup(vals, keys):
    """z-score within each group (genre); singleton groups get 0."""
    vals, keys, out = np.asarray(vals, float), np.asarray(keys), np.zeros(len(vals))
    for k in set(keys.tolist()):
        m = keys == k
        out[m] = z(vals[m])
    return out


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
    genre = [r['genre'] for r in rows]
    # Someone's eyes shut (blink > 0.5 on any main face) is a flaw in every genre, groups most of all.
    eyes = np.array([shut_eyes_basis(r) for r in rows])
    # A dark subject (face below DARK_FACE), not a dark frame: spot-lit stage performers on black score
    # 110-160, candle-lit faces 60-120; the dark shots I deleted from Icon 2026 day 2 were 24-45.
    flum = np.array([subject_lum(r) for r in rows], float)
    allure = np.array([r.get('allure', np.nan) for r in rows], float)
    return dict(
        sharp=sharp_on * z(np.log1p(sharp)),
        clip=-np.maximum(0, np.array([r['clipped'] for r in rows]) - 0.02),
        face=np.minimum(1, np.array([r['face_area'] for r in rows]) * 40),  # 0 without a face
        face_sharp=sharp_on * fsz,
        aesthetic=0.3 * z(aes) + 0.7 * zgroup(aes, genre),
        fgaes=z([r.get('fgaes', np.nan) for r in rows]),
        allure=np.nan_to_num(np.clip((allure - ALLURE_SCALE[0]) / ALLURE_SCALE[1], 0, 3)),
        edited=np.array([r['edited'] for r in rows], float),
        rated=np.array([(max(r['rating'], 0) - 2.5) / 2.5 if r['rating'] is not None else 0 for r in rows]),
        blink=-np.clip((EYES_SHUT - eyes) / EYES_SHUT, 0, 1),
        dark_face=-np.nan_to_num(np.clip((DARK_FACE - flum) / 40, 0, 1)))


def score(rows, taste=None):
    """r['score'] = sum(W[term] * term) + W['taste'] * z(taste), the taste model's predictions if given."""
    s = sum(W.get(k, 0.0) * v for k, v in score_terms(rows).items())
    if taste is not None:
        s += W['taste'] * z(taste)
        pct = 100 * (np.argsort(np.argsort(-np.asarray(taste))) + 1) / len(rows)  # 1 = your likeliest keeper
        for r, p in zip(rows, pct):
            r['taste'] = float(p)
    for r, v in zip(rows, s):
        r['score'] = float(v)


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


def candidates(order, cap):
    """What the VLM judges: every scene's best frame first (so no cluster is dropped on the
    aesthetic scores alone), then the other frames by score, up to cap. order: scenes, best first,
    each sorted best frame first."""
    rest = sorted((r for g in order for r in g[1:]), key=lambda r: -r['score'])
    return ([g[0] for g in order] + rest)[:cap]


def select(cands, topk):
    """Greedy top-K: score minus redundancy (MMR on SigLIP) under per-event quotas (~sqrt of size).

    Redundancy: the nearest pick costs (sim - NEAR_SIM) / NEAR_SPREAD score spreads; on top, every pick
    from the same session (sim > SESSION_SIM) adds (sim - SESSION_SIM) / SESSION_K, so the fifth frame of
    one portrait session pays for all four before it. SESSION_K 0.3, not 0.1: at 0.1 the stack left out
    the fire performer's 6th distinct move at +17 (spreads above the mean) while keeping an eggplant mascot
    at -9; four different shots of someone interesting beat two weaker shots of two people (Cyprus ComicCon:
    170 -> 198 picks of 232 asked, fire show 8 -> 14 frames, 2 picks dropped). A similar pick shot more than 10 minutes away
    (REVISIT_GAP) costs half: picking the best of a burst or session is the point, but the same cosplayer
    met again later is often a new keeper (Icon 2026 day 3: 91 -> 93 of my 117 picks; 0.3-0.6 all give
    93). Only same-session picks stack: at a con, a red-carpet shot resembles dozens of other red-carpet
    picks at 0.65-0.75, and summing all of those stopped Icon 2026 day 3 at 89 of 110 while leaving out a
    third of what was worth sharing. Near-duplicates (DUP_SIM) shot at different times (same torii gate,
    twice) are skipped outright.

    Stops short of topk once the best remaining candidate, penalties included, is more than STOP_SD (1.5)
    spreads below the average: a small folder yields fewer picks rather than padding with repeats.
    (At 1.0 it also cut decent distinct photos whenever one strong session lifted the average.)
    """
    if not topk:  # one per scene, everything
        return sorted(cands, key=lambda r: -r['final'])
    ev = np.bincount([r['event'] for r in cands])
    root = np.sqrt(ev)
    quota = np.maximum(1, np.ceil(topk * root / root.sum())).astype(int)
    left, out, used = list(cands), [], np.zeros(len(ev), int)
    E = np.stack([r['emb'] for r in cands])
    T = np.array([r['time'] for r in cands])
    idx = {id(r): i for i, r in enumerate(cands)}
    maxsim = np.full(len(cands), -1.0)
    near, stack = np.zeros(len(cands)), np.zeros(len(cands))
    finals = np.array([r['final'] for r in cands])
    unit, floor = finals.std() or 1.0, finals.mean() - STOP_SD * finals.std()
    while len(out) < topk:
        left = [r for r in left if maxsim[idx[id(r)]] < DUP_SIM]
        if not left:
            break
        adj = lambda r: r['final'] - unit * (near[idx[id(r)]] + stack[idx[id(r)]])
        good = [r for r in left if adj(r) >= floor] or ([] if out else left)
        if not good:
            break
        # An outing with nothing above the floor gives up the rest of its share.
        open_ = [r for r in good if used[r['event']] < quota[r['event']]] or good
        best = max(open_, key=adj)
        out.append(best)
        left.remove(best)
        used[best['event']] += 1
        sim = E @ best['emb']
        w = np.where(np.abs(T - best['time']) > REVISIT_GAP, REVISIT_COST, 1.0)
        maxsim = np.maximum(maxsim, sim)
        near = np.maximum(near, w * np.maximum(0.0, sim - NEAR_SIM) / NEAR_SPREAD)
        stack += w * np.maximum(0.0, sim - SESSION_SIM) / SESSION_K
    return out


# ---------------------------------------------------------------- taste model

# Scalar inputs of the trained taste model, and the transform shared by training and inference.
SCAL = ['aesthetic', 'nima', 'musiq', 'sharp', 'contrast', 'entropy', 'colorfulness', 'clipped', 'n_faces',
        'face_area', 'face_sharp', 'exposure', 'focal', 'fnumber', 'iso', 'aspect', 'hour',
        'eyes_open', 'eyes_open_min', 'smile', 'gaze', 'yaw', 'fgaes', 'allure']
COLOUR = ('colorfulness', 'contrast', 'entropy', 'clipped')  # what a Picasa edit moves; left out if the model says so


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
    X[miss] = np.take(median, np.where(miss)[1])
    flags = miss[:, [names.index(k) for k in ('exposure', 'focal', 'fnumber', 'iso', 'eyes_open')]].astype(float)
    return np.hstack([X, flags]), median


def taste_features(rows):
    """What the taste model reads, per photo (training and runs build it the same way)."""
    f = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])
    crop_ok = np.array([r.get('crop_emb') is not None for r in rows], float)
    return dict(emb=np.array([r['emb'] for r in rows], np.float32),
                gsim=np.array([r['genre_sim'] for r in rows], np.float32),
                tsim=np.array([r.get('trait_sim', np.zeros(len(TRAITS))) for r in rows], np.float32),
                crop=np.array([r['crop_emb'] if r.get('crop_emb') is not None else np.zeros(1152) for r in rows], np.float32),
                crop_ok=crop_ok, scal=np.stack([f(k) for k in SCAL], 1))


def taste_inputs(F, bundle):
    """The trained model's input matrix, exactly as train_taste.py built it: SigLIP squeezed to 64 dims,
    genre similarities, then whichever optional blocks it was trained with (appeal similarities, the
    person crop), and scalars minus the colour stats an edit moves -- centred on this run."""
    names = bundle['scal_names']
    C, _ = taste_scalars(F['scal'][:, [SCAL.index(k) for k in names]], bundle['scal_median'], names)
    C = np.delete(C, [names.index(k) for k in COLOUR], 1)
    parts = [bundle['pca'].transform(F['emb']), F['gsim']]
    if 'traits' in bundle.get('blocks', ()):
        parts.append(F['tsim'])
    if 'crop' in bundle.get('blocks', ()):
        parts += [bundle['pca_crop'].transform(F['crop']) * F['crop_ok'][:, None], F['crop_ok'][:, None]]
    X = np.hstack(parts + [C])
    return X - X.mean(0)


def taste_predict(bundle, rows):
    """The taste model's score per photo (a classifier's decision_function, a LightGBM ranker's predict)."""
    m = bundle['model']
    return (m.decision_function if hasattr(m, 'decision_function') else m.predict)(taste_inputs(taste_features(rows), bundle))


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
        return bundle if bundle['spec'].get('version') == 4 else None  # older: retrain with train_taste.py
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
        last = [len(t) - 1 for t in tails]
        keep = sorted(set(last))  # logits only where a question ends: ~30x less lm_head work and memory
        keep_t = torch.tensor(keep, device='cuda')
        out = [None] * len(paths)
        with ThreadPoolExecutor(8) as ex:
            for c in range(0, len(paths), chunk):  # decode a chunk ahead, not all 800 at once
                ids = range(c, min(c + chunk, len(paths)))
                imgs = dict(zip(ids, ex.map(lambda i: upright(paths[i], VLM_SIDE), ids)))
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
                            cache.batch_repeat_interleave(len(questions))
                            lg = self.model(input_ids=T.repeat(len(grp), 1).cuda(), past_key_values=cache,
                                            use_cache=False, logits_to_keep=keep_t).logits.float()
                        for a, i in enumerate(grp):
                            out[i] = [self._read(lg[a * len(questions) + j, keep.index(last[j])], kind)
                                      for j, (_, kind) in enumerate(questions)]
                print(f'\r  {ids[-1] + 1}/{len(paths)}', end='', flush=True)
        print()
        return out

    def _read(self, logits, kind):
        if kind == 'yn':
            return float(self.torch.softmax(logits[[self.yes, self.no]], 0)[0])
        p = self.torch.softmax(logits[self.digits], 0)
        return float((p * self.torch.arange(1, 6, device=p.device)).sum())

    def captions(self, paths, batch=24):  # 24: 1.4x faster than 8, same captions (greedy)
        out = []
        with ThreadPoolExecutor(8) as ex:
            for i in range(0, len(paths), batch):
                some = paths[i:i + batch]
                x = self._inputs(list(ex.map(lambda p: upright(p, VLM_SIDE), some)), [CAPTION_Q] * len(some))
                with self.torch.no_grad():
                    g = self.model.generate(**x, max_new_tokens=64, do_sample=False)
                out += self.proc.batch_decode(g[:, x['input_ids'].shape[1]:], skip_special_tokens=True)
        return [parse_caption(t) for t in out]


def parse_caption(text):
    cap, _, kw = text.partition('Keywords:')
    kws = [k.strip(' .').lower() for k in kw.replace('\n', ',').split(',') if k.strip(' .')]
    return ' '.join(cap.split()).strip('"'), kws[:8]


def upright(path, side):
    """The photo, rotated upright, fitted in side x side; JPEG DCT scaling does most of the shrinking."""
    with open_image(path) as im:
        im.draft('RGB', (side, side))
        im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((side, side))
    return im


def vlm_key():
    """What the stored VLM answers and captions depend on: a re-run reuses them only if this matches."""
    import hashlib
    spec = repr((VLM, VLM_SIDE, RATE_Q, CAPTION_Q, [(n, q) for n, q, _, _ in PROBES]))
    return hashlib.sha1(spec.encode()).hexdigest()[:12]


def questions():
    """What the VLM is asked, in answer order: the 1-5 rating, then each probe as a yes/no question."""
    return [(RATE_Q, 'rate')] + [(q + ' Answer yes or no.', 'yn') for _, q, _, _ in PROBES]


def vlm_answers(r, by_name):
    """The answers that apply to this photo: the rating, and each probe whose applies-to(r) holds."""
    applies = {n: a for n, _, a, _ in PROBES}
    return {n: v for n, v in by_name.items() if n == 'rating' or (n in applies and applies[n](r))}


def vlm_score(vlm, cands):
    """The VLM's rating and probes for each candidate, each probe kept only where it applies."""
    names = ['rating'] + [n for n, _, _, _ in PROBES]
    for r, ans in zip(cands, vlm.ask([r['path'] for r in cands], questions())):
        r['vlm'] = vlm_answers(r, dict(zip(names, ans)))


def vlm_terms(cands):
    """z(rating), and each probe centred over the photos it applies to (0 elsewhere). Raw P(yes) is biased
    per question, so each is centred -- but not scaled: a probe that says 'no' to everything must stay
    silent, not have its noise amplified."""
    t = {'vlm': z([r['vlm']['rating'] for r in cands])}
    for name, _, _, _ in PROBES:
        m = np.array([name in r['vlm'] for r in cands])
        col = np.zeros(len(cands))
        if m.sum() > 1:
            v = np.array([r['vlm'][name] for r in cands if name in r['vlm']])
            col[m] = v - v.mean()
        t['probe_' + name] = col
    return t


def vlm_combine(cands):
    """r['vlm'] answers -> r['vlm_total']."""
    t = vlm_terms(cands)
    tot = W['vlm'] * t['vlm'] + sum(W['probe'] * w * t['probe_' + n] for n, _, _, w in PROBES)
    for r, v in zip(cands, tot):
        r['vlm_total'] = float(v)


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
    Pixel data is never touched; -P keeps file times."""
    if not args:
        return
    exe = exiftool_exe()
    if not exe:
        return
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


def exif_rating(path, stars, prev):
    """Review-page stars into an original: only if it is unrated, or still holds `prev`, the rating picker
    wrote there -- so a mis-click can be corrected or cleared (stars=0), but your own rating stays.
    The path is also logged, so train_taste.py knows to read that folder's ratings."""
    if is_raw(path):
        return
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(RATED_LOG, 'a', encoding='utf-8') as f:
        f.write(path + '\n')
    cond = ['-userParam', f'PREV={"" if prev is None else prev}', '-if',
            'not $XMP-xmp:Rating or ($PREV ne "" and $XMP-xmp:Rating eq $PREV)']
    vals = ([f'-XMP-xmp:Rating={stars}', f'-XMP-microsoft:RatingPercent={[0, 1, 25, 50, 75, 99][max(stars, 0)]}']
            if stars else ['-XMP-xmp:Rating=', '-XMP-microsoft:RatingPercent='])
    run_exiftool([*cond, *vals, path, '-execute'], originals=True)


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
    with open_image(src, full=True) as im:
        if size:  # a JPEG decodes at 1/2-1/8 straight from the DCT (as load() does); no-op for RAW / HEIC
            im.draft('RGB', (round(im.width * size / max(im.size)), round(im.height * size / max(im.size))))
        im = ImageOps.exif_transpose(im)
    if im.mode not in ('RGB', 'L'):
        im = im.convert('RGB')
    edits = picasa_edits(src)  # the share copy should look the way you left it in Picasa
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


def out_name(rank, path):
    """'007_DSC01234.JPG': rank first, so the folder sorts best first. Share copies are always JPEG."""
    stem, ext = os.path.splitext(os.path.basename(path))
    return f'{rank:03d}_{stem}{ext if ext.lower() in (".jpg", ".jpeg") else ".jpg"}'


def clear_output(out_dir):
    """Remove only the files an earlier run's picker.json lists -- anything else in the folder stays.
    A Claude pass's agent/ goes too: its ids point into the old picker.json."""
    shutil.rmtree(os.path.join(out_dir, 'agent'), ignore_errors=True)
    try:
        ours = [os.path.basename(p['file']) for p in load_state(out_dir)['photos'] if p.get('file')]
    except (OSError, ValueError, KeyError, TypeError):
        return
    for f in ours + ['picker.json', 'captions.txt']:
        try:
            os.remove(os.path.join(out_dir, f))
        except OSError:
            pass


def write_captions(out_dir, photos):
    """captions.txt mirrors the output folder: one line per copy that has a caption, in rank order."""
    rows = sorted((p for p in photos if p.get('file') and p.get('caption')), key=lambda p: p['rank'])
    path = os.path.join(out_dir, 'captions.txt')
    if not rows:
        with contextlib.suppress(OSError):
            os.remove(path)
        return
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(f"{p['file']}\t{p['caption']}\n" for p in rows)


def public(r):
    keep = ('path', 'file', 'scene', 'event', 'genre', 'score', 'final', 'aesthetic', 'nima', 'musiq', 'fgaes', 'allure', 'taste', 'rating',
            'stars', 'caption', 'keywords', 'written', 'rated', 'flags', 'vlm', 'pick', 'rank', 'time', 'n_scene',
            'n_main', 'smile', 'eyes_open', 'eyes_open_min', 'eyes_open_med', 'n_eyes')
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
    want = [out_name(p['rank'], p['path']) if kept(p) else None for p in photos]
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
    tmp = os.path.join(out_dir, 'picker.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(out_dir, 'picker.json'))


def thumb(path):
    b = io.BytesIO()
    upright(path, 640).save(b, 'JPEG', quality=82)
    return b.getvalue()


def serve(out_dir, write_meta=False):
    """Local-only review server: thumbnails on the fly (nothing cached on disk). Stars and rejects go
    into the originals' rating (see exif_rating), where the next train_taste.py run learns from them."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = load_state(out_dir)
    photos = state['photos']

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _ours(self):  # the Host check stops DNS-rebinding pages from reading paths and originals
            return self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}')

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
                return self._send(json.dumps(state).encode(), 'application/json')
            if m and int(m.group(2)) < len(photos):
                p = photos[int(m.group(2))]['path']
                if m.group(1) == 'thumb':
                    return self._send(thumb(p), 'image/jpeg')
                if not p.lower().endswith(('.jpg', '.jpeg')):  # TIFF/BMP/PNG/WebP: a big JPEG any browser shows
                    b = io.BytesIO()
                    upright(p, 4000).save(b, 'JPEG', quality=92)
                    return self._send(b.getvalue(), 'image/jpeg')
                with open(p, 'rb') as f:
                    return self._send(f.read(), 'image/jpeg')
            return self.send_error(404)

        def do_POST(self):
            # Only our own page: a JSON content type forces a CORS preflight (which we never answer) on
            # any other site's request, and the Host check stops DNS-rebinding tricks.
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json' or not self._ours():
                return self.send_error(403)
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                i = int(req['id'])
                p = photos[i]
                stars = int(req.get('stars', 0))
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                return self.send_error(400)
            same = [q for q in photos if q['scene'] == p['scene']]
            if self.path == '/api/rate':  # stars 1-5, -1 reject, 0 clear
                if stars not in range(-1, 6):
                    return self.send_error(400)
                p['stars'] = stars or None
                if write_meta and (stars or p.get('rated') is not None):  # -1 = Lightroom's reject
                    exif_rating(p['path'], stars, p.get('rated'))  # the next training run reads both
                    p['rated'] = stars or None
            elif self.path == '/api/hero':  # swap this frame in as the scene's pick
                old = next((q for q in same if q.get('pick')), None)
                if old is p:
                    return self._send(json.dumps(state).encode(), 'application/json')
                if old is None:  # promoting a near miss: it joins the end of the ranking
                    p['pick'], p['rank'] = True, 1 + max((q.get('rank', 0) for q in photos), default=0)
                else:
                    p['pick'], p['rank'], old['pick'] = True, old.pop('rank'), False
                    # Same scene, same content: the frame being replaced lends its caption.
                    for k in ('caption', 'keywords'):
                        if k in old and k not in p:
                            p[k] = old[k]
            else:
                return self.send_error(404)
            mirror(out_dir, state, write_meta)
            save_state(out_dir, state)
            self._send(json.dumps(state).encode(), 'application/json')

    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)  # any free port
    port = srv.server_port
    url = f'http://127.0.0.1:{port}/'
    print(f'\nReview at {url}  (Ctrl+C to stop; ratings save as you go)')
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()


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
        draw.text((x + 4, y + 2), f'{i}  #{p["rank"]}' if kept(p) else f'{i}', font=font,
                  fill=(255, 220, 0) if kept(p) else (225, 225, 225))
    im.save(path, quality=85)
    return im.size


def agent_pack(out_dir):
    """What an optional Claude pass reads instead of the photos: agent/manifest.tsv and numbered sheets.

    One row and one tile per scene: its pick(s), or else its best frame (the 'bench'); its other frames
    are listed by id in 'alts'. Picks in shooting order, the bench best first; both split by calendar day
    so subagents can take a day each. Photos you rejected (review page or Lightroom) are left out.
    """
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
            f.write('\t'.join([str(i), str(day[i]), f'{when[i]:%H:%M}', str(p['rank']) if kept(p) else '',
                               p['genre'], cell(p['final']), cell(p.get('stars') or p.get('rating'), '{}'),
                               cell(p.get('n_main'), '{}'), cell(p.get('smile')), cell(eyes_basis(p)),
                               ','.join(p.get('flags', [])), ','.join(map(str, alts)),
                               p.get('caption', '')]) + '\n')
    jobs = []  # (sheet path, ids)
    for n in range(1, len(days) + 1):
        ids = [i for i, _ in rows if day[i] == n]
        picks = [i for i in ids if kept(photos[i])]
        bench = sorted(set(ids) - set(picks), key=lambda i: -photos[i]['final'])
        for kind, sel in (('picks', picks), ('bench', bench)):
            jobs += [(os.path.join(d, f'{kind}-d{n}-{k // SHEET_N + 1:02d}.jpg'), sel[k:k + SHEET_N])
                     for k in range(0, len(sel), SHEET_N)]
    px = sum(w * h for w, h in (contact_sheet(photos, ids, path) for path, ids in jobs))
    n_picks = sum(kept(photos[i]) for i, _ in rows)
    manifest = os.path.getsize(os.path.join(d, 'manifest.tsv'))
    log(f'{d}: manifest.tsv ({len(rows)} scenes: {n_picks} picks, {len(rows) - n_picks} bench) + {len(jobs)} sheets; '
        f'reading all of it is ~{(px / 750 + manifest / 4) / 1000:.0f}k tokens')  # image tokens ~ w*h/750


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
    """Apply a Claude pass's edits.json (schema: .claude/skills/photo-roundup/SKILL.md), then remove agent/."""
    state = load_state(out_dir)
    photos = state['photos']
    with open(edits_path, encoding='utf-8') as f:
        e = json.load(f)

    def ids(v):
        v = [int(i) for i in v]
        if bad := [i for i in v if not 0 <= i < len(photos)]:
            sys.exit(f'{edits_path}: no such ids {bad}')
        return v
    drop, add = set(ids(e.get('drop', []))), ids(e.get('add', []))
    if both := drop.intersection(add):
        sys.exit(f'{edits_path}: ids both dropped and added: {sorted(both)}')
    if bad := [i for i in add if rejected(photos[i])]:
        sys.exit(f'{edits_path}: rejected on the review page, not added: {bad}')
    for key, field in (('captions', 'caption'), ('keywords', 'keywords')):
        m = e.get(key, {})
        for i, v in zip(ids(m), m.values()):
            photos[i][field] = v

    was = sorted((i for i, p in enumerate(photos) if kept(p)), key=lambda i: photos[i]['rank'])
    picks = [i for i in was if i not in drop] + add
    picks = list(dict.fromkeys([i for i in ids(e.get('order', [])) if i in picks] + picks))
    for p in photos:
        p['pick'] = False
        p.pop('rank', None)
    for r, i in enumerate(picks, 1):
        photos[i].update(pick=True, rank=r)
    mirror(out_dir, state, tag_originals)
    save_state(out_dir, state)
    shutil.rmtree(os.path.join(out_dir, 'agent'), ignore_errors=True)
    log(f'{len(picks)} picks: {len(set(was) - set(picks))} dropped, {len(set(picks) - set(was))} added, '
        f'{len(e.get("captions", {}))} recaptioned -> {out_dir}')


def pick_folder():
    try:
        from tkinter import Tk, filedialog
        Tk().withdraw()
    except Exception:  # no tkinter or no display (headless Linux): the folder must be given
        return None
    return filedialog.askdirectory(title='Select photo folder')


def main():
    sys.stdout.reconfigure(errors='replace')  # Hebrew/Japanese folder names in a cp1252 console or log
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', nargs='?')
    p.add_argument('--topk', type=int, help='max picks overall (default: half the photos, at least 20 -- the author '
                   'keeps 47-50%% of a con day -- and picker stops sooner when only weak shots or repeats are left; '
                   '0 = one per scene)')
    p.add_argument('--scene-sim', type=float, default=SCENE_SIM, help='SigLIP similarity floor to stay in a scene')
    p.add_argument('--blur', type=float, default=BLUR, help='hard-reject below this focus of the sharpest '
                   'region (0 = off; never applied to intentional blur / long exposures)')
    p.add_argument('--vlm-images', type=int, default=800,
                   help='how many photos the VLM judges (~0.25s each): every scene\'s best, then the rest by score; '
                        'the rest still compete, on score alone')
    p.add_argument('--no-vlm', action='store_true', help='skip the VLM stages (fast, no captions)')
    p.add_argument('--tag-originals', action=argparse.BooleanOptionalAction, default=True,
                   help='write caption/keywords (and review stars/rejects) into the picks\' originals, empty fields only; '
                        'pixels, file dates and existing fields are never changed (default: on; a run made with '
                        '--no-tag-originals stays that way for its --review and --apply)')
    p.add_argument('--out', help='output folder (default: "<folder> (picker)" on the Desktop)')
    p.add_argument('--watermark', default=WATERMARK, type=lambda v: v.replace('\\n', '\n'),
                   help='signature on the share copies, \\n for a new line (default: $PICKER_WATERMARK, else none)')
    p.add_argument('--size', type=int, default=0, metavar='PX',
                   help='long edge of the share copies (default: full size; 2160 is plenty for Instagram or a phone)')
    mode = p.add_mutually_exclusive_group()  # instead of a new run, work on an earlier one
    mode.add_argument('--review', action='store_true', help="reopen an earlier run's review page")
    mode.add_argument('--sheets', nargs='?', const=[], metavar='IDS', type=lambda v: [int(i) for i in v.split(',')],
                      help='optional Claude pass: write <out>/agent/ (manifest.tsv + numbered contact sheets); '
                           'with ids, e.g. 12,40,41, a larger look at just those')
    mode.add_argument('--apply', metavar='EDITS_JSON', help="apply a Claude pass's edits, then remove <out>/agent/ "
                      '(schema: .claude/skills/photo-roundup/SKILL.md)')
    mode.add_argument('--demo', action='store_true', help='self-check (no GPU or models needed); prints ok')
    a = p.parse_args()
    if a.demo:
        return demo()

    folder = a.folder or pick_folder()
    if not folder or not os.path.isdir(folder):
        sys.exit(f'Not a folder: {folder}' if folder else 'No folder selected (usage: uv run picker.py <folder>).')
    out_dir = os.path.abspath(a.out or default_out(folder))
    earlier = a.review or a.sheets is not None or a.apply
    if earlier and not os.path.exists(os.path.join(out_dir, 'picker.json')):
        sys.exit(f'No earlier run in {out_dir}: run picker on the folder first (or pass that run\'s --out).')
    if earlier:  # a run made with --no-tag-originals stays hands-off
        a.tag_originals = a.tag_originals and load_state(out_dir).get('tag_originals', True)
    if a.review:
        return serve(out_dir, write_meta=a.tag_originals)
    if a.sheets is not None:
        return look(out_dir, a.sheets) if a.sheets else agent_pack(out_dir)
    if a.apply:
        return apply_edits(out_dir, a.apply, a.tag_originals)
    src = os.path.abspath(folder)
    with contextlib.suppress(ValueError):  # different drives (D: photos, C: Desktop) can't nest
        if os.path.commonpath([src, out_dir]) in (src, out_dir):
            sys.exit(f'Output folder must be outside the photo folder (and not contain it): {out_dir}')
    bundle = load_taste_model()
    adopt(bundle)  # learned weights and VLM questions, if the bundle has them
    prior, reuse = {}, False  # a re-run of this folder keeps your stars and rejects, and (reuse: the same
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # model and questions) the VLM's answers and captions
        old = load_state(out_dir)
        prior, reuse = {p['path']: p for p in old['photos']}, old.get('vlm_key') == vlm_key()
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not os.path.exists(os.path.join(out_dir, 'picker.json')):
        sys.exit(f'{out_dir} already has files not made by picker; choose another --out.')

    paths = list_images(folder)
    log(f'{len(paths)} images found')
    if not paths:
        sys.exit(0)
    if a.topk is None:
        a.topk = max(20, -(-len(paths) // 2))

    rows = embed_all(paths)
    log(f'analysed {len(rows)} on {device()}')

    stars = picasa_stars(folder)
    for r in rows:  # you already chose it: it ranks higher here too
        if r['rating'] is None and liked(r['path'], stars):
            r['rating'] = 4
        r.update({k: prior.get(r['path'], {}).get(k) for k in ('stars', 'rated')})  # last run's review-page stars / rejects

    ok = [r for r in rows if not r['junk'] and in_focus(r, a.blur)]
    log(f'{sum(r["junk"] for r in rows)} black/white frames, {len(rows) - len(ok) - sum(r["junk"] for r in rows)} out of focus')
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
    cands = candidates(order, a.vlm_images)
    vlm, use_vlm = None, not a.no_vlm and device() == 'cuda'
    if use_vlm:
        for r in cands:  # answers from the last run of this folder, if the model and questions match
            if reuse and 'vlm' in prior.get(r['path'], {}):
                r['vlm'] = prior[r['path']]['vlm']
        ask = [r for r in cands if 'vlm' not in r]
        if ask:
            import torch
            log(f'loading VLM {VLM}')
            try:
                vlm = Vlm()
                log(f'VLM judging {len(ask)} candidates' + (f' ({len(cands) - len(ask)} answered last run)' if len(ask) < len(cands) else ''))
                vlm_score(vlm, ask)
            except torch.OutOfMemoryError:  # a smaller GPU, or another app holding it: rank without the VLM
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
    heroes = [max(c, key=lambda r: r['final']) for g in order if (c := [r for r in g if not rejected(r)])]
    picks = select(heroes, a.topk)
    for r in heroes:
        r['pick'] = False
    for i, r in enumerate(picks, 1):
        r['pick'], r['rank'] = True, i
    log(f'{len(picks)} picks' + (f' (stopped short of {a.topk}: the rest were weak or repeats)'
                                  if a.topk and len(picks) < min(a.topk, len(heroes)) else ''))

    if use_vlm:
        for r in picks if reuse else []:  # last run's captions, including ones a Claude pass corrected
            r.update({k: v for k, v in prior.get(r['path'], {}).items() if k in ('caption', 'keywords', 'written')})
        need = [r for r in picks if not r.get('caption')]
        if need:
            log(f'captioning {len(need)} picks')
            import torch
            try:
                vlm = vlm or Vlm()
                for r, (cap, kws) in zip(need, vlm.captions([r['path'] for r in need])):
                    r['caption'], r['keywords'] = cap, kws
            except torch.OutOfMemoryError:
                log('the VLM ran out of GPU memory while captioning: these picks have no captions')
        del vlm

    os.makedirs(out_dir, exist_ok=True)
    clear_output(out_dir)
    shown = [r for g in order for r in g]  # review set: every scene, hero first, alternates after
    for r in shown:
        r['flags'] = flags(r)
    state = dict(folder=folder, n_total=len(paths), n_scenes=n_scenes, watermark=a.watermark, size=a.size, tag_originals=a.tag_originals,
                 vlm_key=vlm_key() if use_vlm else None,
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
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(measure, [sharp_img] * 8))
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
        out = made(235, (MAX_SHORT + 2000, MAX_SHORT + 1000))
        assert min(out.size) == MAX_SHORT and out.size[0] > out.size[1] and os.path.getmtime(out.filename) == 1e9
        assert out.getexif().get_ifd(0x8769)[36867] == '2024:05:06 07:08:09'
        px = np.asarray(out.convert('L'))
        assert px[-300:, -900:].min() < 100 and px[:300, :900].min() > 200, 'dark ink, bottom-right only'
        px = np.asarray(made(20, (3000, 2000)).convert('L'))
        assert px[-200:, -500:].max() > 150, 'white ink on a dark corner'
        out = made(235, (3000, 2000), orientation=6)  # stored sideways: shown 2000 wide, 3000 tall
        assert out.size == (2000, 3000) and out.getexif().get(274, 1) == 1
        assert made(235, (3000, 2000), long_edge=1080).size == (1080, 720), '--size caps the long edge'
        px = np.asarray(out.convert('L'))
        assert px[-200:, -500:].min() < 100 and px[:200, -500:].min() > 200
        assert np.asarray(made(235, (1000, 800))).shape[:2] == (800, 1000), 'small photos are not upscaled'
        with open(os.path.join(td, '.picasa.ini'), 'w') as f:  # a Picasa auto-colour edit keeps the metadata
            f.write('[120_1.jpg]\nfilters=autocolor=1;\n')
        out = made(120, (900, 600))
        assert out.getexif().get_ifd(0x8769)[36867] == '2024:05:06 07:08:09', 'auto colour kept EXIF'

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
            Image.new('RGB', (64, 48), (200, 40, 40)).save(orig, quality=95)
            subprocess.run([exe, '-q', '-overwrite_original', '-XMP-dc:Description=My caption',
                            '-XMP-xmp:Rating=5', '-EXIF:Artist=Me', orig], check=True)
            os.utime(orig, (1e9, 1e9))
            dump = lambda: json.loads(subprocess.run([exe, '-j', '-G1', '-XMP:all', '-EXIF:all', '-IPTC:all', orig],
                                                     capture_output=True, text=True).stdout)[0]
            before, px_before = dump(), np.asarray(Image.open(orig)).copy()
            exiftool([(orig, 'A new caption', ['cosplay'], 'cosplay', 'Old "picker" $caption')], originals=True)
            exif_rating(orig, 3, None)  # you rated it 5: a review-page click doesn't change that
            after = dump()
            assert np.array_equal(np.asarray(Image.open(orig)), px_before), 'pixels untouched'
            assert os.path.getmtime(orig) == 1e9, 'file time kept'
            changed = {k for k in before if k != 'SourceFile' and after.get(k) != before[k]}
            assert not changed, f'existing fields changed: {changed}'
            assert after['XMP-dc:Description'] == 'My caption' and after['XMP-xmp:Rating'] == 5
            assert after.get('XMP-dc:Subject') == 'cosplay', 'empty keyword field filled'
            # A caption picker itself wrote is replaced when corrected (prev = what it wrote); yours is not.
            mine = os.path.join(td, 'mine.jpg')
            Image.new('RGB', (64, 48)).save(mine)
            exiftool([(mine, 'Old "picker" $caption', [], None, None)], originals=True)
            exiftool([(mine, 'Fixed caption', [], None, 'Old "picker" $caption')], originals=True)
            tag = lambda f, t: json.loads(subprocess.run([exe, '-j', f'-{t}', f], capture_output=True,
                                                         text=True).stdout)[0].get(t.split(':')[-1])
            assert tag(mine, 'XMP-dc:Description') == 'Fixed caption'
            # Review-page stars: a mis-click can be corrected and cleared, since picker wrote it.
            exif_rating(mine, -1, None)
            exif_rating(mine, 4, -1)
            assert tag(mine, 'XMP-xmp:Rating') == 4
            exif_rating(mine, 0, 4)
            assert tag(mine, 'XMP-xmp:Rating') is None
            # A description that exists only in EXIF (Windows, some editors) is yours too.
            exifonly = os.path.join(td, 'exifonly.jpg')
            Image.new('RGB', (64, 48)).save(exifonly)
            subprocess.run([exe, '-q', '-overwrite_original', '-EXIF:ImageDescription=Grandma at 90', exifonly], check=True)
            exiftool([(exifonly, 'A new caption', [], None, None)], originals=True)
            assert tag(exifonly, 'EXIF:ImageDescription') == 'Grandma at 90' and tag(exifonly, 'XMP-dc:Description') is None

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

    print('ok')


if __name__ == '__main__':
    main()
