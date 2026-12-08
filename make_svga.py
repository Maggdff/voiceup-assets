#!/usr/bin/env python3
"""يحوّل فيديو/GIF أو مجلد صور PNG أو ملف .svga قديم إلى ملف SVGA 2.0 يعمل مع مشغّل VoiceUp.  (v3)

أمثلة:
  python make_svga.py clip.mp4 out/vip7.svga --kind frame --key green
  python make_svga.py clip.mp4 out/crown.svga --kind gift  --key black
  python make_svga.py clip.mp4 out/car.svga   --kind gift  --key auto
  python make_svga.py old/vip7.svga out/vip7.svga --kind frame --key green   # إصلاح ملف قديم

ما الجديد في v2:
  * مفتاح لوني حقيقي (chroma key) مع إزالة الانسكاب الأخضر من الحواف، ويحذف الخلفية فعلاً.
  * مفتاح أسود مع "مستوى أسود" يقتل ضجيج ضغط الفيديو (هو سبب ظهور الهدية كمستطيل فيديو).
  * --key auto: يكتشف لون الخلفية من حواف الفيديو.
  * تلاشي ناعم للحواف (--edge-fade) وتلاشي بداية/نهاية الهدية (--fade) فتبدو تأثيراً لا مقطعاً.
  * إطارات: حلقة سلسة بلا قفزة (--loop-blend)، وفتحة مركزية تُكتشف تلقائياً.
  * دقة تخزين أعلى + ضغط بـ libimagequant (أنعم) + ضبط تلقائي للحجم تحت --target-mb.
"""
import argparse, io, os, shutil, struct, subprocess, sys, tempfile, zlib
import numpy as np
from PIL import Image, ImageDraw

try:
    import imagequant
except Exception:  # يعمل بدونه لكن بجودة ضغط أقل
    imagequant = None
try:
    import oxipng
except Exception:
    oxipng = None
try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

KINDS = {
    # (عرض اللوحة, ارتفاعها, عرض التخزين الافتراضي, ارتفاعه)
    'frame': (400, 400, 400, 400),
    'gift': (640, 1138, 540, 960),
}

# ───────── protobuf ─────────
def wv(n):
    o = bytearray()
    while True:
        b = n & 127; n >>= 7
        if n: o.append(b | 128)
        else:
            o.append(b); return bytes(o)

def rv(b, i):
    r = s = 0
    while True:
        x = b[i]; i += 1; r |= (x & 127) << s; s += 7
        if x < 128: return r, i

def fld(num, wire, val):
    k = wv(num << 3 | wire)
    if wire == 0: return k + wv(val)
    if wire == 2: return k + wv(len(val)) + val
    if wire == 5: return k + val
    raise ValueError(wire)

def f32(x): return struct.pack('<f', x)

def parse(b):
    i = 0; out = []
    while i < len(b):
        k, i = rv(b, i); f, w = k >> 3, k & 7
        if w == 0: v, i = rv(b, i)
        elif w == 2:
            l, i = rv(b, i); v = b[i:i + l]; i += l
        elif w == 5: v = b[i:i + 4]; i += 4
        elif w == 1: v = b[i:i + 8]; i += 8
        else: raise ValueError(w)
        out.append((f, w, v))
    return out

# ───────── المفاتيح ─────────
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)

def parse_color(s):
    named = {'green': (0, 255, 0), 'blue': (0, 0, 255)}
    if s in named: return named[s]
    s = s.lstrip('#')
    if len(s) != 6: raise SystemExit('لون المفتاح: green أو blue أو auto أو black أو #RRGGBB')
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))

def _cbcr(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([-0.168736 * r - 0.331264 * g + 0.5 * b,
                     0.5 * r - 0.418688 * g - 0.081312 * b], axis=-1)

def detect_bg(frames, border=6):
    """يقدّر لون الخلفية من حواف أول/وسط/آخر إطار. يعيد (r,g,b) بين 0 و 1."""
    pts = []
    for im in (frames[0], frames[len(frames) // 2], frames[-1]):
        a = np.asarray(im.convert('RGB'), np.float32) / 255.0
        pts += [a[:border].reshape(-1, 3), a[-border:].reshape(-1, 3),
                a[:, :border].reshape(-1, 3), a[:, -border:].reshape(-1, 3)]
    return np.median(np.concatenate(pts), axis=0)

def key_color(rgba, kc, tol, soft, despill):
    """مفتاح لوني بمسافة كروما (CbCr) + فكّ المزج (unmix) لإزالة لون الخلفية من الحواف."""
    a = rgba.astype(np.float32) / 255.0
    rgb, al = a[..., :3], a[..., 3]
    kc = np.asarray(kc, np.float32)
    ck = _cbcr(kc[None, None, :])[0, 0]
    dmax = max(float(np.hypot(*ck)), 1e-3)
    d = np.hypot(*np.moveaxis(_cbcr(rgb) - ck, -1, 0))
    t = 1.0 - d / dmax                      # 1 = خلفية تماماً ، 0 = ليس من لون الخلفية
    # ظلال داكنة جداً: كروماها غير موثوق، فلا نحذفها بسهولة
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    t = t * smoothstep(0.02, 0.12, lum)
    lo, hi = tol, tol + soft + 0.35
    alpha = 1.0 - smoothstep(lo, hi, t)
    # فكّ المزج: C = a*F + (1-a)*K  ←  F = (C-(1-a)K)/a   (a الحقيقي من t)
    a_true = np.clip(1.0 - t, 0.05, 1.0)[..., None]
    fg = (rgb - (1.0 - a_true) * kc) / a_true
    fg = np.where(alpha[..., None] < 0.999, np.clip(fg, 0, 1), rgb)
    # إزالة انسكاب اللون المتبقي (للأخضر/الأزرق)
    if despill > 0:
        ch = int(np.argmax(kc))
        if kc[ch] > 0.5 and np.sort(kc)[-2] < 0.5 * kc[ch]:
            others = [i for i in range(3) if i != ch]
            cap = fg[..., others].max(axis=-1)
            fg[..., ch] = fg[..., ch] * (1 - despill) + np.minimum(fg[..., ch], cap) * despill
    alpha = alpha * al
    alpha[alpha < 0.03] = 0
    return np.dstack([fg, alpha])

def solid_fill(m, alpha, thr=0.42, max_area=0.10, min_m=0.12):
    """يعبّئ الأجزاء الداكنة المحاطة بحواف ساطعة داخل الجسم الصلب (مثل مخمل التاج)،
    فتصبح معتمة بدل أن تكون شفافة. يعيد قناع الامتلاء بين 0 و 1."""
    if ndi is None: return np.zeros_like(alpha)
    h, w = m.shape
    core = m > thr
    r = max(1, int(round(w / 300)))
    closed = ndi.binary_closing(core, structure=np.ones((3, 3), bool), iterations=r)
    filled = ndi.binary_fill_holes(closed)
    holes = filled & ~core & (m > min_m)
    lab, n = ndi.label(holes)
    if n:
        areas = ndi.sum(holes, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = areas < max_area * h * w
        holes = keep[lab]
    S = np.clip(ndi.gaussian_filter(holes.astype(np.float32), 0.8) * 1.3, 0, 1)
    return S * smoothstep(0.06, 0.16, m)   # الأسود التام يبقى شفافاً (فجوات الزخرفة)

def key_black(rgba, level, gain, solid=True, plate=None):
    """مفتاح سطوع للتوهج: ألفا = السطوع بعد طرح مستوى الأسود (يقتل ضجيج الضغط).
    solid: يجعل الأجزاء الداكنة داخل الأجسام الصلبة معتمة بدل أن تظهر شفافة."""
    a = rgba.astype(np.float32) / 255.0
    rgb, al = a[..., :3], a[..., 3]
    if plate is not None:   # نطرح لوحة الخلفية الحقيقية (لكل قناة) بدل رقم ثابت
        rgb = np.clip((rgb - plate - level) / np.maximum(1.0 - plate - level, 1e-3), 0, 1)
    else:
        rgb = np.clip((rgb - level) / (1.0 - level), 0, 1)
    m = rgb.max(axis=2)
    alpha = np.clip(m * gain, 0, 1)
    alpha = smoothstep(0.0, 1.0, alpha) * 0.35 + alpha * 0.65   # ذيل ناعم للتوهج
    if plate is not None: alpha = alpha * smoothstep(0.0, 0.10, m)   # كتف ناعم يقتل الضباب الخافت
    alpha[m < 0.02] = 0
    out = np.clip(rgb / np.maximum(m, 1e-4)[..., None], 0, 1)
    if solid:
        S = solid_fill(m, alpha)
        if S.any():
            boost = np.clip(0.42 / np.maximum(m, 1e-3), 1, 2.2)[..., None]   # نرفع الظلال قليلاً كي لا تتحول بقعاً سوداء
            out = out * (1 - S[..., None]) + np.clip(rgb * boost, 0, 1) * S[..., None]
            alpha = np.maximum(alpha, S)
    return np.dstack([out, alpha * al])

def estimate_plate(frames, cap=0.30, pct=15, max_samples=16):
    """يقدّر لوحة الخلفية الثابتة (لكل قناة) كأدنى سطوع زمني لكل بكسل.
    الخلفية في فيديوهات الذكاء الاصطناعي ليست سوداء حقيقية (رمادي/أزرق داكن + انعكاس أرضية)، وطرح رقم ثابت
    يترك \"ضباباً\" فاتحاً على اللوحة كلها حدّه عند الحافة يظهر كخط أبيض عمودي. cap يمنع محو الأجزاء الداكنة من الجسم."""
    if ndi is None: return None
    idx = np.linspace(0, len(frames) - 1, min(max_samples, len(frames))).astype(int)
    raw = np.stack([np.asarray(frames[i].convert('RGB'), np.float32) / 255.0 for i in idx])
    P = np.percentile(raw, pct, axis=0)                      # (h,w,3)
    # محايدة: أدنى قناة فقط (تُطرح بالتساوي من القنوات الثلاث) كي لا تتلوّن ظلال الجسم الذهبي بالأحمر؛
    # وأي بكسل يبقى ساطعاً طوال الفيديو (> cap) هو جسم دائم لا خلفية فلا يُطرح منه شيء
    plate = np.where(P.max(axis=-1) <= cap, P.min(axis=-1), 0.0)[..., None]
    plate = ndi.minimum_filter(plate, size=(9, 9, 1))      # حذر عند حواف الجسم
    return ndi.gaussian_filter(plate, (6, 6, 0)).astype(np.float32)

def apply_key(im, key, bg, a):
    arr = np.asarray(im.convert('RGBA'))
    if key == 'none':
        res = arr.astype(np.float32) / 255.0
    elif key == 'black':
        res = key_black(arr, a.black_level, a.gain, not a.no_solid, getattr(a, 'plate', None))
    else:
        res = key_color(arr, bg, a.tol, a.soft, a.despill)
    al = res[..., 3]
    if a.choke > 0 and ndi is not None and key not in ('black', 'none'):
        for _ in range(int(round(a.choke))):
            al = ndi.minimum_filter(al, size=3)
        al = ndi.gaussian_filter(al, 0.6)
    if a.edge_fade > 0:
        h, w = al.shape
        e = a.edge_fade
        ry = np.minimum(np.arange(h), np.arange(h)[::-1]) / e
        rx = np.minimum(np.arange(w), np.arange(w)[::-1]) / e
        ramp = np.clip(np.minimum(ry[:, None], rx[None, :]), 0, 1)
        al = al * (ramp * ramp * (3 - 2 * ramp))
    res = np.dstack([res[..., :3], al])
    return res  # float32 0..1 (غير مضروب مسبقاً)

def clean_edges(arrs, max_lines=3):
    """يحذف خطاً ثابتاً بعرض 1-3 بكسل على حافة اللوحة (عمود/صف شبه شفاف كامل الطول في كل الإطارات).
    هذا هو \"الخط الأبيض/الرمادي العمودي\" الذي ينتج عن حافة الفيديو أو عن مصدر قديم؛ المحتوى الحقيقي
    لا يملأ الحافة كاملة في كل الإطارات، فلا يُمَسّ. يعيد عدد الخطوط المحذوفة لكل جهة."""
    A = np.stack([a[..., 3] for a in arrs]) > 0.04          # (n, h, w)
    h, w = A.shape[1:]
    sides = {
        'left':   lambda k: A[:, :, k].mean(),
        'right':  lambda k: A[:, :, w - 1 - k].mean(),
        'top':    lambda k: A[:, k, :].mean(),
        'bottom': lambda k: A[:, h - 1 - k, :].mean(),
    }
    cut = {}
    for name, cov in sides.items():
        j = 0
        while j <= max_lines and cov(j) > 0.9: j += 1
        # خط حقيقي = كامل في الخارج ثم يتبعه خط شبه فارغ؛ إن بقي الخط التالي ممتلئاً فهو محتوى وليس خطاً
        cut[name] = j if (0 < j <= max_lines and cov(j) < 0.5) else 0
    for a in arrs:
        al = a[..., 3]
        if cut['left']:   al[:, :cut['left']] = 0
        if cut['right']:  al[:, w - cut['right']:] = 0
        if cut['top']:    al[:cut['top'], :] = 0
        if cut['bottom']: al[h - cut['bottom']:, :] = 0
    return cut

def open_center_hole(res, hole_frac):
    """يجعل المنطقة المتصلة بالمركز شفافة تماماً (فتحة صورة الشخص) ويعيد قطرها التقريبي."""
    al = res[..., 3]
    h, w = al.shape
    diam = 0
    if ndi is not None:
        mask = al < 0.2
        lab, _ = ndi.label(mask)
        c = lab[h // 2, w // 2]
        if c:
            region = lab == c
            region = ndi.binary_dilation(region, iterations=1)
            res[..., 3] = np.where(region, 0, al)
            diam = 2 * np.sqrt(region.sum() / np.pi)
    if hole_frac > 0:
        yy, xx = np.mgrid[0:h, 0:w]
        r = hole_frac * min(w, h) / 2
        dist = np.sqrt((xx - w / 2 + .5) ** 2 + (yy - h / 2 + .5) ** 2)
        res[..., 3] = res[..., 3] * np.clip((dist - r) / 2.0, 0, 1)
        diam = max(diam, 2 * r)
    return res, diam

# ───────── المدخل ─────────
def crop_cover(im, view_w, view_h):
    r = view_w / view_h
    w, h = im.size
    if abs(w / h - r) > 0.01:
        if w / h > r:
            nw = int(h * r); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = int(w / r); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im

# ───────── قراءة svga جاهز: الخط الزمني الحقيقي + الصوت ─────────
SRC_INFO = {'audio_blobs': [], 'audio_entries': [], 'fps': None}
_PNG = b'\x89PNG'

def read_svga(path, view_w, view_h):
    """يعيد الإطارات كما تُعرض فعلاً (يطبّق موضع/حجم كل sprite)، ويحفظ الصوت المدمج لإعادة تضمينه."""
    t = parse(zlib.decompress(open(path, 'rb').read()))
    n = fps = 0; vw, vh = float(view_w), float(view_h)
    imgs = {}; blobs = []; entries = []
    for f, w, v in t:
        if f == 2:
            pf = {a: b for a, _, b in parse(v)}
            vw, vh = struct.unpack('<f', pf[1])[0], struct.unpack('<f', pf[2])[0]
            fps, n = pf.get(3, 0), pf.get(4, 0)
        elif f == 3:
            pp = parse(v); key = pp[0][2].decode(); data = pp[1][2]
            if data[:4] == _PNG: imgs[key] = Image.open(io.BytesIO(data)).convert('RGBA')
            else: blobs.append((key, data))
        elif f == 5:
            e = {a: b for a, _, b in parse(v)}
            entries.append({'key': e.get(1, b'').decode(), 'start': e.get(2, 0), 'end': e.get(3, 0),
                            'startTime': e.get(4, 0), 'total': e.get(5, 0)})
    sprites = []
    for f, w, v in t:
        if f == 4:
            pp = parse(v); key = pp[0][2].decode()
            if key not in imgs: continue
            fr = {}
            j = 0
            for ff, ww, x in pp[1:]:
                if ff != 2: continue
                if x:
                    d = parse(x); lay = [z for z in d if z[0] == 2]
                    L = {a: struct.unpack('<f', b)[0] for a, _, b in parse(lay[0][2])} if lay else {}
                    fr[j] = (L.get(1, 0.0), L.get(2, 0.0), L.get(3, vw), L.get(4, vh))
                j += 1
            sprites.append((key, fr))
    if not n or not sprites: raise SystemExit('تعذّر قراءة الخط الزمني من ملف svga')
    # عدد بكسلات الصورة لكل وحدة لوحة
    ratios = []
    for key, fr in sprites:
        for j, (x, y, w, h) in fr.items():
            ratios.append(imgs[key].size[0] / max(w, 1e-3)); break
    s = float(np.median(ratios)) if ratios else 1.0
    cw, ch = max(8, int(round(vw * s))), max(8, int(round(vh * s)))
    frames = []
    for j in range(n):
        canvas = None
        for key, fr in sprites:
            if j not in fr: continue
            x, y, w, h = fr[j]
            im = imgs[key]; tw, th = max(1, int(round(w * s))), max(1, int(round(h * s)))
            if im.size != (tw, th): im = im.resize((tw, th), Image.LANCZOS)
            px, py = int(round(x * s)), int(round(y * s))
            if canvas is None and (px, py) == (0, 0) and im.size == (cw, ch):
                canvas = im.copy(); continue
            if canvas is None: canvas = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
            layer = Image.new('RGBA', (cw, ch), (0, 0, 0, 0)); layer.paste(im, (px, py))
            canvas.alpha_composite(layer)
        frames.append(canvas if canvas is not None else Image.new('RGBA', (cw, ch), (0, 0, 0, 0)))
    SRC_INFO.update(audio_blobs=blobs, audio_entries=entries, fps=int(fps) or None)
    return frames

# ───────── دقة فائقة (Super-Resolution) ─────────
_SR_URL = 'https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x2.pb'
_SR = {}

def get_sr():
    """نموذج FSRCNN x2 (خفيف وسريع). يُنزَّل مرة واحدة بجانب السكربت؛ إن تعذّر يعود التكبير العادي."""
    if 'm' in _SR: return _SR['m']
    m = None
    try:
        import cv2
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'FSRCNN_x2.pb')
        if not os.path.exists(path):
            import urllib.request
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(_SR_URL, path)
        m = cv2.dnn_superres.DnnSuperResImpl_create(); m.readModel(path); m.setModel('fsrcnn', 2)
    except Exception as e:
        print(f'تنبيه: تعذّر تحميل نموذج الدقة الفائقة ({type(e).__name__})؛ سيُستخدم تكبير Lanczos مع تحديد خفيف.')
        m = None
    _SR['m'] = m
    return m

def sr_upscale(im):
    """يضاعف دقة صورة RGBA: الألوان (مضروبة مسبقاً فوق الأسود) والألفا كلٌّ على حدة بنموذج SR، مع تحديد خفيف."""
    import cv2
    a = np.asarray(im.convert('RGBA'), np.float32) / 255.0
    prem = (a[..., :3] * a[..., 3:4])
    bgr = np.ascontiguousarray((prem[..., ::-1] * 255 + 0.5).astype(np.uint8))
    al = np.ascontiguousarray(np.repeat((a[..., 3:4] * 255 + 0.5).astype(np.uint8), 3, axis=2))
    m = get_sr()
    if m is not None:
        up_c, up_a = m.upsample(bgr), m.upsample(al)[..., 0]
    else:
        up_c = cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
        up_a = cv2.resize(al[..., 0], None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    # تحديد خفيف (unsharp) على الألوان فقط
    blur = cv2.GaussianBlur(up_c, (0, 0), 1.0)
    up_c = cv2.addWeighted(up_c, 1.35, blur, -0.35, 0)
    c = np.clip(up_c[..., ::-1].astype(np.float32) / 255.0, 0, 1)
    al2 = np.clip(up_a.astype(np.float32) / 255.0, 0, 1)
    rgb = np.where(al2[..., None] > 1e-3, c / np.maximum(al2[..., None], 1e-3), 0)
    out = np.dstack([np.clip(rgb, 0, 1), al2])
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), 'RGBA')

# ───────── إزالة الضباب/الظلال الثابتة من مصدر مفتّح مسبقاً ─────────
def defog(arrs, pct=10, floor=0.03, max_samples=30, zone=0.20):
    """يقدّر «لوحة» ثابتة من الألفا (أدنى قيمة زمنية لكل بكسل) ويطرحها: هكذا تختفي الظلال/الضباب الثابت
    (مثل فينييت داكن أعلى/أسفل الشاشة) دون مسّ الأجسام المتحركة. يعيد متوسط اللوحة."""
    if ndi is None or len(arrs) < 6: return 0.0
    idx = np.linspace(0, len(arrs) - 1, min(max_samples, len(arrs))).astype(int)
    A = np.stack([arrs[i][..., 3] for i in idx])
    plate = np.percentile(A, pct, axis=0)
    plate = np.where(plate > floor, plate, 0.0)
    plate = ndi.gaussian_filter(plate, 1.2) * 1.05
    # اللوحة تُطبَّق في شريط أعلى/أسفل اللوحة فقط (حيث يقع الفينييت)، فالأجسام التي تبقى طويلاً وسط الشاشة (كسيارة) لا تُعدّ خلفية
    h = plate.shape[0]
    y = np.arange(h, dtype=np.float32) / max(h - 1, 1)
    band = np.clip(np.maximum((zone - y) / (0.4 * zone), (y - (1 - zone)) / (0.4 * zone)), 0, 1)
    plate = np.clip(plate * (band * band * (3 - 2 * band))[:, None], 0, 0.98)
    if plate.max() <= 0: return 0.0
    for r in arrs:
        al = r[..., 3]
        new = np.clip((al - plate) / np.maximum(1.0 - plate, 1e-3), 0, 1)
        new *= smoothstep(0.0, 0.05, al - plate)         # كتف ناعم: ما يساوي اللوحة تماماً يُمحى
        r[..., 3] = new
    edge_haze(arrs)
    return float(plate.mean())

def edge_haze(arrs, zone=0.13, dark=0.20):
    """الفينييت الداكن في الفيديو المولَّد يتحرك قليلاً فلا تلتقطه اللوحة الثابتة كاملاً. هنا نخفّف في شريط أعلى/أسفل اللوحة
    فقط كل بكسل داكن اللون وشبه شفاف (ضباب)، ونترك البكسلات المعتمة (جسم السيارة) والساطعة (الذهب/التوهج) كما هي."""
    h = arrs[0].shape[0]
    y = np.arange(h, dtype=np.float32) / max(h - 1, 1)
    edge = np.maximum(1 - y / zone, 1 - (1 - y) / zone)
    edge = np.clip(edge, 0, 1); edge = (edge * edge * (3 - 2 * edge))[:, None]
    for r in arrs:
        al = r[..., 3]
        lum = r[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
        haze = (1 - smoothstep(dark * 0.7, dark * 1.4, lum)) * (1 - smoothstep(0.72, 0.95, al)) * edge
        if ndi is not None:
            # منطقة صلبة كثيفة (جسم يملأ الحافة، مثل لقطة السيارة القريبة) ليست ضباباً: نحميها
            dens = ndi.gaussian_filter((al > 0.82).astype(np.float32), 10)
            haze = haze * (1 - smoothstep(0.30, 0.60, dens))
        r[..., 3] = al * (1 - haze)

def load_frames(src, view_w, view_h, dec_w, dec_h, fps, max_frames):
    """يعيد قائمة صور PIL RGBA بدقة (dec_w × dec_h) ونسبة اللوحة."""
    tmp = None
    if os.path.isdir(src):
        paths = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith('.png'))
        if not paths: raise SystemExit('لا توجد صور PNG في المجلد')
    elif src.lower().endswith('.svga'):
        fr0 = read_svga(src, view_w, view_h)[:max_frames]
        out = []
        for im in fr0:
            im = crop_cover(im, view_w, view_h)
            if im.size[0] > dec_w: im = im.resize((dec_w, dec_h), Image.LANCZOS)
            out.append(im)
        return out
    else:
        if not shutil.which('ffmpeg'): raise SystemExit('ffmpeg غير مثبّت')
        tmp = tempfile.mkdtemp()
        vf = (f'fps={fps},scale={dec_w}:{dec_h}:flags=lanczos+accurate_rnd+full_chroma_int:'
              f'force_original_aspect_ratio=increase,crop={dec_w}:{dec_h}')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vf', vf, '-frames:v', str(max_frames),
                        '-pix_fmt', 'rgba', os.path.join(tmp, '%04d.png')], check=True)
        paths = sorted(os.path.join(tmp, f) for f in os.listdir(tmp))
        if not paths: raise SystemExit('تعذّر استخراج إطارات من الفيديو')
    frames = []
    native = tmp is None and os.path.isdir(src) or src.lower().endswith('.svga')
    for p in paths[:max_frames]:
        im = crop_cover(Image.open(p).convert('RGBA'), view_w, view_h)
        if native:
            # مصدر جاهز (svga/صور): لا نكبّره فوق دقته الأصلية، فالتكبير لا يضيف تفاصيل ويضاعف الحجم
            if im.size[0] > dec_w:
                im = im.resize((dec_w, dec_h), Image.LANCZOS)
        elif im.size != (dec_w, dec_h):
            im = im.resize((dec_w, dec_h), Image.LANCZOS)
        frames.append(im)
    if tmp: shutil.rmtree(tmp, ignore_errors=True)
    return frames

# ───────── تحسينات زمنية ─────────
def loop_blend(arrs, k):
    """يجعل نهاية الحلقة تذوب في بدايتها (بلا قفزة). arrs: float RGBA غير مضروب مسبقاً."""
    n = len(arrs)
    k = min(k, n // 3)
    if k < 2: return arrs
    L = n - k
    def pm(x): return np.dstack([x[..., :3] * x[..., 3:4], x[..., 3]])
    def upm(x):
        a = x[..., 3:4]
        return np.dstack([np.where(a > 1e-4, x[..., :3] / np.maximum(a, 1e-4), 0).clip(0, 1), a[..., 0]])
    out = []
    for j in range(L):
        if j < k:
            w = j / k
            out.append(upm(pm(arrs[L + j]) * (1 - w) + pm(arrs[j]) * w))
        else:
            out.append(arrs[j])
    return out

def fade_alpha(i, n, fade):
    if fade <= 0: return 1.0
    return float(min(1.0, (i + 1) / (fade + 1), (n - i) / (fade + 1)))

# ───────── ضغط PNG ─────────
def to_straight_u8(res):
    return (np.clip(res, 0, 1) * 255 + 0.5).astype(np.uint8)

def resize_premult(res, w, h):
    """تصغير/تكبير على ألوان مضروبة مسبقاً لتفادي هالات داكنة/خضراء على الحواف."""
    if res.shape[1] == w and res.shape[0] == h: return res
    a = res[..., 3:4]
    pm = np.dstack([res[..., :3] * a, a[..., 0]]).astype(np.float32)
    chans = []
    for c in range(4):
        chans.append(np.asarray(Image.fromarray(pm[..., c], 'F').resize((w, h), Image.LANCZOS)))
    pm = np.clip(np.stack(chans, axis=-1), 0, 1)
    a2 = pm[..., 3:4]
    rgb = np.where(a2 > 1e-4, pm[..., :3] / np.maximum(a2, 1e-4), 0)
    return np.dstack([np.clip(rgb, 0, 1), a2[..., 0]])

def encode_png(res, colors, dither, quality=100):
    im = Image.fromarray(to_straight_u8(res), 'RGBA')
    if imagequant is not None:
        q = imagequant.quantize_pil_image(im, dithering_level=dither, max_colors=colors,
                                          min_quality=0, max_quality=quality)
    else:
        q = im.quantize(colors=colors, method=Image.FASTOCTREE, dither=Image.NONE)
    b = io.BytesIO(); q.save(b, 'PNG', optimize=True)
    data = b.getvalue()
    if oxipng is not None:
        try: data = oxipng.optimize_from_memory(data, level=3)
        except Exception: pass
    return data

def content_bbox(res, pad=3):
    """مستطيل المحتوى المرئي (ألفا > 1%) لقصّ الإطار عليه؛ يقلّل الحجم بلا أي فقد."""
    ys, xs = np.nonzero(res[..., 3] > 0.012)
    h, w = res.shape[:2]
    if len(xs) == 0: return (0, 0, 4, 4)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

def encode_one(res, colors, dither, quality, crop):
    box = content_bbox(res) if crop else (0, 0, res.shape[1], res.shape[0])
    x, y, cw, ch = box
    return encode_png(res[y:y + ch, x:x + cw], colors, dither, quality), box

def encode_all(arrs, scale, base_w, base_h, colors, dither, quality, crop, sample=None):
    w, h = max(8, int(round(base_w * scale)) // 2 * 2), max(8, int(round(base_h * scale)) // 2 * 2)
    idxs = range(len(arrs)) if sample is None else range(0, len(arrs), sample)
    out = {}
    for i in idxs:
        out[i] = encode_one(resize_premult(arrs[i], w, h), colors, dither, quality, crop)
    return out, (w, h)

def dedup_spans(arrs, thr):
    """يدمج الإطارات المتتالية المتطابقة تقريباً: الصورة تُحفظ مرة وتُعرض لعدة إطارات."""
    n = len(arrs)
    keep = [0]; owner = [0] * n
    def pm(x): return x[..., :3] * x[..., 3:4], x[..., 3]
    ref = pm(arrs[0])
    for i in range(1, n):
        cur = pm(arrs[i])
        d = (np.abs(cur[0] - ref[0]).sum(axis=2) + np.abs(cur[1] - ref[1])).mean() * 255 / 4
        if thr > 0 and d < thr:
            owner[i] = keep[-1]
        else:
            keep.append(i); owner[i] = i; ref = cur
    return keep, owner

# ───────── SVGA ─────────
def build_svga(pngs, layouts, owner, view_w, view_h, fps, alphas, audio=None):
    """pngs: صور فريدة؛ layouts: (x,y,w,h) بإحداثيات اللوحة لكل صورة؛ owner[j]: رقم الصورة المعروضة في الإطار j."""
    k = len(pngs); n = len(owner)
    top = bytearray()
    top += fld(1, 2, b'2.0.0')
    params = fld(1, 5, f32(float(view_w))) + fld(2, 5, f32(float(view_h))) + fld(3, 0, fps) + fld(4, 0, n)
    top += fld(2, 2, params)
    keys = [f'{i:04d}' for i in range(k)]
    for key, png in zip(keys, pngs):
        top += fld(3, 2, fld(1, 2, key.encode()) + fld(2, 2, png))
    transform = fld(1, 5, f32(1.0)) + fld(4, 5, f32(1.0))
    for i, key in enumerate(keys):
        x, y, w, h = layouts[i]
        layout = fld(1, 5, f32(x)) + fld(2, 5, f32(y)) + fld(3, 5, f32(w)) + fld(4, 5, f32(h))
        sp = bytearray(fld(1, 2, key.encode()))
        for j in range(n):
            if owner[j] == i:
                sp += fld(2, 2, fld(1, 5, f32(alphas[j])) + fld(2, 2, layout) + fld(3, 2, transform))
            else:
                sp += fld(2, 2, b'')
        top += fld(4, 2, bytes(sp))
    if audio:   # الصوت المدمج في المصدر: يُعاد تضمينه وطوله يتبع عدد الإطارات الجديد
        for key, data in audio['blobs']:
            top += fld(3, 2, fld(1, 2, key.encode()) + fld(2, 2, data))
        for e in audio['entries']:
            body = fld(1, 2, e['key'].encode())
            if e['start']: body += fld(2, 0, e['start'])
            body += fld(3, 0, n if e['end'] >= 0 else 0)
            if e['startTime']: body += fld(4, 0, e['startTime'])
            body += fld(5, 0, e['total'] or int(round(n * 1000 / max(fps, 1))))
            top += fld(5, 2, body)
    return zlib.compress(bytes(top), 9)

def verify(data, n, k, view_w, view_h, fps):
    t = parse(zlib.decompress(data))
    p = dict((f, v) for f, w, v in t if f == 2)
    pf = {f: v for f, w, v in parse(p[2])}
    assert struct.unpack('<f', pf[1])[0] == view_w and struct.unpack('<f', pf[2])[0] == view_h
    assert pf[3] == fps and pf[4] == n
    assert sum(1 for f, w, v in t if f == 3 and parse(v)[1][2][:4] == _PNG) == k
    sprites = [v for f, w, v in t if f == 4]
    assert len(sprites) == k
    shown = [0] * n
    for i, s in enumerate(sprites):
        fr = [v for f, w, v in parse(s) if f == 2]
        assert len(fr) == n
        for j, x in enumerate(fr):
            if x: shown[j] += 1
    assert all(c == 1 for c in shown), 'كل إطار يظهر فيه رسم واحد'

def preview(fulls, kind, hole_d, stored, path):
    """معاينة: صفّ على شطرنج، وللإطارات صفّ ثانٍ فوق صورة شخصية تجريبية. fulls: إطارات كاملة PIL."""
    n = len(fulls)
    idx = [int(i * (n - 1) / 7) for i in range(8)] if n >= 8 else list(range(n))
    ims = [fulls[i].convert('RGBA') for i in idx]
    th = []
    for im in ims:
        im = im.copy(); im.thumbnail((220, 300)); th.append(im)
    w = sum(i.width for i in th) + 10 * (len(th) + 1)
    rows = 2 if kind == 'frame' else 1
    h = (max(i.height for i in th) + 10) * rows + 10
    sheet = Image.new('RGBA', (w, h), (110, 110, 110, 255)); d = ImageDraw.Draw(sheet)
    for row in range(rows):
        x = 10; y0 = 10 + row * (max(i.height for i in th) + 10)
        for im in th:
            if row == 0:
                for yy in range(0, im.height, 16):
                    for xx in range(0, im.width, 16):
                        if (xx // 16 + yy // 16) % 2 == 0:
                            d.rectangle([x + xx, y0 + yy, x + min(xx + 15, im.width - 1), y0 + min(yy + 15, im.height - 1)], fill=(90, 90, 90, 255))
            else:
                bg = Image.new('RGBA', im.size, (30, 60, 120, 255))
                bd = ImageDraw.Draw(bg)
                r = (hole_d / stored / 2 if hole_d else 0.3) * im.width * 1.04
                cx, cy = im.width / 2, im.height / 2
                bd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(225, 185, 150, 255))
                sheet.paste(bg, (x, y0))
            sheet.alpha_composite(im, (x, y0)); x += im.width + 10
    sheet.convert('RGB').save(path)

def check_keyed(arrs, key):
    """تحذير إن بقيت خلفية معتمة عند الأركان (يعني أن المفتاح لم يحذف الخلفية)."""
    if key == 'none': return
    bad = 0
    for im in (arrs[0], arrs[len(arrs) // 2], arrs[-1]):
        h, w = im.shape[:2]
        s = max(4, min(h, w) // 40)
        corners = [im[:s, :s, 3], im[:s, -s:, 3], im[-s:, :s, 3], im[-s:, -s:, 3]]
        if np.mean([c.mean() for c in corners]) > 0.25: bad += 1
    if bad >= 2:
        print('تحذير: ما زالت الأركان معتمة، أي أن الخلفية لم تُحذف. جرّب --key auto أو لوناً مختلفاً أو ارفع --tol.')

# ───────── البرنامج ─────────
def main():
    ap = argparse.ArgumentParser(description='فيديو/صور/svga → SVGA 2.0 لـ VoiceUp (v3)')
    ap.add_argument('input'); ap.add_argument('output')
    ap.add_argument('--kind', choices=KINDS, required=True)
    ap.add_argument('--key', default='none', help='none | black | green | blue | auto | #RRGGBB')
    ap.add_argument('--fps', type=int, default=None, help='افتراضي: 20 للفيديو، ومعدل المصدر لملف svga')
    ap.add_argument('--max-frames', type=int, default=160)
    ap.add_argument('--tol', type=float, default=0.22, help='حدّ بدء حذف لون الخلفية (0-1). ارفعه إن بقيت حواف ملوّنة')
    ap.add_argument('--soft', type=float, default=0.10, help='نعومة حافة المفتاح')
    ap.add_argument('--despill', type=float, default=0.8, help='قوة إزالة انسكاب الأخضر/الأزرق (0-1)')
    ap.add_argument('--choke', type=float, default=0, help='تقليص الحافة بالبكسل لإخفاء هالة الخلفية')
    ap.add_argument('--black-level', type=float, default=None, help='مستوى الأسود المحذوف في --key black (افتراضي 0.07 للفيديو، 0.02 للمصدر المفتّح مسبقاً)')
    ap.add_argument('--gain', type=float, default=1.15, help='تكثيف التوهج في --key black')
    ap.add_argument('--no-solid', action='store_true', help='عطّل تعبئة الأجزاء الداكنة داخل الأجسام الصلبة (--key black)')
    ap.add_argument('--edge-fade', type=int, default=None, help='تلاشي حواف اللوحة بالبكسل (افتراضي: 10 للهدايا، 0 للإطارات)')
    ap.add_argument('--fade', type=int, default=None, help='تلاشي بداية/نهاية الهدية بعدد الإطارات (افتراضي 5 للهدايا)')
    ap.add_argument('--loop-blend', type=int, default=None, help='إطارات تذويب النهاية في البداية (افتراضي 8 للإطارات)')
    ap.add_argument('--hole', type=float, default=0.0, help='فتحة مركزية بنسبة من القطر (اختياري؛ تُكتشف تلقائياً)')
    ap.add_argument('--no-auto-hole', action='store_true', help='عطّل اكتشاف الفتحة المركزية تلقائياً')
    ap.add_argument('--colors', type=int, default=256)
    ap.add_argument('--quality', type=int, default=88, help='جودة التكميم 1-100: أقل = ملف أصغر. 85-92 شبه مطابقة للعين')
    ap.add_argument('--dither', type=float, default=0.5, help='تنعيم تدرجات الألوان (0-1) لتقليل التقطّع')
    ap.add_argument('--dedup', type=float, default=0.6, help='دمج الإطارات المتشابهة (0 = عطّل). أعلى = ملف أصغر')
    ap.add_argument('--min-fps', type=int, default=15, help='أدنى fps يسمح به الضبط التلقائي (مثل 15 لحركة أنعم)')
    ap.add_argument('--no-plate', action='store_true', help='عطّل طرح لوحة الخلفية في --key black (يعود لمستوى أسود ثابت)')
    ap.add_argument('--plate-cap', type=float, default=0.30, help='أقصى سطوع يُعدّ خلفية ثابتة (0-1)')
    ap.add_argument('--sr', action='store_true', help='دقة فائقة ×2 (نموذج FSRCNN) لمصدر svga/صور منخفض الدقة: حواف أنظف وتفاصيل أوضح')
    ap.add_argument('--no-defog', action='store_true', help='عطّل إزالة الظلال/الضباب الثابت من مصدر svga/صور جاهز')
    ap.add_argument('--no-edge-clean', action='store_true', help='عطّل حذف خط الحافة الثابت (عمود/صف شبه شفاف على حدود اللوحة)')
    ap.add_argument('--no-crop', action='store_true', help='عطّل قصّ كل إطار على حدود محتواه')
    ap.add_argument('--target-mb', type=float, default=None, help='الحد الأقصى للحجم (افتراضي 5.5 للهدايا و3.5 للإطارات)')
    ap.add_argument('--store-scale', type=float, default=1.0, help='معامل دقة التخزين (1 = الافتراضي للنوع)')
    a = ap.parse_args()

    vw, vh, sw, sh = KINDS[a.kind]
    sw, sh = int(sw * a.store_scale) // 2 * 2, int(sh * a.store_scale) // 2 * 2
    is_ready = os.path.isdir(a.input) or a.input.lower().endswith('.svga')
    if a.edge_fade is None: a.edge_fade = 10 if (a.kind == 'gift' and not is_ready) else 0   # المصدر الجاهز بلا حدود فيديو
    if a.fade is None: a.fade = 5 if a.kind == 'gift' else 0
    if a.loop_blend is None: a.loop_blend = 8 if a.kind == 'frame' else 0
    if a.target_mb is None: a.target_mb = 5.5 if a.kind == 'gift' else 3.5
    if a.fps is None:
        a.fps = 20
        if a.input.lower().endswith('.svga'):
            try:
                t0 = parse(zlib.decompress(open(a.input, 'rb').read()))
                pf0 = {f: v for f, w, v in parse([v for f, w, v in t0 if f == 2][0])}
                a.fps = int(pf0.get(3, 20)) or 20
            except Exception:
                pass
    frames = load_frames(a.input, vw, vh, sw, sh, a.fps, a.max_frames)
    sw, sh = frames[0].size                      # الدقة الفعلية (لا نتجاوز دقة المصدر الجاهز)
    print(f'إطارات المصدر: {len(frames)} بدقة {sw}x{sh}')
    if a.sr and is_ready:
        print('دقة فائقة ×2 ...')
        frames = [sr_upscale(f) for f in frames]
        base_w = KINDS[a.kind][2]
        sw = min(frames[0].size[0], int(base_w * a.store_scale) // 2 * 2)
        sh = int(round(sw * frames[0].size[1] / frames[0].size[0])) // 2 * 2
        print(f'بعد الدقة الفائقة: {frames[0].size[0]}x{frames[0].size[1]} (تخزين حتى {sw}x{sh})')

    key = a.key
    bg = None
    if key == 'auto' or key not in ('none', 'black'):
        bg = np.array(detect_bg(frames)) if key == 'auto' else np.array(parse_color(key), np.float32) / 255.0
        if key == 'auto':
            key = 'black' if bg.max() < 0.14 else 'color'
            print(f'اكتُشفت الخلفية: rgb={tuple(int(x * 255) for x in bg)} → {"مفتاح أسود" if key == "black" else "مفتاح لوني"}')
        else:
            meas = np.array(detect_bg(frames))
            if np.linalg.norm(meas - bg) < 0.35:
                bg = meas
                print(f'لون الخلفية المقاس: {tuple(int(x * 255) for x in bg)}')
    # مصدر مفتّح مسبقاً (svga/صور بشفافية) مع مفتاح أسود: نعيده فوق الأسود لاستعادة الصورة الأصلية ثم نفتّحه من جديد
    if key == 'black' and is_ready and min(np.asarray(f)[..., 3].min() for f in frames[:: max(1, len(frames) // 6)]) < 250:
        print('المصدر مفتّح مسبقاً: إعادته على الأسود ثم تفتيحه من جديد')
        fixed = []
        for f in frames:
            blk = Image.new('RGBA', f.size, (0, 0, 0, 255)); blk.alpha_composite(f); fixed.append(blk)
        frames = fixed
        if a.black_level is None: a.black_level = 0.02
    a.plate = None
    if key == 'black' and not is_ready and not a.no_plate:
        a.plate = estimate_plate(frames, a.plate_cap)
        if a.plate is not None:
            print(f'لوحة الخلفية: متوسط سطوع={int(a.plate.mean() * 255)} (يُطرح من كل إطار لإزالة الضباب)')
    if a.black_level is None: a.black_level = 0.03 if a.plate is not None else 0.07
    arrs = [apply_key(im, key, bg, a) for im in frames]
    del frames
    if is_ready and not a.no_defog:
        pm_ = defog(arrs)
        if pm_ > 0.002: print(f'أُزيل ضباب/ظلال ثابتة (متوسط الكثافة {pm_:.1%})')
    if not a.no_edge_clean:
        cut = clean_edges(arrs)
        if any(cut.values()):
            print('حُذف خط حافة ثابت (بكسل): ' + ' ، '.join(f'{k}={v}' for k, v in cut.items() if v))

    hole_d = 0
    if a.kind == 'frame' and (not a.no_auto_hole or a.hole > 0):
        ds = []
        for i, r in enumerate(arrs):
            arrs[i], d = open_center_hole(r, a.hole)
            ds.append(d)
        hole_d = float(np.median(ds)) if ds else 0
        if hole_d: print(f'قطر الفتحة المركزية ≈ {hole_d:.0f}px من {sw}  ({hole_d / sw:.0%})')

    if a.loop_blend > 0:
        arrs = loop_blend(arrs, a.loop_blend)
    n = len(arrs)
    check_keyed(arrs, key)

    # خطة الحجم: نجرّب بالترتيب (1) خفض fps قليلاً (2) خفض الألوان (3) تصغير طفيف للدقة، ونتوقف عند أول خطة تدخل تحت الحد.
    # هذا الترتيب أقل ضرراً بصرياً من البدء بتصغير الدقة.
    crop = not a.no_crop
    Q = a.quality
    ladder = [(1.0, 1.0, a.colors, Q), (1.0, 1.0, min(a.colors, 192), Q - 4),
              (0.75, 1.0, min(a.colors, 192), Q - 4), (0.75, 0.92, 160, Q - 6),
              (0.75, 0.85, 144, Q - 8), (0.6, 0.85, 128, Q - 10),
              (0.6, 0.75, 112, Q - 12), (0.6, 0.65, 96, Q - 16), (0.5, 0.55, 80, Q - 20)]
    if a.min_fps:   # حدّ أدنى للـ fps: لا ننزل تحته، ونكمل بقية الخطوات (ألوان/دقة)
        ladder = [(min(1.0, max(r, a.min_fps / a.fps)), sc, c, q) for r, sc, c, q in ladder]
    plans = {}
    def plan(ratio):
        if ratio not in plans:
            tl = arrs if ratio == 1.0 else [arrs[min(n - 1, int(round(j / ratio)))] for j in range(max(8, int(n * ratio)))]
            keep, owner_t = dedup_spans(tl, a.dedup)
            kmap = {f: i for i, f in enumerate(keep)}
            plans[ratio] = (tl, keep, [kmap[o] for o in owner_t], [tl[f] for f in keep])
        return plans[ratio]
    chosen = ladder[-1]
    for ratio, sc, col, ql in ladder:
        tl, keep, owner, uarrs = plan(ratio)
        smp, _ = encode_all(uarrs, sc, sw, sh, col, a.dither, ql, crop, sample=max(1, len(uarrs) // 12))
        est = sum(len(v[0]) for v in smp.values()) / len(smp) * len(uarrs) / 1048576 * 1.03
        if est <= a.target_mb:
            chosen = (ratio, sc, col, ql); break
    ratio, sc, col, ql = chosen
    tl, keep, owner, uarrs = plan(ratio)
    n = len(tl)
    out_fps = max(1, int(round(a.fps * ratio)))
    if len(keep) < n: print(f'دمج الإطارات المتشابهة: {n} → {len(keep)} صورة فريدة')
    encs, (ew, eh) = encode_all(uarrs, sc, sw, sh, col, a.dither, ql, crop)
    pngs = [encs[i][0] for i in range(len(uarrs))]
    layouts = []
    for i in range(len(uarrs)):
        x, y, cw, ch = encs[i][1]
        layouts.append((x * vw / ew, y * vh / eh, cw * vw / ew, ch * vh / eh))
    print(f'التخزين: {ew}x{eh} ، ألوان≤{col} ، جودة={ql} ، fps={out_fps}')
    a.fps = out_fps

    alphas = [fade_alpha(i, n, a.fade) for i in range(n)]
    audio = {'blobs': SRC_INFO['audio_blobs'], 'entries': SRC_INFO['audio_entries']} if SRC_INFO['audio_entries'] else None
    data = build_svga(pngs, layouts, owner, vw, vh, a.fps, alphas, audio)
    if audio: print(f'الصوت: أُعيد تضمين {len(audio["blobs"])} ملف صوت')
    verify(data, n, len(pngs), vw, vh, a.fps)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    open(a.output, 'wb').write(data)
    # معاينة من الإطارات المرمّزة فعلياً
    pick = [owner[int(i * (n - 1) / 7)] for i in range(8)] if n >= 8 else owner
    fulls = []
    for u in pick:
        full = Image.new('RGBA', (ew, eh), (0, 0, 0, 0))
        x, y, cw, ch = encs[u][1]
        full.paste(Image.open(io.BytesIO(pngs[u])).convert('RGBA'), (x, y))
        fulls.append(full)
    preview(fulls, a.kind, hole_d, ew, a.output + '.preview.png')
    mb = len(data) / 1048576
    print(f'تم: {a.output}  إطارات={n}  صور فريدة={len(pngs)}  fps={a.fps}  لوحة={vw}x{vh}  الحجم={mb:.2f}MB')
    if mb > 10: print('تحذير: الحجم أكبر من 10MB؛ قلّل --max-frames أو --fps أو --target-mb')
    if n < 8: print('تحذير: عدد الإطارات قليل جداً')

if __name__ == '__main__':
    main()
