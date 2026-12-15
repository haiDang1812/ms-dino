"""MS-DINO-SAM inspection station — web deployment of ``python -m msdinosam infer``.

Same forward pass as the CLI (``Pipeline.predict`` on a fitted
``banks/<category>.pt``), behind an HTTP API and a single-page QC dashboard.

Configuration (environment variables):

    MSDS_BANKS    folder of fitted banks, ``<category>.pt``     (default ./banks)
    MSDS_DINO     DINOv3 weights: local folder or HF id          (default HF id)
    MSDS_SAM      SAM weights: local folder or HF id             (default HF id)
    MSDS_DATA     dataset root, for the sample gallery           (optional)
    MSDS_DEVICE   torch device                                   (default cuda:0)
    MSDS_CACHE    fitted categories kept on the GPU at once      (default 2)
    MSDS_MOCK=1   no torch / weights: synthetic maps, for UI work
    MSDS_TRITON   host:port of a Triton gRPC endpoint; when set, inference is
                  sent to the Triton ensemble and no model is loaded here
    MSDS_TRITON_MODEL  model name on Triton                     (default ms_dino_sam_ensemble)

Run:  uvicorn webapp.server:app --host 127.0.0.1 --port 20100
"""
import base64
import io
import os
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
BANKS = Path(os.environ.get('MSDS_BANKS', './banks')).resolve()
DATA = Path(os.environ['MSDS_DATA']).resolve() if os.environ.get('MSDS_DATA') else None
DINO = os.environ.get('MSDS_DINO')
SAM = os.environ.get('MSDS_SAM')
DEVICE = os.environ.get('MSDS_DEVICE', 'cuda:0')
CACHE = max(1, int(os.environ.get('MSDS_CACHE', '2')))
MOCK = os.environ.get('MSDS_MOCK') == '1'
TRITON = os.environ.get('MSDS_TRITON')
TRITON_MODEL = os.environ.get('MSDS_TRITON_MODEL', 'ms_dino_sam_ensemble')

IMG_EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
VIEW_MAX = 1600          # long side of images sent back to the browser


# ---------------------------------------------------------------- engine
class Engine:
    """Owns the encoder + SAM and a small LRU of fitted categories.

    One GPU, so every forward pass goes through ``self.lock``.
    """

    def __init__(self):
        self.state = 'idle'          # idle | loading | ready | error
        self.error = None
        self.pipe = None
        self.models = OrderedDict()
        self.lock = threading.Lock()
        self.info = {}

    def start(self):
        self.state = 'loading'
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        t0 = time.time()
        try:
            if TRITON:
                import tritonclient.grpc as grpcclient
                self.client = grpcclient.InferenceServerClient(TRITON, channel_args=[
                    ('grpc.max_send_message_length', -1), ('grpc.max_receive_message_length', -1)])
                if not self.client.is_model_ready(TRITON_MODEL):
                    raise RuntimeError(f'{TRITON_MODEL} is not ready on {TRITON}')
                self.info = {'device': 'triton', 'gpu': f'Triton server {TRITON}',
                             'backbone': TRITON_MODEL, 'sam': 'on the server'}
            elif MOCK:
                time.sleep(1.0)
                self.info = {'device': 'mock', 'gpu': 'synthetic maps (MSDS_MOCK=1)',
                             'backbone': 'mock', 'sam': 'mock'}
            else:
                import torch
                from msdinosam import config
                from msdinosam.pipeline import Pipeline
                if DINO:
                    # Keep the alias, so bank provenance still reads v3_large.
                    config.HF_ALIASES[config.DEFAULT_MODEL] = DINO
                self.pipe = Pipeline(device=DEVICE, sam=SAM, load_sam_model=True)
                gpu = (torch.cuda.get_device_name(DEVICE)
                       if DEVICE.startswith('cuda') else DEVICE)
                self.info = {'device': DEVICE, 'gpu': gpu,
                             'backbone': config.HF_ALIASES[config.DEFAULT_MODEL],
                             'sam': SAM or config.DEFAULT_SAM,
                             'layers': self.pipe.layers,
                             'scales': [list(s) for s in config.SCALES]}
            self.info['load_seconds'] = round(time.time() - t0, 1)
            self.state = 'ready'
        except Exception as exc:                       # surfaced in the UI
            traceback.print_exc()
            self.error = f'{type(exc).__name__}: {exc}'
            self.state = 'error'

    # -- categories
    def categories(self):
        if not BANKS.is_dir():
            return []
        out = []
        for pt in sorted(BANKS.glob('*.pt')):
            meta = {}
            js = pt.with_suffix('.json')
            if js.exists():
                try:
                    import json
                    meta = json.loads(js.read_text())
                except Exception:
                    pass
            out.append({'name': pt.stem, 'size_mb': round(pt.stat().st_size / 2**20, 1),
                        'loaded': pt.stem in self.models,
                        'threshold': meta.get('threshold'),
                        'fitted_at': (meta.get('meta') or {}).get('fitted_at')
                        or meta.get('fitted_at')})
        return out

    def model(self, category):
        if category in self.models:
            self.models.move_to_end(category)
            return self.models[category]
        path = BANKS / f'{category}.pt'
        if not path.exists():
            raise HTTPException(404, f'no bank for "{category}" in {BANKS}')
        if TRITON:
            import json
            js = path.with_suffix('.json')
            meta = json.loads(js.read_text()) if js.exists() else {}
            m = {'threshold': meta.get('threshold'), 'meta': meta.get('meta') or meta}
        elif MOCK:
            m = {'threshold': 3.2, 'meta': {'backbone': 'mock'}}
        else:
            from msdinosam.pipeline import CategoryModel
            m = CategoryModel.load(str(path), DEVICE)
        self.models[category] = m
        while len(self.models) > CACHE:
            self.models.popitem(last=False)
            if not (MOCK or TRITON):
                import torch
                torch.cuda.empty_cache()
        return m

    # -- inference
    def predict(self, pil, category, refine=True):
        if self.state != 'ready':
            raise HTTPException(503, f'model is {self.state}'
                                + (f': {self.error}' if self.error else ''))
        if TRITON:          # Triton queues and schedules requests itself
            model = self.model(category)
            t1 = time.time()
            arr, mask, tau = self._triton(pil, category, refine)
            return arr, mask, tau, model['meta'], 0.0, time.time() - t1
        with self.lock:
            t0 = time.time()
            model = self.model(category)
            t_load = time.time() - t0
            t1 = time.time()
            if MOCK:
                arr, mask, tau, meta = _mock_predict(pil, model['threshold'])
            else:
                arr, mask = self.pipe.predict(pil, model, close=True,
                                              refine=refine, fill=True)
                tau, meta = model.threshold, model.meta
            return arr, mask, tau, meta, t_load, time.time() - t1


    def _triton(self, pil, category, refine):
        import tritonclient.grpc as grpcclient
        image = np.ascontiguousarray(np.asarray(pil.convert('RGB'), np.uint8))
        cat = np.array([category.encode()], dtype=np.object_)
        ref = np.array([refine], dtype=bool)
        inputs = [grpcclient.InferInput('IMAGE', image.shape, 'UINT8'),
                  grpcclient.InferInput('CATEGORY', cat.shape, 'BYTES'),
                  grpcclient.InferInput('REFINE', ref.shape, 'BOOL')]
        for t, x in zip(inputs, (image, cat, ref)):
            t.set_data_from_numpy(x)
        outputs = [grpcclient.InferRequestedOutput(n) for n in ('ANOMALY_MAP', 'MASK', 'THRESHOLD')]
        try:
            res = self.client.infer(TRITON_MODEL, inputs, outputs=outputs, client_timeout=600)
        except Exception as exc:
            raise HTTPException(502, f'Triton: {exc}')
        return (res.as_numpy('ANOMALY_MAP'), res.as_numpy('MASK').astype(bool),
                float(res.as_numpy('THRESHOLD')[0]))


def _mock_predict(pil, tau):
    """Smooth noise plus a blob or two, scaled around ``tau``."""
    w, h = pil.size
    rng = np.random.default_rng(abs(hash(pil.tobytes()[:4096])) % 2**32)
    small = rng.normal(0, 1, (h // 32 + 1, w // 32 + 1))
    arr = np.asarray(Image.fromarray(small.astype(np.float32)).resize((w, h), Image.BICUBIC))
    arr = 1.4 + 0.5 * arr
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(rng.integers(0, 3)):
        cx, cy, r = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h, rng.uniform(0.02, 0.06) * min(w, h)
        arr += 4.0 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
    time.sleep(0.6)
    mask = ndimage.binary_fill_holes(arr > tau)
    return arr.astype(np.float32), mask, tau, {'backbone': 'mock'}


ENGINE = Engine()


# ---------------------------------------------------------------- rendering
# A perceptual "inferno"-like ramp: transparent where normal, hot where not.
_STOPS = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
                   [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]],
                  np.float32)


def _colormap(t):
    x = np.clip(t, 0, 1) * (len(_STOPS) - 1)
    i = np.minimum(x.astype(int), len(_STOPS) - 2)
    f = (x - i)[..., None]
    return _STOPS[i] * (1 - f) + _STOPS[i + 1] * f


def _fit(pil):
    w, h = pil.size
    s = min(1.0, VIEW_MAX / max(w, h))
    return pil if s == 1.0 else pil.resize((round(w * s), round(h * s)), Image.LANCZOS)


def _b64(pil, fmt='JPEG'):
    buf = io.BytesIO()
    if fmt == 'JPEG':
        pil.convert('RGB').save(buf, 'JPEG', quality=88)
    else:
        pil.save(buf, fmt, optimize=True)
    return f'data:image/{fmt.lower()};base64,' + base64.b64encode(buf.getvalue()).decode()


def render(pil, arr, mask, tau, gt=None):
    base = _fit(pil.convert('RGB'))
    size = base.size

    # Display range anchored to the category threshold, so every image of a
    # category is drawn on the same scale. Measured on AD 2 (can, fabric):
    # normal pixels sit at ~0.72 tau median, ~0.85 tau P90; defects peak at
    # ~1.05-1.35 tau. Below 0.8 tau fades out, 1.3 tau and above is white-hot.
    lo, hi = 0.8 * tau, 1.3 * tau
    small = np.asarray(Image.fromarray(arr.astype(np.float32)).resize(size, Image.BILINEAR))
    t = (small - lo) / (hi - lo)
    rgb = _colormap(t)
    alpha = np.clip(t * 1.6, 0, 1) * 235
    heat = Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8), 'RGBA')

    m = Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.NEAREST)
    edge = np.asarray(m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))) > 0
    fill = np.asarray(m) > 0
    over = np.zeros((size[1], size[0], 4), np.uint8)
    over[fill] = (255, 59, 92, 70)
    over[edge] = (255, 59, 92, 255)
    mask_rgba = Image.fromarray(over, 'RGBA')

    out = {'original': _b64(base), 'heatmap': _b64(heat, 'PNG'),
           'mask': _b64(mask_rgba, 'PNG'), 'width': size[0], 'height': size[1]}
    if gt is not None:
        g = gt.convert('L').resize(size, Image.NEAREST)
        e = np.asarray(g.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))) > 0
        go = np.zeros((size[1], size[0], 4), np.uint8)
        go[e] = (56, 220, 160, 255)
        out['gt'] = _b64(Image.fromarray(go, 'RGBA'), 'PNG')
    return out


def regions(mask, arr, scale_xy):
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    objs = ndimage.find_objects(lab)
    areas = ndimage.sum(mask, lab, range(1, n + 1))
    peaks = ndimage.maximum(arr, lab, range(1, n + 1))
    out = []
    for k, sl in enumerate(objs):
        ys, xs = sl
        out.append({'id': k + 1, 'area_px': int(areas[k]),
                    'area_pct': float(areas[k] / mask.size * 100),
                    'peak': float(peaks[k]),
                    'box': [xs.start, ys.start, xs.stop, ys.stop],
                    'box_view': [round(v * s) for v, s in
                                 zip((xs.start, ys.start, xs.stop, ys.stop), scale_xy * 2)]})
    out.sort(key=lambda r: -r['peak'])
    for i, r in enumerate(out):
        r['id'] = i + 1
    return out[:50]


# ---------------------------------------------------------------- samples
def _in_data(p):
    if DATA is None:
        raise HTTPException(404, 'MSDS_DATA is not set')
    p = (DATA / p).resolve()
    if DATA not in p.parents or not p.is_file():
        raise HTTPException(404, 'not found')
    return p


def sample_list(category, limit=60):
    if DATA is None:
        return []
    root = DATA / category
    items = []
    for split, label in (('test_public/bad', 'bad'), ('test_public/good', 'good'),
                         ('validation/good', 'good'), ('test_private', None)):
        d = root / split
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                items.append({'path': str(f.relative_to(DATA)), 'name': f.name,
                              'split': split, 'label': label})
        if len(items) >= limit * 3:
            break
    # Interleave bad/good so the strip shows both.
    bad = [i for i in items if i['label'] == 'bad']
    rest = [i for i in items if i['label'] != 'bad']
    mixed = []
    while (bad or rest) and len(mixed) < limit:
        if bad:
            mixed.append(bad.pop(0))
        if rest and len(mixed) < limit:
            mixed.append(rest.pop(0))
    return mixed


def ground_truth(path):
    """test_public/bad/xxx.png -> test_public/ground_truth/bad/xxx_mask.png"""
    parts = path.parts
    if 'test_public' not in parts or 'bad' not in parts:
        return None
    i = parts.index('test_public')
    cand = Path(*parts[:i + 1]) / 'ground_truth' / 'bad' / (path.stem + '_mask.png')
    return Image.open(cand) if cand.exists() else None


# ---------------------------------------------------------------- app
app = FastAPI(title='MS-DINO-SAM Inspection')


@app.on_event('startup')
def _startup():
    ENGINE.start()


@app.get('/api/status')
def status():
    gpu_mem = None
    if ENGINE.state == 'ready' and not (MOCK or TRITON):
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu_mem = {'used_gb': round((total - free) / 2**30, 2),
                       'total_gb': round(total / 2**30, 2)}
    return {'state': ENGINE.state, 'error': ENGINE.error, 'info': ENGINE.info,
            'gpu_mem': gpu_mem, 'banks_dir': str(BANKS),
            'categories': ENGINE.categories(), 'has_samples': DATA is not None,
            'mock': MOCK}


@app.get('/api/samples')
def samples(category: str):
    return sample_list(category)


@app.get('/api/thumb')
def thumb(path: str):
    p = _in_data(path)
    im = Image.open(p).convert('RGB')
    im.thumbnail((240, 240))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=80)
    return Response(buf.getvalue(), media_type='image/jpeg',
                    headers={'Cache-Control': 'max-age=86400'})


@app.post('/api/inspect')
async def inspect(category: str = Form(...), refine: bool = Form(True),
                  sample: str = Form(None), file: UploadFile = File(None)):
    gt = None
    if file is not None and file.filename:
        try:
            pil = Image.open(io.BytesIO(await file.read()))
            pil.load()
        except Exception:
            raise HTTPException(400, 'could not decode the image')
        name = file.filename
    elif sample:
        p = _in_data(sample)
        pil, name, gt = Image.open(p), p.name, ground_truth(p)
    else:
        raise HTTPException(400, 'send a file or a sample path')

    pil = pil.convert('RGB')
    arr, mask, tau, meta, t_load, t_inf = ENGINE.predict(pil, category, refine)
    view = render(pil, arr, mask, tau, gt)
    sx, sy = view['width'] / pil.size[0], view['height'] / pil.size[1]

    peak = float(arr.max())
    regs = regions(mask, arr, (sx, sy))
    return JSONResponse({
        'name': name, 'category': category,
        'verdict': 'NG' if mask.any() else 'OK',
        'score': peak, 'threshold': float(tau), 'ratio': peak / float(tau),
        'defect_pct': float(mask.mean() * 100), 'defect_px': int(mask.sum()),
        'n_regions': len(regs), 'regions': regs,
        'percentiles': {q: float(v) for q, v in zip((1, 50, 90, 99, 99.9), np.percentile(arr[::4, ::4], (1, 50, 90, 99, 99.9)))},
        'size': list(pil.size), 'refine': refine, 'has_gt': gt is not None,
        'timing': {'bank_load_s': round(t_load, 3), 'inference_s': round(t_inf, 3)},
        'provenance': {k: meta.get(k) for k in
                       ('backbone', 'scales', 'bank_size', 'seed', 'fitted_at')},
        'images': view,
    })


@app.get('/')
def index():
    return FileResponse(ROOT / 'static' / 'index.html')


app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
