import argparse
import os
import json
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np
from scipy import ndimage

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IMG_PATH = os.path.join(BASE_DIR, 'assets', 'portrait.jpg')
OUT_JS = os.path.join(BASE_DIR, 'portrait-data.js')

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d


def poly_mask(w, h, poly):
    m = Image.new('L', (w, h), 0)
    ImageDraw.Draw(m).polygon(poly, fill=255)
    return np.array(m, dtype=float) / 255.0


parser = argparse.ArgumentParser(description='Generate colorful ASCII portrait data JS from a portrait image.')
parser.add_argument('--image', default=DEFAULT_IMG_PATH, help='Path to input portrait image')
parser.add_argument('--preview-dir', default=None, help='Optional directory to save ASCII and mask preview PNGs')
args = parser.parse_args()

if not os.path.isfile(args.image):
    raise FileNotFoundError(f'Input image not found: {args.image}')

# Crop and frame portrait into 1024x576 canvas (bust + flowing hair)
src_im = Image.open(args.image).convert('RGB')
crop = src_im.crop((120, 225, 635, 735))
target_h = 556
scale = target_h / crop.height
target_w = int(round(crop.width * scale))
resized = crop.resize((target_w, target_h), Image.Resampling.LANCZOS)

canvas = Image.new('RGB', (W, H), (0, 0, 0))
ox = (W - target_w) // 2
oy = H - target_h
canvas.paste(resized, (ox, oy))

# Clean outer silhouette mask so background wall/brick never leaks onto #000000 canvas
SILHOUETTE_POLY = [
    (565, 48), (610, 56), (646, 84), (676, 130), (698, 188),
    (715, 250), (730, 315), (735, 385), (726, 440), (702, 466),
    (686, 484), (702, 535), (718, 576),
    (270, 576), (254, 515), (246, 445), (250, 375), (266, 326),
    (300, 300), (332, 284), (356, 240), (386, 194), (408, 168),
    (392, 150), (438, 126), (468, 92), (512, 60)
]

sil = poly_mask(W, H, SILHOUETTE_POLY)
sil_pad = np.pad(sil, ((0, 30), (0, 0)), mode='edge')
sil_soft_pad = ndimage.gaussian_filter(sil_pad, sigma=4.0)
sil_core_pad = ndimage.binary_erosion(sil_pad > 0.5, iterations=9).astype(float)
sil_core_soft_pad = ndimage.gaussian_filter(sil_core_pad, sigma=4.0)
mask_pad = np.clip(0.35 * sil_soft_pad + 0.65 * sil_core_soft_pad, 0.0, 1.0)
mask_pad[sil_soft_pad < 0.05] = 0.0
mask = mask_pad[:H, :]

# Build adaptive 64-color tint palette directly from masked portrait colors
vivid_canvas = ImageEnhance.Color(canvas).enhance(1.16)
rgb_arr = np.array(vivid_canvas, dtype=float)
max_c = np.maximum(rgb_arr.max(axis=2, keepdims=True), 1.0)
tint_arr = np.clip((rgb_arr / max_c) * 255.0, 0, 255).astype(np.uint8)

fg_pixels = tint_arr[mask > 0.5]
side = int(math.sqrt(len(fg_pixels)))
fg_img = Image.fromarray(fg_pixels[:side * side].reshape(side, side, 3), 'RGB')
q_img = fg_img.quantize(colors=62, method=Image.Quantize.MEDIANCUT)
pal_flat = q_img.getpalette()[:62 * 3]
palette = [[int(pal_flat[i * 3]), int(pal_flat[i * 3 + 1]), int(pal_flat[i * 3 + 2])] for i in range(62)]

# Index 62: eyelid/forehead skin tint for natural blinking; Index 63: crisp white eye sclera/catchlight
skin_patch = rgb_arr[155:168, 520:540].mean(axis=(0, 1))
skin_tint = np.clip((skin_patch / max(skin_patch.max(), 1.0)) * 255.0, 0, 255).astype(int).tolist()
SKIN_COLOR_IDX = len(palette)
palette.append(skin_tint)
SCLERA_COLOR_IDX = len(palette)
palette.append([255, 252, 250])
pal_np = np.array(palette[:62], dtype=float)

FACE_POLY = [
    (532, 134), (576, 136), (610, 162), (612, 202), (602, 238),
    (580, 266), (552, 282), (518, 286), (476, 274), (446, 242),
    (440, 205), (452, 174), (488, 150)
]

BODY_POLY = [
    (260, 576), (248, 445), (254, 368), (274, 326), (314, 304),
    (360, 300), (438, 284), (576, 284), (625, 360), (678, 452),
    (718, 576)
]

HAIR_DRAPE_L_POLY = [
    (315, 295), (370, 275), (445, 275), (465, 330), (445, 395),
    (395, 415), (340, 390), (315, 345)
]

HAIR_DRAPE_R_POLY = [
    (525, 280), (630, 275), (715, 330), (718, 425), (655, 515),
    (585, 535), (515, 485), (495, 415), (520, 345)
]

# Eye definitions (almond apertures)
EYE_L = {'cx': 527.5, 'cy': 179.0, 'rx': 19.0, 'ry': 10.5, 'tilt': 0.55}
EYE_R = {'cx': 577.5, 'cy': 214.0, 'rx': 19.5, 'ry': 10.5, 'tilt': 0.56}


def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None


img = canvas.convert('L')
smooth = img.filter(ImageFilter.GaussianBlur(radius=1.3))
detail = img.filter(ImageFilter.GaussianBlur(radius=4.5))
raw_arr = np.array(img, dtype=float) * mask
sm_arr = np.array(smooth, dtype=float) * mask
det_arr = np.array(detail, dtype=float) * mask

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = canvas.copy()
mdraw = ImageDraw.Draw(mask_img)

prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
try:
    font = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', int(720 / ROWS * 1.08))
except Exception:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        m_val = mask[y0:y1, x0:x1].mean()
        if m_val < 0.08:
            continue

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_det = det_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.45 * val_sm + 0.40 * val_raw + 0.15 * val_p90

        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        region = R_HAIR
        extra = {}

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        elif point_in_poly(cx, cy, FACE_POLY):
            region = R_FACE
        elif (point_in_poly(cx, cy, HAIR_DRAPE_L_POLY) or point_in_poly(cx, cy, HAIR_DRAPE_R_POLY)) and val_sm < 125:
            region = R_HAIR
        elif point_in_poly(cx, cy, BODY_POLY):
            region = R_BODY
        else:
            region = R_HAIR

        cell_rgb = rgb_arr[y0:y1, x0:x1].mean(axis=(0, 1))
        is_lip = (region == R_FACE) and (cell_rgb[0] > cell_rgb[1] * 1.45) and (cell_rgb[0] > 95)

        if region == R_HAIR:
            strand_hp = max(0.0, val_raw - val_det) * 2.8
            v = max(0.0, (raw_v - 10.0) * 1.45 + strand_hp)
            v = min(255.0, (v / 255.0) ** 0.78 * 255.0) if v > 0 else 0.0
            threshold = 12.0
        elif region in (R_EYE_L, R_EYE_R):
            v = min(255.0, max(0.0, (raw_v - 24.0) * 1.38))
            threshold = -1.0
        elif region == R_FACE:
            hp = (val_raw - val_det) * 1.65
            norm = max(0.0, min(1.0, (raw_v + hp - 32.0) / 190.0))
            v = (norm ** 1.05) * 255.0
            if is_lip:
                v = min(255.0, v + 52.0)
            threshold = 8.0
        else:
            hp = (val_raw - val_det) * 2.1
            norm = max(0.0, min(1.0, (raw_v + hp - 26.0) / 210.0))
            v = (norm ** 1.12) * 248.0
            threshold = 10.0

        v *= min(1.0, m_val * 1.25)
        if v < threshold:
            continue

        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            w_dist = min(1.0, d_face / 82.0)
            w_vert = min(1.0, max(0.0, (cy - 48.0) / 230.0))
            hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            if cy > 330:
                hw = min(1.0, hw * 1.18)

            if cy < 145 and 430 < cx < 650:
                hz = 0
                hs = int((cx - 430) / 28) % 8
            elif cx <= 520:
                if cy > 285 and cx > 305:
                    hz = 3
                else:
                    hz = 1
                wave_shift = math.sin(cy * 0.014) * 24.0
                hs = int(((cx + wave_shift) - 260) / 30.0) % 10
            else:
                if cy > 275:
                    hz = 4
                else:
                    hz = 2
                wave_shift = math.sin(cy * 0.016 + 1.2) * 20.0
                hs = (10 + int(((cx - 530) + wave_shift) / 26.0)) % 16

            outer_c = max(0, c - 2) if cx < 528 else min(COLS - 1, c + 2)
            ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
            is_edge = 1 if sm_arr[y0:y1, ox0:ox1].mean() < 12.0 and cy > 60 else 0
            extra['edge'] = is_edge

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 1.04 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (56 + v * 0.80)))

        # Quantize cell RGB tint to nearest palette index
        cell_tint = (cell_rgb / max(cell_rgb.max(), 1.0)) * 255.0
        color_idx = int(np.argmin(((pal_np - cell_tint) ** 2).sum(axis=1)))

        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int, color_idx])
        region_counts[region] += 1

        if idx > 0:
            tr, tg, tb = palette[color_idx]
            tint_y = (0.299 * tr + 0.587 * tg + 0.114 * tb) / 255.0
            scale_l = min(1.0, (lum / 255.0) / max(0.55, tint_y ** 0.45))
            col = (int(tr * scale_l), int(tg * scale_l), int(tb * scale_l))
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=col, font=font)

        colors = {
            R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BINDI: (255, 40, 80),
            R_HAND: (230, 110, 255),
            R_BODY: (170, 170, 170),
        }
        col_rgb = colors[region]
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=col_rgb)

if args.preview_dir:
    os.makedirs(args.preview_dir, exist_ok=True)
    prev.save(os.path.join(args.preview_dir, 'ascii_preview_tuned.png'))
    mask_img.save(os.path.join(args.preview_dir, 'mask_preview.png'))

payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'palette': palette,
    'skinColorIdx': SKIN_COLOR_IDX,
    'scleraColorIdx': SCLERA_COLOR_IDX,
    'faceCenter': [528 / W, 212 / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w', encoding='utf-8') as f:
    f.write('// Auto-generated colorful ASCII portrait data (220x92 grid)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('Palette size:', len(palette))
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
