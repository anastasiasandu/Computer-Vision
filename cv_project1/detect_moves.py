import cv2
import numpy as np
import os
from glob import glob
from itertools import groupby

ALIGN_DIR = '/Users/anastasias/cv_project1/aligned_test_for_submission'
SHAPE_DIR = '/Users/anastasias/cv_project1/Sandu_Anastasia_407/shapes'
OUT_DIR = 'preds'
os.makedirs(OUT_DIR, exist_ok=True)

BLACK_RATIO_TH = 0.20
COLOR_MIN_PIX = 20
WHITE_MIN_PIX = 20

shape2num = {
    'circle': 1, 'clover': 2, 'diamond': 3,
    'square': 4, 'four_point_star': 5, 'eight_point_star': 6
}
color2let = {
    'red': 'R', 'orange': 'O', 'yellow': 'Y',
    'green': 'G', 'blue': 'B', 'white': 'W'
}

BONUS1 = {
    (1, 4), (1, 13), (4, 1), (4, 16),
    (13, 1), (13, 16), (16, 4), (16, 13),
    (8, 8), (9, 9)
}
BONUS2 = {(8, 9), (9, 8)}


def has_block(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    dark = int((gray < 50).sum())
    return dark >= BLACK_RATIO_TH * gray.size


def detect_color(patch):
    h, s, v = cv2.split(cv2.cvtColor(
        patch[patch.shape[0]//5:-patch.shape[0]//5,
              patch.shape[1]//5:-patch.shape[1]//5],
        cv2.COLOR_BGR2HSV))
    mask = (s > 100) & (v > 100)
    if mask.sum() >= COLOR_MIN_PIX:
        peak = np.bincount(h[mask], minlength=180).argmax()
        if peak < 5 or peak >= 170:
            return 'red'
        if peak < 15:
            return 'orange'
        if peak < 35:
            return 'yellow'
        if peak < 85:
            return 'green'
        return 'blue'
    mask_w = (v > 200) & (s < 60)
    return 'white' if mask_w.sum() >= WHITE_MIN_PIX else None


def compute_score(occupied, new_positions):
    def segments(xs):
        segs, cur = [], [xs[0]]
        for x in xs[1:]:
            if x == cur[-1] + 1:
                cur.append(x)
            else:
                segs.append(cur)
                cur = [x]
        segs.append(cur)
        return segs

    lines = set()
    for r, c in new_positions:
        cols = sorted(x for (rr, x) in occupied if rr == r)
        for seg in segments(cols):
            if len(seg) >= 2 and c in seg:
                lines.add(frozenset((r, x) for x in seg))
                break
        rows = sorted(y for (y, cc) in occupied if cc == c)
        for seg in segments(rows):
            if len(seg) >= 2 and r in seg:
                lines.add(frozenset((y, c) for y in seg))
                break

    score = 0
    for seg in lines:
        L = len(seg)
        score += L + (6 if L == 6 else 0)

    for r, c in new_positions:
        cell = (r + 1, c + 1)
        if cell in BONUS1:
            score += 1
        if cell in BONUS2:
            score += 2

    return score


# load grayscale templates by color
templates = {}
for path in glob(os.path.join(SHAPE_DIR, '*.jpg')):
    name = os.path.splitext(os.path.basename(path))[0]
    if '_' not in name:
        continue
    col, raw = name.split('_', 1)
    shape = raw.lower().replace(' copy', '').replace(' ', '_').replace('-', '_')
    gray = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
    templates.setdefault(col, []).append((shape, gray))


def get_grid(path):
    img = cv2.imread(path)
    H, W = img.shape[:2]
    ch, cw = H / 16, W / 16
    grid = [[None] * 16 for _ in range(16)]
    for i in range(16):
        for j in range(16):
            y0, x0 = int(i*ch), int(j*cw)
            patch = img[y0:int((i+1)*ch), x0:int((j+1)*cw)]
            if not has_block(patch):
                continue
            col = detect_color(patch)
            if col not in templates:
                continue
            gp = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            best, best_shape = -1, None
            for shape, tpl in templates[col]:
                th, tw = tpl.shape
                if gp.shape[0] < th or gp.shape[1] < tw:
                    continue
                _, mx, _, _ = cv2.minMaxLoc(cv2.matchTemplate(
                    gp, tpl, cv2.TM_CCOEFF_NORMED))
                if mx > best:
                    best, best_shape = mx, shape
            if best_shape:
                grid[i][j] = f"{col}_{best_shape}"
    return grid


all_imgs = sorted(glob(os.path.join(ALIGN_DIR, '*.jpg')))
for game, imgs in groupby(all_imgs, key=lambda p: os.path.basename(p).split('_')[0]):
    imgs = list(imgs)
    occupied = set()
    first = get_grid(imgs[0])
    for r in range(16):
        for c in range(16):
            if first[r][c]:
                occupied.add((r, c))

    for path in imgs[1:]:
        grid = get_grid(path)
        new_moves = []
        new_coords = []
        for r in range(16):
            for c in range(16):
                if grid[r][c] and (r, c) not in occupied:
                    occupied.add((r, c))
                    new_coords.append((r, c))
                    col, shp = grid[r][c].split('_', 1)
                    code = f"{shape2num[shp]}{color2let[col]}"
                    new_moves.append((f"{r+1}{chr(ord('A')+c)}", code))
        pts = compute_score(occupied, new_coords)
        out = os.path.join(OUT_DIR, os.path.splitext(os.path.basename(path))[0] + '.txt')
        with open(out, 'w') as f:
            for pos, code in new_moves:
                f.write(f"{pos} {code}\n")
            f.write(str(pts))
