import cv2
import numpy as np
import os
from glob import glob

INPUT_PATTERN = '/Users/anastasias/cv_project1/test/*.jpg'
OUTPUT_DIR = '/Users/anastasias/cv_project1/aligned_test_for_submission'
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOW = np.array([25, 30, 30], np.uint8)
HIGH = np.array([95, 255, 255], np.uint8)
K1 = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
K2 = cv2.getStructuringElement(cv2.MORPH_RECT, (75, 75))
K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
SIZE = 2048

def sort_pts(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)],
                     pts[np.argmin(d)],
                     pts[np.argmax(s)],
                     pts[np.argmax(d)]], np.float32)

for path in glob(INPUT_PATTERN):
    img = cv2.imread(path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, LOW, HIGH)
    m = cv2.dilate(m, K1, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K2, iterations=2)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        continue
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))

    perim = cv2.arcLength(hull, True)
    quad = None
    for e in (0.005, 0.01, 0.02, 0.03):
        a = cv2.approxPolyDP(hull, e * perim, True)
        if len(a) == 4:
            quad = a
            break
    if quad is None:
        rect = cv2.minAreaRect(hull)
        quad = cv2.boxPoints(rect).reshape(-1, 1, 2).astype(np.int32)

    src = sort_pts(quad.reshape(4, 2))
    dst = np.array([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    w = cv2.warpPerspective(img, M, (SIZE, SIZE))

    hsv2 = cv2.cvtColor(w, cv2.COLOR_BGR2HSV)
    m2 = cv2.inRange(hsv2, LOW, HIGH)
    m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, K3, iterations=1)

    ys, xs = np.where(m2)
    if ys.size:
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        board = w[y0:y1+1, x0:x1+1]
    else:
        board = w

    out_path = os.path.join(OUTPUT_DIR, os.path.basename(path))
    cv2.imwrite(out_path, board)
