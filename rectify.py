"""Top-view rectification that still works when the fruit hides some corners.

Usage: python rectify.py [photo.jpg]    -> photo_rectified.png at 40 px/cm
With no photo name, photos/IMG_E1010.JPG is used.
"""
import os, sys
import cv2
import numpy as np

SQUARE_CM = 2.57        # measured on your printed sheet
PX_PER_CM = 40.0
COLS, ROWS = 8, 11      # squares
print("rectify.py: version 2 (29 Dec)")   # shows which file is being used


def upright(g):
    """Order a corner grid so columns run left to right and rows top to bottom."""
    across = g[0, -1] - g[0, 0]
    if abs(across[1]) > abs(across[0]):
        g = g.transpose(1, 0, 2)
    if g[0, -1, 0] < g[0, 0, 0]:
        g = g[:, ::-1]
    if g[-1, 0, 1] < g[0, 0, 1]:
        g = g[::-1]
    return g


def homography(board_pts, img_pts):
    return cv2.findHomography(np.float32(board_pts), np.float32(img_pts), cv2.RANSAC, 3.0)[0]


def seeds(gray):
    """Small clear patches of checkerboard anywhere in the photo, as starting points."""
    for scale in (0.35, 0.5, 0.75):
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = small.shape
        areas = [(0, 0, w, h)]
        for fy in (0.0, 0.2, 0.4, 0.6):
            for fx in (0.0, 0.3):
                areas.append((int(w * fx), int(h * fy), int(w * (fx + .7)), int(h * (fy + .4))))
        for x0, y0, x1, y1 in areas:
            for n, m in ((7, 4), (7, 3), (5, 3), (4, 3), (3, 3)):
                ok, c = cv2.findChessboardCorners(
                    small[y0:y1, x0:x1], (n, m),
                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK)
                if ok:
                    yield upright((c.reshape(m, n, 2) + np.float32([x0, y0])) / scale)
                    break


    yield from quads(gray)


def quads(gray):
    """Single clear squares: enough to start from when the fruit and cover hide a lot."""
    pts = cv2.goodFeaturesToTrack(gray, 800, 0.05, 25)
    if pts is None:
        return
    cv2.cornerSubPix(gray, pts, (7, 7), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .001))
    pts = pts.reshape(-1, 2)
    for p in pts:
        d = pts - p
        length = np.hypot(d[:, 0], d[:, 1])
        near = [k for k in np.argsort(length)[1:9]]
        right = [k for k in near if d[k, 0] > 0 and abs(d[k, 1]) < .4 * d[k, 0]]
        down = [k for k in near if d[k, 1] > 0 and abs(d[k, 0]) < .4 * d[k, 1]]
        if not right or not down:
            continue
        u, v = d[right[0]], d[down[0]]
        if not .8 < length[right[0]] / length[down[0]] < 1.25:
            continue
        far = np.linalg.norm(pts - (p + u + v), axis=1)
        if far.min() < 8:
            yield np.float32([[p, p + u], [p + v, pts[far.argmin()]]])


def one_colour(gray, block):
    """The first square of a patch must be plain inside, so the grid step is one square."""
    H = homography([(0, 0), (1, 0), (0, 1), (1, 1)], np.float32(block[:2, :2]).reshape(-1, 2))
    if H is None:
        return False
    inside = np.float32([(x, y) for x in (.2, .5, .8) for y in (.2, .5, .8)])
    xy = cv2.perspectiveTransform(inside[None], H)[0]
    xy = np.clip(xy, 0, [gray.shape[1] - 1, gray.shape[0] - 1]).astype(int)
    return np.ptp(gray[xy[:, 1], xy[:, 0]].astype(float)) < 40


def checker_corners(gray, H, ids):
    """Which of these grid points really are a place where 2 black and 2 white squares meet."""
    ids = np.float32(ids)
    guess = cv2.perspectiveTransform(ids[None], H)[0]
    h, w = gray.shape
    inside = (guess > 15).all(axis=1) & (guess[:, 0] < w - 16) & (guess[:, 1] < h - 16)
    good = np.zeros(len(ids), bool)
    found = guess.copy()
    if not inside.any():
        return good, found
    fine = cv2.cornerSubPix(gray, guess[inside].copy().reshape(-1, 1, 2), (11, 11), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .001)).reshape(-1, 2)
    found[inside] = fine
    good[inside] = np.linalg.norm(fine - guess[inside], axis=1) < 6
    around = np.float32([(-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25)])
    xy = cv2.perspectiveTransform((ids[:, None] + around).reshape(1, -1, 2), H)[0]
    xy = np.clip(xy, 0, [w - 1, h - 1]).astype(int)
    a, b, c, d = gray[xy[:, 1], xy[:, 0]].astype(float).reshape(-1, 4).T
    contrast = np.abs((a + c) - (b + d)) / 2
    good &= (contrast > 50) & (np.abs(a - c) < .4 * contrast) & (np.abs(b - d) < .4 * contrast)
    return good, found


def grow(gray, block):
    """Extend a patch corner by corner over every visible part of the board."""
    rows, cols = block.shape[:2]
    known = {(i, j): block[j, i] for j in range(rows) for i in range(cols)}
    while True:
        ids = np.float32(list(known))
        H = homography(ids, np.float32([known[k] for k in known]))
        if H is None:
            return {}
        near = {(i + di, j + dj) for i, j in known for di in (-2, -1, 0, 1, 2)
                for dj in (-2, -1, 0, 1, 2)} - set(known)
        span = np.ptp(ids, axis=0)
        near = [(i, j) for i, j in near
                if max(i, ids[:, 0].max()) - min(i, ids[:, 0].min()) <= max(span[0], COLS - 2)
                and max(j, ids[:, 1].max()) - min(j, ids[:, 1].min()) <= max(span[1], ROWS - 2)]
        if not near:
            return known
        good, found = checker_corners(gray, H, near)
        if not good.any():
            return known
        for k, ok, p in zip(near, good, found):
            if ok:
                known[k] = p


def find_grid(gray):
    """The largest set of corners that fits one board. Returns {(column, row): point}."""
    best, tries = {}, 0
    for block in seeds(gray):
        if len(best) >= 16:
            tries += 1
        if len(best) >= 40 or tries > 40:
            break
        if not one_colour(gray, block):
            continue
        rows, cols = block.shape[:2]
        ids = [(i, j) for j in range(rows) for i in range(cols)]
        H = homography(ids, block.reshape(-1, 2))
        if H is None or checker_corners(gray, H, ids)[0].mean() < .8:
            continue                    # e.g. the cutting-mat grid
        known = grow(gray, block)
        if known:
            ids = np.int32(list(known))
            span = np.ptp(ids, axis=0)
            if span[0] <= COLS - 2 and span[1] <= ROWS - 2 and len(known) > len(best):
                best = known
    if len(best) < 16:
        raise SystemExit("Board not found: check lighting, focus and how much is covered.")
    return best


def main(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    shrink = 2600 / max(img.shape[:2])      # full iPhone size is slow and not needed
    if shrink < 1:
        img = cv2.resize(img, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    known = find_grid(gray)
    ids = np.float32(list(known))
    H = homography(ids, np.float32([known[k] for k in known]))

    # The visible corners can sit in several places on an 8x11 board. Size is the same
    # for all of them, so take the placing that keeps the green cutting mat out of view.
    lo, hi = ids.min(axis=0).astype(int), ids.max(axis=0).astype(int)
    s = SQUARE_CM * PX_PER_CM
    size = (round(COLS * s), round(ROWS * s))
    options = []
    for ky in range(1 - lo[1], ROWS - 1 - hi[1] + 1):
        for kx in range(1 - lo[0], COLS - 1 - hi[0] + 1):
            move = np.array([[1, 0, kx], [0, 1, ky], [0, 0, 1.0]])
            to_board = np.diag([s, s, 1.0]) @ move @ np.linalg.inv(H)
            out = cv2.warpPerspective(img, to_board, size)
            hsv = cv2.cvtColor(out[::4, ::4], cv2.COLOR_BGR2HSV)
            mat = np.mean((hsv[..., 0] > 55) & (hsv[..., 0] < 100) & (hsv[..., 1] > 120))
            options.append((mat, ky, kx, out))
    clean = [o for o in options if o[0] < 0.01]
    out = max(clean, key=lambda o: o[1:3])[3] if clean else min(options, key=lambda o: o[0])[3]
    name = os.path.splitext(os.path.basename(path))[0] + "_rectified.png"
    cv2.imwrite(name, out)
    print(f"Saved {name} | corners used: {len(known)}/70 | --px-per-cm {PX_PER_CM:g}")


if __name__ == "__main__":
    # The Run button uses this photo. Change the name to process a different one.
    main(sys.argv[1] if len(sys.argv) > 1 else "photos/IMG_E1010.JPG")