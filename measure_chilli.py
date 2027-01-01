"""Measure one fruit on a rectified (top-view) board image and log the error.

Install: pip install opencv-python numpy scikit-image
"""
import argparse, csv, heapq, os, sys
import cv2
import numpy as np
from skimage.morphology import skeletonize


print("measure_fruit.py: version 7 (1 Jan)")   # shows which file is being used


def full_outline(img, mask):
    """Tomatoes: grow the rough outline out to the true edge, including the shaded rim."""
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    g = np.full(mask.shape, cv2.GC_BGD, np.uint8)
    g[cv2.dilate(mask, k(51)) > 0] = cv2.GC_PR_BGD
    g[mask > 0] = cv2.GC_PR_FGD
    g[cv2.erode(mask, k(41)) > 0] = cv2.GC_FGD
    cv2.setRNGSeed(0)                     # same photo, same result
    cv2.grabCut(img, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    out = np.isin(g, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8) * 255
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k(41))
    c = max(cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, [c], -1, 255, -1)
    # trim spurs that stick out beyond a slightly enlarged ellipse
    (cx, cy), (w, h), angle = cv2.fitEllipse(c)
    limit = np.zeros_like(out)
    cv2.ellipse(limit, ((cx, cy), (w * 1.04, h * 1.04), angle), 255, -1)
    return filled & limit


VERSION = 7


def remove_stalk(img, mask):
    """Cut off a long thin stalk. A stalk is a part that is not red, is narrower than
    7.75 mm and is longer than 1 cm. The green cap is wider, so it stays."""
    b, g, r = (c.astype(int) for c in cv2.split(cv2.medianBlur(img, 5)))
    red = ((mask > 0) & (r - g > 25) & (r > 2 * g)).astype(np.uint8) * 255
    if cv2.countNonZero(red) < 0.5 * cv2.countNonZero(mask):
        return mask                       # not a red chilli: leave the outline alone
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    thin = cv2.subtract(mask, cv2.morphologyEx(mask, cv2.MORPH_OPEN, disc))
    n, labels = cv2.connectedComponents(thin)
    out = mask.copy()
    for i in range(1, n):
        part = labels == i
        long_enough = max(cv2.minAreaRect(np.argwhere(part).astype(np.float32))[1]) > 40
        if long_enough and (red[part] > 0).mean() < 0.5:     # the thin red tip stays
            out[part] = 0
    return out


def segment(img, thresh, find_cap=True):
    """Fruit is colourful, the board is grey: threshold on colour strength."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)
    a, b = lab[..., 1], lab[..., 2]
    chroma = np.hypot(a - np.median(a), b - np.median(b))  # removes colour cast
    core = chroma > thresh
    # The green cap is very dark, so also use saturation (colour relative to brightness)
    bgr = cv2.medianBlur(img, 5).astype(float)
    top, low = bgr.max(axis=2), bgr.min(axis=2)
    sat = (top - low) / np.maximum(top, 1)
    near = cv2.dilate(core.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    cap = near & (sat > 0.45) & (top - low > 18)    # dark squares are not this colourful
    b_, g_, r_ = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    wide = cv2.dilate(core.astype(np.uint8), np.ones((101, 101), np.uint8)) > 0
    green = wide & (g_ >= r_) & (g_ - b_ > 7) & (sat > 0.3)    # dark green cap
    not_blue = b_ < np.maximum(g_, r_)        # dark squares can look navy blue
    mask = (core | ((cap | green) & not_blue & find_cap)).astype(np.uint8) * 255
    if find_cap:
        # In warm light the black squares look maroon. They are dull and more blue than
        # green; chilli skin is strongly coloured and the cap is more green than blue.
        maroon = (sat < 0.6) & (b_ >= g_ - 3) & (top < 130)
        mask[maroon] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    # keep only shapes that contain some strongly coloured fruit
    n, labels = cv2.connectedComponents(mask)
    keep = [i for i in range(1, n) if (core & (labels == i)).sum() > 500]
    if not keep:
        raise SystemExit("No fruit found. Try a lower --thresh.")
    mask = np.isin(labels, keep).astype(np.uint8) * 255
    if not find_cap:                      # tomato
        mask = full_outline(img, mask)
    else:
        mask = remove_stalk(img, mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise SystemExit("No fruit found. Try a lower --thresh.")
    best = max(cnts, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [best], -1, 255, -1)
    return clean, best


def farthest(start, pts):
    """Longest shortest-path along skeleton pixels from start."""
    dist, prev, heap, end = {start: 0.0}, {}, [(0.0, start)], start
    while heap:
        d, p = heapq.heappop(heap)
        if d > dist[p]:
            continue
        if d > dist[end]:
            end = p
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (p[0] + dy, p[1] + dx)
                nd = d + np.hypot(dy, dx)
                if q in pts and nd < dist.get(q, 1e18):
                    dist[q], prev[q] = nd, p
                    heapq.heappush(heap, (nd, q))
    path = [end]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return end, path


def measure(mask, contour, kind):
    """Return (length_px, width_px)."""
    if kind == "tomato":
        w, h = cv2.minAreaRect(contour)[1]
        return max(w, h), min(w, h)
    # chili: length along the curved centreline, width = widest inscribed circle
    padded = np.pad(mask, 1)
    radius = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    pts = set(map(tuple, np.argwhere(skeletonize(padded > 0))))
    a, _ = farthest(next(iter(pts)), pts)
    b, path = farthest(a, pts)
    line = cv2.approxPolyDP(np.array(path, np.int32), 2, False)  # remove pixel zig-zag
    return cv2.arcLength(line, False) + radius[a] + radius[b], 2 * radius.max() - 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--px-per-cm", type=float, required=True, help="pixels per cm in the rectified image")
    p.add_argument("--id", required=True)
    p.add_argument("--type", choices=["chili", "tomato"], required=True)
    p.add_argument("--length", type=float, required=True, help="manual length, cm")
    p.add_argument("--width", type=float, required=True, help="manual max width, cm")
    p.add_argument("--height", type=float, required=True, help="fruit height above board, cm")
    p.add_argument("--note", default="", help="angle, distance, position, occlusion")
    p.add_argument("--thresh", type=float, default=25)
    p.add_argument("--csv", default="results.csv")
    # The Run button uses these values for C01. Edit them for the next fruit.
    c01 = ["IMG_E1010_rectified.png", "--px-per-cm", "40", "--id", "C01", "--type", "chili",
           "--length", "15", "--width", "2", "--height", "1.5", "--note", "camera 37.5cm"]
    args = p.parse_args(sys.argv[1:] or c01)

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")
    mask, contour = segment(img, args.thresh, args.type == "chili")
    length, width = (v / args.px_per_cm for v in measure(mask, contour, args.type))

    overlay = img.copy()
    cv2.drawContours(overlay, [contour], -1, (255, 0, 255), 3)
    check = os.path.splitext(args.image)[0] + "_check.png"
    cv2.imwrite(check, overlay)

    row = {"id": args.id, "type": args.type, "image": args.image,
           "est_length": round(float(length), 3), "manual_length": args.length,
           "err_length": round(float(length) - args.length, 3),
           "est_width": round(float(width), 3), "manual_width": args.width,
           "err_width": round(float(width) - args.width, 3),
           "height": args.height, "note": args.note}
    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)
    print("Check the outline in", check)


if __name__ == "__main__":
    main()
