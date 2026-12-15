import cv2
import numpy as np

# Pixel thresholds use a 640 px long edge.
TRACK_EDGE = 640
MAX_POINTS = 256
FB_MAX = 0.8              # forward-backward error limit (px @640)
NCC_MIN = 0.8             # patch similarity to the reference template
PERSISTENCE = 0.75        # minimum fraction of frames as a RANSAC inlier
MIN_PERSISTENT = 50       # fewer persistent tracks -> ORB fallback
RANSAC_PX = 1.0           # RANSAC inlier threshold (px @640)
HOMOGRAPHY_GAIN = 0.8     # homography must be >= 20% better on held-out points


def project(M, points):
    q = np.c_[points, np.ones(len(points))] @ M.T
    return q[:, :2] / q[:, 2:]


def similarity_lsq(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    # Complex multiplication fits scale and rotation together.
    za = (src - ms) @ [1, 1j]
    zb = (dst - md) @ [1, 1j]
    s = (np.conj(za) @ zb) / (np.conj(za) @ za)
    M = np.array([[s.real, -s.imag, 0], [s.imag, s.real, 0], [0, 0, 1]])
    M[:2, 2] = md - M[:2, :2] @ ms
    return M


def plausible(M):
    return M is not None and np.isfinite(M).all() and 0.4 < abs(np.linalg.det(M[:2, :2])) < 2.5


def cross_validate_family(pairs):
    err_s, err_h = [], []
    for src, dst, idx in pairs:
        idx = idx[np.lexsort((dst[idx, 0], dst[idx, 1]))]       # row-major spatial order
        halves = idx[::2], idx[1::2]
        es, eh = [], []
        for train, test in (halves, halves[::-1]):
            S = similarity_lsq(src[train], dst[train])
            H, _ = cv2.findHomography(src[train], dst[train], 0)  # plain least squares (DLT)
            es.append(np.median(np.linalg.norm(project(S, src[test]) - dst[test], axis=1)))
            eh.append(np.median(np.linalg.norm(project(H, src[test]) - dst[test], axis=1)))
        err_s.append(np.mean(es)); err_h.append(np.mean(eh))
    if not err_s:
        return None, float('nan'), float('nan')
    s, h = float(np.median(err_s)), float(np.median(err_h))
    return ('homography' if h <= HOMOGRAPHY_GAIN * s else 'similarity'), s, h


def to_small_gray(frame, scale):
    return cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def detect_corners(gray):
    h, w = gray.shape
    mask = np.zeros_like(gray); mask[9:-9, 9:-9] = 255
    found = cv2.goodFeaturesToTrack(gray, 2000, .005, 5, mask=mask)
    if found is None:
        return np.zeros((0, 2), np.float32)
    pts = found[:, 0]
    cells = np.minimum((pts / [w, h] * [8, 6]).astype(int), [7, 5])
    buckets = [list(np.flatnonzero((cells == [x, y]).all(1))) for y in range(6) for x in range(8)]
    order = []
    while any(buckets) and len(order) < MAX_POINTS:
        for b in buckets:              # one point from each cell per round
            if b and len(order) < MAX_POINTS:
                order.append(b.pop(0))
    pts = pts[order].copy()
    cv2.cornerSubPix(gray, pts, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    return pts


def patch(img, p, half):
    x, y = p
    h, w = img.shape[:2]
    if not (half <= x < w - half - 1 and half <= y < h - half - 1):
        return None
    return cv2.getRectSubPix(img, (2 * half + 1,) * 2, (float(x), float(y))).astype(float)


def ncc(a, b):
    if a is None or b is None:
        return -1.
    a, b = a - a.mean(), b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / d) if d > 1e-8 else -1.


def track(gray, scale):
    """Return full-resolution pixel coordinates and a visibility mask for each track."""
    r, unit = len(gray) // 2, max(gray[0].shape) / TRACK_EDGE
    src = detect_corners(gray[r])
    pts = np.float32(src).reshape(-1, 1, 2)
    xy = np.full((len(gray), len(pts), 2), np.nan)
    vis = np.zeros(xy.shape[:2], bool)
    if len(pts) == 0:
        return xy, vis
    xy[r], vis[r] = src, True
    half = max(4, round(7 * unit))
    templates = [patch(gray[r], p, half) for p in src]
    lk = dict(winSize=(max(15, round(25 * unit) | 1),) * 2, maxLevel=3, minEigThreshold=1e-5,
              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    for step in (-1, 1):
        prev, last, alive = gray[r], pts.copy(), np.ones(len(pts), bool)
        for t in range(r + step, len(gray) if step > 0 else -1, step):
            tgt = gray[t]
            for origin, init in ((gray[r], pts), (prev, last)):        # direct, then chained
                fwd, ok, _ = cv2.calcOpticalFlowPyrLK(origin, tgt, init, None, **lk)
                back, ok_b, _ = cv2.calcOpticalFlowPyrLK(tgt, origin, fwd, None, **lk)
                fb = np.linalg.norm(back[:, 0] - init[:, 0], axis=1)
                good = alive & ok[:, 0].astype(bool) & ok_b[:, 0].astype(bool)
                for j in np.flatnonzero(good & ~vis[t] & (fb <= FB_MAX * unit)):
                    if ncc(templates[j], patch(tgt, fwd[j, 0], half)) >= NCC_MIN:
                        xy[t, j], vis[t, j] = fwd[j, 0], True
            alive = vis[t].copy()                           # a lost point stays lost
            last = pts.copy(); last[alive, 0] = np.float32(xy[t, alive])
            prev = tgt
    return xy / scale, vis


def track_frames(frames):
    scale = TRACK_EDGE / max(frames[0].shape[:2])
    xy, vis = track([to_small_gray(f, scale) for f in frames], scale)
    return xy, vis, scale


def persistent_tracks(xy, vis, scale):
    r = len(xy) // 2
    ids = np.flatnonzero(vis.all(0))                       # complete tracks only
    if len(ids) < 4:
        return ids
    inlier = np.zeros(vis.shape, bool)
    for t in range(len(xy)):
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(xy[r, ids], xy[t, ids], cv2.RANSAC, RANSAC_PX / scale,
                                     maxIters=3000, confidence=.999)
        if H is not None:
            inlier[t, ids[mask.ravel() != 0]] = True
    return ids[inlier[:, ids].mean(0) >= PERSISTENCE]


def ransac_fit(src, dst, scale, family):
    cv2.setRNGSeed(0)
    if family == 'homography':
        M, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX / scale, maxIters=3000, confidence=.999)
    else:
        A, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX / scale,
                                              maxIters=3000, confidence=.999)
        M = None if A is None else np.vstack([A, [0, 0, 1]])
    return (None, None) if M is None else (M, mask.ravel().astype(bool))


def choose_family(xy, ids, scale):
    r = len(xy) // 2
    pairs = []
    for t in range(len(xy)):
        if t == r:
            continue
        M, keep = ransac_fit(xy[t, ids], xy[r, ids], scale, 'homography')
        if M is not None and keep.sum() >= 24:
            pairs.append((xy[t, ids], xy[r, ids], np.flatnonzero(keep)))
    family, s, h = cross_validate_family(pairs)
    return family or 'similarity', s, h


def fit_cameras(xy, ids, scale, family):
    r = len(xy) // 2
    out = []
    for t in range(len(xy)):
        if t == r:
            out.append(np.eye(3)); continue
        src, dst = xy[t, ids], xy[r, ids]
        M, keep = ransac_fit(src, dst, scale, family)
        if M is None or keep.sum() < 12:
            out.append(None); continue
        M = (cv2.findHomography(src[keep], dst[keep], 0)[0] if family == 'homography'
             else similarity_lsq(src[keep], dst[keep]))
        out.append(M if plausible(M) else None)
    return out


def align(frames, min_tracks=MIN_PERSISTENT):
    """Map each frame to the middle one for a virtual tripod (Grundmann et al., 2011)."""
    xy, vis, scale = track_frames(frames)
    ids = persistent_tracks(xy, vis, scale)
    info = dict(persistent_tracks=int(len(ids)))
    if len(ids) < min_tracks:
        matrices, family = orb_align(frames)
        return matrices, dict(info, family=family, route='orb')
    family, err_s, err_h = choose_family(xy, ids, scale)
    info.update(family=family, cv_error_similarity=err_s, cv_error_homography=err_h)
    cameras = fit_cameras(xy, ids, scale, family)
    if all(m is not None for m in cameras):
        return [np.asarray(m, np.float64) for m in cameras], dict(info, route='tracks')
    orb, _ = orb_align(frames, family)
    return [orb[t] if m is None else np.asarray(m, np.float64) for t, m in enumerate(cameras)], dict(info, route='tracks+orb')


def warp_to_reference(frame, M):
    h, w = frame.shape[:2]
    return cv2.warpPerspective(frame, M, (w, h))


# ORB fallback for clips with too few persistent tracks.
def fit_similarity_3px(src, dst):
    A, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                             maxIters=3000, confidence=0.995, refineIters=10)
    return (np.vstack([A, [0, 0, 1]]) if A is not None else None), inliers


def fit_homography_3px(src, dst):
    return cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=3000, confidence=0.995)


def orb_matches(a, b):
    (kp_a, de_a), (kp_b, de_b) = a, b
    if de_a is None or de_b is None or len(de_a) < 12 or len(de_b) < 12:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(de_a, de_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
    if len(good) < 12:
        return None
    return (np.float32([kp_a[m.queryIdx].pt for m in good]),
            np.float32([kp_b[m.trainIdx].pt for m in good]))


def orb_align(frames, family=None):
    orb = cv2.ORB_create(nfeatures=3500, scaleFactor=1.2, nlevels=8, fastThreshold=12)
    features = [orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None) for f in frames]
    r = len(frames) // 2
    matches = [None if t == r else orb_matches(features[t], features[r]) for t in range(len(frames))]
    if family is None:
        pairs = []
        for m in matches:
            if m is None or len(m[0]) < 24:
                continue
            src, dst = m[0].astype(np.float64), m[1].astype(np.float64)
            H, inliers = fit_homography_3px(src, dst)
            if H is not None and inliers.sum() >= 24:
                pairs.append((src, dst, np.flatnonzero(inliers.ravel())))
        family = cross_validate_family(pairs)[0] or 'similarity'
    fit = fit_homography_3px if family == 'homography' else fit_similarity_3px
    matrices = [np.eye(3) for _ in frames]
    for order in (range(r + 1, len(frames)), range(r - 1, -1, -1)):   # outward from the reference
        for t in order:
            M, inliers = fit(*matches[t]) if matches[t] is not None else (None, None)
            if M is None or inliers is None or inliers.sum() < 12 or not plausible(M):
                M = matrices[t - 1 if t > r else t + 1].copy()          # keep the neighbour's camera
            matrices[t] = M
    return [np.asarray(m, np.float64) for m in matrices], family
