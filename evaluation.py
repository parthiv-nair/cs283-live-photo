from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from homography import project, track_frames


def registration_error(matrices, g, truth, valid, warps=None):
    """Measure pixel error in the source frame at valid reference points."""
    e = []
    for t in range(len(matrices)):
        v = valid[t]
        if warps and warps[t] is not None:
            q = warps[t].source_coordinates(g[v])
        else:
            q = project(np.linalg.inv(matrices[t]), g[v])
        e.append(np.linalg.norm(q - truth[t, v], axis=1))
    e = np.concatenate(e)
    return dict(p95_px=float(np.percentile(e, 95)), max_px=float(e.max()))


CALIB = {  # published TUM calibration of the colour camera: (fx, fy, cx, cy), distortion
    'freiburg1': ([517.3, 516.5, 318.6, 255.3], [.2624, -.9531, -.0054, .0026, 1.1633]),
    'freiburg2': ([520.9, 521.0, 325.1, 249.7], [.2312, -.7849, -.0033, -.0001, .9172]),
    'freiburg3': ([535.4, 539.2, 320.1, 247.6], [0, 0, 0, 0, 0]),
}
WINDOW, GRID_STEP = 32, 8                       # frames per window, px between scored points
SPREAD_M, SPREAD_REL, PNP_PX = .02, .03, 1.0
MIN_INLIERS, MIN_FRAC, MAX_MED_PX, MIN_VALID = 30, .5, .6, .3
FLOW_PX = 2.0


def read_table(path):
    return [l.split() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith('#')]


def depth_at(D, p, half=2):
    x, y = int(round(p[0])), int(round(p[1]))
    w = D[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1].astype(float) / 5000
    v = w[w > 0]
    return (float(np.median(v)), float(v.max() - v.min())) if v.size >= 5 else (np.nan, np.nan)


def back_project(D, px, K, dist):
    Z = np.array([depth_at(D, p) for p in px])
    ok = np.isfinite(Z[:, 0]) & (Z[:, 1] < np.maximum(SPREAD_M, SPREAD_REL * Z[:, 0]))
    n = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    return np.c_[n, np.ones(len(n))] * Z[:, :1], ok


def project_3d(X, rvec, tvec, K, dist):
    return cv2.projectPoints(X.astype(np.float64), rvec, tvec, K, dist)[0].reshape(-1, 2)


def mocap_pose(ts, gt):
    j = np.searchsorted(gt[:, 0], ts)
    if j == 0 or j >= len(gt):
        return None
    a, b = gt[j - 1], gt[j]
    w = (ts - a[0]) / (b[0] - a[0])
    T = np.eye(4)
    T[:3, :3] = Slerp([0, 1], Rotation.from_quat([a[4:8], b[4:8]]))([w])[0].as_matrix()
    T[:3, 3] = (1 - w) * a[1:4] + w * b[1:4]
    return T


def tum_truth(root, seq, start):
    folder = Path(root) / f'rgbd_dataset_{seq}'
    rgb = read_table(folder / 'rgb.txt')[start:start + WINDOW]
    drows = read_table(folder / 'depth.txt'); dts = np.array([float(r[0]) for r in drows])
    gt = np.array([[float(v) for v in r] for r in read_table(folder / 'groundtruth.txt')])
    (fx, fy, cx, cy), dist = CALIB[seq.split('_')[0]]
    K, dist = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), np.array(dist, float)
    frames = [cv2.imread(str(folder / r[1]), cv2.IMREAD_COLOR) for r in rgb]
    stamps = [float(r[0]) for r in rgb]
    depth = [cv2.imread(str(folder / drows[int(np.argmin(np.abs(dts - s)))][1]), cv2.IMREAD_UNCHANGED) for s in stamps]
    n, r = len(frames), len(frames) // 2
    h, w = frames[0].shape[:2]

    xy, vis, _ = track_frames(frames)
    Xt, okt = back_project(depth[r], xy[r], K, dist)               # tracks with depth, for PnP
    gy, gx = np.mgrid[GRID_STEP:h - GRID_STEP:GRID_STEP, GRID_STEP:w - GRID_STEP:GRID_STEP]
    g = np.c_[gx.ravel(), gy.ravel()].astype(float)
    Xg, okg = back_project(depth[r], g, K, dist)                    # the scored grid
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    poses = [mocap_pose(s, gt) for s in stamps]

    truth = np.full((n, len(g), 2), np.nan)
    valid = np.zeros((n, len(g)), bool)
    depth_valid = np.zeros((n, len(g)), bool)                       # same without the flow test
    pnp = []
    for t in range(n):
        if t == r:
            rv, tv = np.zeros(3), np.zeros(3)
            pnp.append(dict(inliers=int(okt.sum()), frac=1.0, median_px=0.0))
        else:
            use = np.flatnonzero(okt & vis[t] & vis[r])
            if poses[t] is not None and poses[r] is not None:   # mocap pose as the starting guess
                rel = np.linalg.inv(poses[t]) @ poses[r]
                rv0, tv0 = cv2.Rodrigues(rel[:3, :3])[0].ravel(), rel[:3, 3].copy()
            else:
                rv0, tv0 = np.zeros(3), np.zeros(3)
            ok, rv, tv, inl = cv2.solvePnPRansac(Xt[use], xy[t, use].astype(np.float64), K, dist, rv0.copy(), tv0.copy(),
                                                 useExtrinsicGuess=True, iterationsCount=2000, reprojectionError=PNP_PX,
                                                 confidence=.999, flags=cv2.SOLVEPNP_ITERATIVE)
            inl = np.zeros(0, int) if inl is None else inl.ravel()
            if ok and len(inl) >= 6:
                rv, tv = cv2.solvePnPRefineLM(Xt[use[inl]], xy[t, use[inl]].astype(np.float64), K, dist, rv, tv)
            rv, tv = rv.ravel(), tv.ravel()
            e = (np.linalg.norm(project_3d(Xt[use[inl]], rv, tv, K, dist) - xy[t, use[inl]], axis=1)
                 if len(inl) else np.array([np.inf]))
            pnp.append(dict(inliers=int(len(inl)), frac=float(len(inl) / max(len(use), 1)), median_px=float(np.median(e))))
        q = project_3d(Xg[okg], rv, tv, K, dist)
        z_true = (Xg[okg] @ cv2.Rodrigues(rv)[0].T + tv)[:, 2]
        inside = (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)
        z_seen = np.array([depth_at(depth[t], p, 1)[0] if i else np.nan for p, i in zip(q, inside)])
        unoccluded = np.abs(z_seen - z_true) <= np.maximum(.03, .03 * z_true)
        if t == r:
            agree = np.ones(len(q), bool)
        else:
            f = dis.calc(gray[r], gray[t], None)
            gi = g[okg].astype(int)
            agree = np.linalg.norm(g[okg] + f[gi[:, 1], gi[:, 0]] - q, axis=1) <= FLOW_PX
        idx = np.flatnonzero(okg)
        truth[t, idx] = q
        valid[t, idx] = inside & unoccluded & agree
        depth_valid[t, idx] = inside & unoccluded

    pnp_ok = all(p['inliers'] >= MIN_INLIERS and p['frac'] >= MIN_FRAC and p['median_px'] <= MAX_MED_PX for p in pnp)
    oracle = []
    for t in range(n):
        v = depth_valid[t]
        if t == r or v.sum() < 8:
            oracle.append(np.zeros(v.sum())); continue
        H, _ = cv2.findHomography(g[v], truth[t, v], 0)
        oracle.append(np.linalg.norm(project(H, g[v]) - truth[t, v], axis=1))
    info = dict(window_valid=bool(pnp_ok and valid.mean(1).min() >= MIN_VALID),
                oracle_H_p95_px=float(np.percentile(np.concatenate(oracle), 95)),
                rgb_files=[rgb[0][1], rgb[-1][1]], scored_points=int(valid.sum()))
    return frames, g, truth, valid, info


LASIESTA = ('I_BS_01', 'I_CA_01', 'I_OC_02', 'O_CL_02', 'O_RA_02', 'O_SU_01')
CDNET = (('highway', 50, 140, 61), ('highway', 160, 250, 89), ('office', 50, 140, 61), ('office', 160, 250, 89),
         ('pedestrians', 50, 140, 61), ('pedestrians', 160, 250, 89), ('PETS2006', 50, 140, 61), ('PETS2006', 160, 250, 89))
PROJECTIVE_SEEDS = {89}


def live_photo_path():
    folder = Path(__file__).resolve().parent / 'data' / 'live_photo'
    original = folder / 'IMG_2699.MOV'
    return original if original.is_file() else folder / 'IMG_2699_video.MOV'


def read_video(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing video: {path}. See the data instructions in README.md.')
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            cap.release()
            if not frames:
                raise ValueError(f'Could not decode any frames from {path}')
            return frames
        frames.append(f)


def smooth(rng, count):
    t = np.arange(count)
    phase = rng.uniform(0, 2 * np.pi, 3); period = rng.uniform([5, 11, 21], [9, 19, 43])
    v = sum(w * np.sin(2 * np.pi * t / p + q) for w, p, q in zip([.45, .35, .20], period, phase))
    return v - v[count // 2]


def shake(count, size, seed):
    rng = np.random.default_rng(seed)
    unit = max(size) / 640
    x, y, a = 12 * unit * smooth(rng, count), 8 * unit * smooth(rng, count), np.deg2rad(1.2) * smooth(rng, count)
    projective = seed in PROJECTIVE_SEEDS
    px, py = (smooth(rng, count), smooth(rng, count)) if projective else (np.zeros(count), np.zeros(count))
    k = .02 / (max(size) / 2)
    c = (np.asarray(size) - 1) / 2
    T, Ti = np.eye(3), np.eye(3); T[:2, 2] = c; Ti[:2, 2] = -c
    out = []
    for i in range(count):
        R = np.eye(3); R[:2, :2] = [[np.cos(a[i]), -np.sin(a[i])], [np.sin(a[i]), np.cos(a[i])]]; R[:2, 2] = [x[i], y[i]]
        P = np.eye(3)
        if projective:
            P[2, :2] = k * px[i] / max(np.abs(px).max(), 1e-9), k * py[i] / max(np.abs(py).max(), 1e-9)
        out.append(T @ R @ P @ Ti)
    out = np.array(out); out[count // 2] = np.eye(3)
    return out


def apply_shake(frames, labels, G):
    h, w = frames[0].shape[:2]
    F = [cv2.warpPerspective(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for f, M in zip(frames, G)]
    L = [cv2.warpPerspective(l, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
         for l, M in zip(labels, G)]
    return F, L


def synthetic_windows(data):
    data = Path(data)
    for cid in LASIESTA:
        frames = read_video(data / 'lasiesta' / cid / 'original.mkv')
        labels = [cv2.imread(str(data / 'lasiesta' / cid / 'labels' / f'{i:04d}.png'), 0) for i in range(len(frames))]
        for seed in (61, 89):
            G = shake(len(frames), frames[0].shape[1::-1], seed)
            F, L = apply_shake(frames, labels, G)
            yield f'{cid}_s{seed}', seed, F, L, G
    for name, a, b, seed in CDNET:
        folder = data / 'cdnet' / name
        frames = read_video(folder / 'source.mkv')
        labels = [cv2.imread(str(folder / 'labels' / f'{i:04d}.png'), 0) for i in range(len(frames))]
        # CDnet already has camera motion, so compose the two transforms.
        known = np.load(folder / 'known_geometry.npz')['original_to_injected']
        G = shake(b - a + 1, frames[0].shape[1::-1], seed)
        F, L = apply_shake(frames[a:b + 1], labels[a:b + 1], G)
        yield f'{name}_{a}_{b}_s{seed}', seed, F, L, np.array([g @ o for g, o in zip(G, known[a:b + 1])])


def synthetic_error(M, labels, O2I):
    """Score only points that stay in frame and on the background throughout the clip."""
    n, r = len(labels), len(labels) // 2
    h, w = labels[0].shape
    truth = [O2I[r] @ np.linalg.inv(O2I[i]) for i in range(n)]
    gy, gx = np.mgrid[8:h - 8:8, 8:w - 8:8]
    g = np.c_[gx.ravel(), gy.ravel()].astype(float)
    background = np.ones(len(g), bool)
    for i in range(n):
        p = project(np.linalg.inv(truth[i]), g)
        x, y = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        background &= inside
        background[inside] &= labels[i][y[inside], x[inside]] == 0
    g = g[background]
    err = np.linalg.norm([project(M[i] @ np.linalg.inv(truth[i]), g) - g for i in range(n)], axis=2)
    return dict(p95_px=float(np.percentile(err, 95)), max_px=float(err.max()), points=int(len(g)))
