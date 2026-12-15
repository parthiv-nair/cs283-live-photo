import cv2
import numpy as np

from homography import TRACK_EDGE, project, to_small_gray, track

CELLS = 16                 # mesh cells along the long edge
ALPHA = .3                 # membrane (smoothness) weight
RIDGE = 1e-3
FLOW_STEP = 8              # px @640 between flow samples
FLOW_FB_PX = 1.            # forward-backward check on the flow
CAUCHY_PX = 1.             # robust weight scale
IRLS = 4                   # reweighting rounds
MIN_RIGID = 30
VISIBLE = .75              # minimum visible fraction
RIGID_RMS_PX = .5          # plane + parallax fit error allowed per track
PP_ITERS, PP_ROBUST_PX = 15, 1.
STRONG_PX = 1.             # minimum global p90 residual
GAIN_PX, RATIO = .25, .8   # required p90 improvement and maximum residual ratio


class Grid:
    def __init__(self, width, height):
        self.cell = max(width, height) / CELLS
        self.nx = int(np.ceil((width - 1) / self.cell)) + 1
        self.ny = int(np.ceil((height - 1) / self.cell)) + 1
        self.K = self.nx * self.ny
        v = lambda ix, iy: iy * self.nx + ix
        edges = [(v(ix, iy), v(ix + 1, iy)) for iy in range(self.ny) for ix in range(self.nx - 1)]
        edges += [(v(ix, iy), v(ix, iy + 1)) for iy in range(self.ny - 1) for ix in range(self.nx)]
        L = np.zeros((len(edges), self.K))
        for e, (a, b) in enumerate(edges):
            L[e, a], L[e, b] = 1, -1
        self.LtL = L.T @ L                      # sum of squared differences between neighbours

    def weights(self, p):
        p = np.atleast_2d(p)
        ix = np.clip((p[:, 0] // self.cell).astype(int), 0, self.nx - 2)
        iy = np.clip((p[:, 1] // self.cell).astype(int), 0, self.ny - 2)
        fx, fy = p[:, 0] / self.cell - ix, p[:, 1] / self.cell - iy
        idx = np.stack([iy * self.nx + ix, iy * self.nx + ix + 1, (iy + 1) * self.nx + ix, (iy + 1) * self.nx + ix + 1], 1)
        w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
        return idx, w

    def design(self, p):
        idx, w = self.weights(p)
        D = np.zeros((len(p), self.K))
        np.add.at(D, (np.repeat(np.arange(len(p)), 4), idx.ravel()), w.ravel())
        return D

    def interp(self, delta, p):
        idx, w = self.weights(p)
        return np.einsum('nk,nkd->nd', w, delta[idx])


def plane_parallax_rms(E, ok, q, ids, robust):
    """Fit E[t, i] = gamma[i] * (u[t] - w[t] * q[i]) and return the RMS error per track."""
    T = len(E); r = T // 2
    sub_e, sub_v, sub_q = E[:, ids], ok[:, ids], q[ids]
    filled = np.where(sub_v[..., None], sub_e, 0.)
    _, s, Vt = np.linalg.svd(np.concatenate([filled[..., 0], filled[..., 1]], 0), full_matrices=False)
    gamma = Vt[0] * s[0]
    u = np.zeros((T, 2)); w = np.zeros(T)
    weights = sub_v.astype(float)
    for _ in range(PP_ITERS):
        for t in range(T):                       # camera terms per frame, given gamma
            if t == r:
                continue
            m = weights[t] > 0
            if m.sum() < 6:
                continue
            g, qq, ee, ww = gamma[m], sub_q[m], sub_e[t, m], np.sqrt(weights[t, m])
            A = np.zeros((2 * m.sum(), 3)); b = np.zeros(2 * m.sum())
            A[0::2, 0] = g; A[0::2, 2] = -g * qq[:, 0]; A[1::2, 1] = g; A[1::2, 2] = -g * qq[:, 1]
            b[0::2], b[1::2] = ee[:, 0], ee[:, 1]
            A *= np.repeat(ww, 2)[:, None]; b *= np.repeat(ww, 2)
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
            u[t], w[t] = sol[:2], sol[2]
        dirs = u[:, None, :] - w[:, None, None] * sub_q[None]
        gamma = (np.sum(weights[..., None] * dirs * sub_e, axis=(0, 2))       # depth term per track
                 / np.maximum(np.sum(weights[..., None] * dirs ** 2, axis=(0, 2)), 1e-12))
        res = np.linalg.norm(gamma[None, :, None] * dirs - sub_e, axis=2)
        scale = np.median(np.abs(gamma)) or 1.
        gamma, u, w = gamma / scale, u * scale, w * scale
        weights = sub_v / (1 + (res / robust) ** 2)                        # Cauchy reweighting
    res = np.where(sub_v, np.linalg.norm(gamma[None, :, None] * (u[:, None, :] - w[:, None, None] * sub_q[None]) - sub_e, axis=2), np.nan)
    return np.sqrt(np.nanmean(res ** 2, axis=0))


def rigid_tracks(xy, visible, matrices, size):
    width, height = size
    scale = TRACK_EDGE / max(width, height)
    r = len(xy) // 2
    E = np.array([xy[t] - project(np.linalg.inv(matrices[t]), xy[r]) for t in range(len(xy))])
    ok = np.isfinite(E).all(2) & visible
    ids = np.flatnonzero((ok.mean(0) >= VISIBLE) & ok[r])
    E = np.where(ok[..., None], E, 0.)
    if len(ids) < MIN_RIGID:
        return ids, ok, E
    q = (xy[r] - [(width - 1) / 2, (height - 1) / 2]) / max(width, height)
    for _ in range(2):
        keep = plane_parallax_rms(E, ok, q, ids, PP_ROBUST_PX / scale) <= RIGID_RMS_PX / scale
        if keep.all():
            break
        ids = ids[keep]
        if len(ids) < MIN_RIGID:
            break
    return ids, ok, E


def track_p90(E, ok, ids, scale, grid=None, deltas=None, xy_ref=None):
    r, out = len(E) // 2, []
    for t in range(len(E)):
        u = ids[ok[t, ids]]
        if t == r or not len(u):
            continue
        e = E[t, u] if deltas is None else E[t, u] - grid.interp(deltas[t], xy_ref[u])
        out.append(np.linalg.norm(e, axis=1))
    return float(np.percentile(np.concatenate(out), 90)) * scale if out else 0.


def flow_mesh(gray, matrices, grid, scale):
    # MeshFlow and SteadyFlow motivate fitting local motion after global alignment.
    sh, sw = gray[0].shape
    gy, gx = np.mgrid[FLOW_STEP:sh - FLOW_STEP:FLOW_STEP, FLOW_STEP:sw - FLOW_STEP:FLOW_STEP]
    g = np.c_[gx.ravel(), gy.ravel()].astype(float)
    gi = g.astype(int); gf = g / scale
    D = grid.design(gf)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    r = len(gray) // 2
    deltas = np.zeros((len(gray), grid.K, 2))
    for t in range(len(gray)):
        if t == r:
            continue
        f = dis.calc(gray[r], gray[t], None); b = dis.calc(gray[t], gray[r], None)
        x = g + f[gi[:, 1], gi[:, 0]]
        xi = np.clip(np.round(x).astype(int), 0, [sw - 1, sh - 1])
        ok = np.linalg.norm(x + b[xi[:, 1], xi[:, 0]] - g, axis=1) <= FLOW_FB_PX
        if ok.sum() < 8:
            continue
        E = x[ok] / scale - project(np.linalg.inv(matrices[t]), gf[ok])
        Dk, wts = D[ok], np.ones(ok.sum())
        for _ in range(IRLS):
            Wd = Dk * wts[:, None]
            delta = np.linalg.solve(Dk.T @ Wd + ALPHA * grid.LtL + RIDGE * np.eye(grid.K), Wd.T @ E)
            res = np.linalg.norm(Dk @ delta - E, axis=1) * scale
            wts = 1 / (1 + (res / CAUCHY_PX) ** 2)
        deltas[t] = delta
    return deltas


def fit(frames, matrices):
    h, w = frames[0].shape[:2]
    scale = TRACK_EDGE / max(h, w)
    matrices = np.asarray(matrices, float)
    gray = [to_small_gray(f, scale) for f in frames]
    xy, visible = track(gray, scale)
    ids, ok, E = rigid_tracks(xy, visible, matrices, (w, h))
    result = dict(used=False, deltas=None, size_wh=[w, h])
    if len(ids) < MIN_RIGID:
        return dict(result, reason='too few rigid tracks')
    base = track_p90(E, ok, ids, scale)
    if base < STRONG_PX:
        return dict(result, reason='no strong parallax')
    grid = Grid(w, h)
    # The sparse tracks used here did not enter the flow fit.
    deltas = flow_mesh(gray, matrices, grid, scale)
    meshed = track_p90(E, ok, ids, scale, grid, deltas, xy[len(xy) // 2])
    if base - meshed < GAIN_PX or meshed > RATIO * base:
        return dict(result, reason='mesh not confirmed by the tracks')
    return dict(result, used=True, deltas=deltas, reason='strong parallax confirmed')


def mesh_always(frames, matrices):
    h, w = frames[0].shape[:2]
    scale = TRACK_EDGE / max(h, w)
    deltas = flow_mesh([to_small_gray(f, scale) for f in frames], np.asarray(matrices, float), Grid(w, h), scale)
    return local_warps(matrices, dict(used=True, deltas=deltas, size_wh=[w, h]))


class LocalWarp:
    """Sample the source at M^-1(p) + mesh(p) for each reference pixel p."""

    def __init__(self, matrix, delta, size_wh):
        self.inverse = np.linalg.inv(np.asarray(matrix, float))
        self.grid, self.delta = Grid(*size_wh), np.asarray(delta, float)

    def source_coordinates(self, points):
        points = np.atleast_2d(np.asarray(points, float))
        return project(self.inverse, points) + self.grid.interp(self.delta, points)

    def warp_frame(self, frame):
        h, w = frame.shape[:2]
        y, x = np.mgrid[0:h, 0:w]
        src = self.source_coordinates(np.c_[x.ravel(), y.ravel()]).astype(np.float32)
        return cv2.remap(frame, src[:, 0].reshape(h, w), src[:, 1].reshape(h, w), cv2.INTER_LINEAR)


def local_warps(matrices, fitted):
    if not fitted or not fitted.get('used'):
        return None
    return [LocalWarp(m, d, fitted['size_wh']) if np.any(d) else None for m, d in zip(matrices, fitted['deltas'])]
