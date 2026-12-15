import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import baselines
import homography
import mesh
from evaluation import live_photo_path, read_video, registration_error, tum_truth

HERE = Path(__file__).resolve().parent
OUT = HERE / 'report' / 'figures'
TUM = HERE / 'data' / 'tum'
BLUE, ORANGE, GREEN, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#52514e', '#d9d8d4'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
                     'mathtext.fontset': 'stix', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})


def charts():
    rows = sorted(json.loads((HERE / 'results' / 'tum.json').read_text()).values(), key=lambda r: r['oracle_H_p95_px'])
    get = lambda m: np.array([r[m]['p95_px'] if m in r else np.nan for r in rows])
    px = np.array([r['oracle_H_p95_px'] for r in rows])
    on = np.array([r['ours_mesh']['mesh_used'] for r in rows])
    test = np.array([r['split'] == 'test' for r in rows])
    M = {m: get(m) for m in ('ours', 'ours_mesh', 'ours_mesh_always', 'sift', 'orb', 'lightglue')}
    M['best_switch'] = np.minimum(M['ours'], M['ours_mesh_always'])
    low, strong = px < 1, px >= 1

    def counts(a, b, mask=None):
        q = (a / b) if mask is None else (a / b)[mask]
        q = q[np.isfinite(q)]
        return dict(win=int((q <= .9).sum()), tie=int(((q > .9) & (q < 1.1)).sum()), loss=int((q >= 1.1).sum()))

    stats = {m: dict(median_low=float(np.nanmedian(v[low])), median_strong=float(np.nanmedian(v[strong])) if np.isfinite(v[strong]).any() else None,
                     mean=float(np.nanmean(v)) if np.isfinite(v).all() else None,
                     median_test_strong=float(np.nanmedian(v[strong & test])) if np.isfinite(v[strong & test]).any() else None)
             for m, v in M.items()}
    stats['oracle_H'] = dict(median_low=float(np.median(px[low])), median_strong=float(np.median(px[strong])))
    stats['ours_vs_sift_low'] = counts(M['ours'], M['sift'], low)
    stats['ours_vs_sift_strong'] = counts(M['ours'], M['sift'], strong)
    stats['ours_vs_lightglue_low'] = counts(M['ours'], M['lightglue'], low)
    stats['gated_vs_sift_all'] = counts(M['ours_mesh'], M['sift'])
    stats['gated_vs_sift_test'] = counts(M['ours_mesh'], M['sift'], test)
    stats['mesh_cost_low_median_px'] = float(np.median((M['ours_mesh_always'] - M['ours'])[low]))
    stats['gate_on'] = dict(low=int((on & low).sum()), strong=int((on & strong).sum()), strong_total=int(strong.sum()),
                            test_strong=int((on & strong & test).sum()), test_strong_total=int((strong & test).sum()))
    stats['gate_missed'] = [r['window'] for r, o, s in zip(rows, on, strong) if s and not o]
    stats['gated_worse_than_ours'] = int((M['ours_mesh'] > M['ours'] + 1e-9).sum())
    lg = [r for r in rows if 'lightglue' in r]
    stats['seconds_low'] = dict(ours=float(np.median([r['ours']['seconds'] for r in lg])),
                                lightglue=float(np.median([r['lightglue']['seconds'] for r in lg])))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report_stats.json').write_text(json.dumps(stats, indent=1) + '\n')

    # Median error per method, low vs strong parallax
    items = [('ORB + MAGSAC', 'orb'), ('SIFT + MAGSAC', 'sift'), ('SuperPoint + LightGlue', 'lightglue'),
             ('Ours: track homography', 'ours'), ('Ours + mesh always', 'ours_mesh_always'),
             ('Ours + gated mesh', 'ours_mesh'), ('Best possible switch', 'best_switch')]
    fig, ax = plt.subplots(figsize=(3.3, 2.25))
    for i, (label, k) in enumerate(items):
        y = len(items) - 1 - i
        a = np.nanmedian(M[k][low])
        b = np.nanmedian(M[k][strong]) if np.isfinite(M[k][strong]).any() else None
        if b is not None:
            ax.plot([a, b], [y, y], color=GRID, lw=1.5, zorder=1)
            ax.scatter([b], [y], s=28, color=ORANGE, marker='D', edgecolor='white', lw=1, zorder=3)
            ax.text(b * 1.07, y, f'{b:.2f}', ha='left', va='center', fontsize=6.5, color=MUTED)
        ax.scatter([a], [y], s=28, color=BLUE, edgecolor='white', lw=1, zorder=3)
        ax.text(a / 1.07, y, f'{a:.2f}', ha='right', va='center', fontsize=6.5, color=MUTED)
    ax.scatter([], [], s=28, color=BLUE, label=f'parallax < 1 px ({low.sum()})')
    ax.scatter([], [], s=28, color=ORANGE, marker='D', label=f'parallax $\\geq$ 1 px ({strong.sum()})')
    ax.set_yticks(range(len(items)), [r[0] for r in items][::-1])
    ax.set_xscale('log'); ax.set_xlim(0.4, 9); ax.set_xticks([0.5, 1, 2, 5], ['0.5', '1', '2', '5']); ax.minorticks_off()
    ax.set_xlabel('Median p95 error over windows (px)')
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.35, 1.0), ncol=2, fontsize=7, handletextpad=.2)
    fig.savefig(OUT / 'methods.pdf'); plt.close(fig)

    # Effect of the mesh per window against parallax, gate on / off
    ratio = M['ours_mesh_always'] / M['ours']
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.axhline(1, color=MUTED, lw=1); ax.axvline(1, color=GRID, lw=1, ls='--')
    ax.scatter(px[on], ratio[on], s=26, color=ORANGE, marker='D', edgecolor='white', lw=1, zorder=3, label='gate on')
    ax.scatter(px[~on], ratio[~on], s=24, facecolor='white', edgecolor=BLUE, lw=1.3, zorder=3, label='gate off')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([0.3, 1, 3, 10], ['0.3', '1', '3', '10']); ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ['0.1', '0.2', '0.5', '1', '2'])
    ax.minorticks_off(); ax.set_ylim(0.065, 2.8)
    ax.text(2.2, 2.2, 'mesh hurts', color=MUTED, fontsize=7, va='center')
    ax.text(0.27, 0.085, 'mesh helps', color=MUTED, fontsize=7, va='center')
    ax.set_xlabel('Parallax: oracle homography p95 error (px)')
    ax.set_ylabel('Error with mesh / without')
    ax.grid(color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.08), fontsize=7, handletextpad=.2)
    fig.savefig(OUT / 'mesh_effect.pdf'); plt.close(fig)


def save_jpg(name, img, width=480):
    img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def warp(frame, M, W=None):
    h, w = frame.shape[:2]
    full = np.full((h, w), 255, np.uint8)
    if W is not None:
        return W.warp_frame(frame), W.warp_frame(full) > 0
    return cv2.warpPerspective(frame, M, (w, h)), cv2.warpPerspective(full, M, (w, h)) > 0


def save_diff(name, img, ref, valid, vmax=80):
    d = cv2.absdiff(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)).astype(float)
    d[~valid] = np.nan
    d = cv2.resize(d, (480, 360), interpolation=cv2.INTER_NEAREST)
    fig = plt.figure(figsize=(4.8, 3.6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    cmap = plt.get_cmap('magma').copy(); cmap.set_bad('#7f7f7f')
    ax.imshow(np.ma.masked_invalid(d), cmap=cmap, vmin=0, vmax=vmax)
    fig.savefig(OUT / name, dpi=100, bbox_inches=None, pad_inches=0); plt.close(fig)


def frame_p95(M, W, t, g, truth, valid):
    v = valid[t]
    q = W.source_coordinates(g[v]) if W is not None else homography.project(np.linalg.inv(M[t]), g[v])
    return float(np.percentile(np.linalg.norm(q - truth[t, v], axis=1), 95))


def livephoto_images(info):
    frames = read_video(live_photo_path())
    cv2.setRNGSeed(0)
    M, d = homography.align(frames)
    h, w = frames[0].shape[:2]
    fixed = [cv2.warpPerspective(f, m, (w, h)).astype(float) for f, m in zip(frames, M)]
    inside = np.all([cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (w, h)) > 0 for m in M], 0)
    ys, xs = np.where(inside)
    crop = (slice(ys.min(), ys.max()), slice(xs.min(), xs.max()))
    save_jpg('lp_frame.jpg', frames[len(frames) // 2][crop], 400)
    save_jpg('lp_raw_mean.jpg', np.mean([f.astype(float) for f in frames], 0).astype(np.uint8)[crop], 400)
    save_jpg('lp_fixed_mean.jpg', np.mean(fixed, 0).astype(np.uint8)[crop], 400)
    info['livephoto'] = dict(frames=len(frames), size=[w, h], **{k: v for k, v in d.items()})


def pipeline_images(frames, M, fitted, W, t, info):
    h, w = frames[0].shape[:2]
    r = len(frames) // 2
    xy, vis, scale = homography.track_frames(frames)
    persistent = set(homography.persistent_tracks(xy, vis, scale).tolist())
    img = frames[r].copy()
    for j in np.flatnonzero(vis[r]):
        colour = (0x7a, 0xaf, 0x1b) if j in persistent else (0x34, 0x68, 0xeb)   # BGR green / orange
        cv2.circle(img, (int(xy[r, j, 0]), int(xy[r, j, 1])), 4, colour, -1, cv2.LINE_AA)
    save_jpg('pipe_tracks.jpg', img)
    for i in (0, len(frames) // 4, r):
        save_jpg(f'pipe_in_{i}.jpg', frames[i], 320)
    save_jpg('pipe_global.jpg', warp(frames[t], M[t])[0])
    save_jpg('pipe_out.jpg', warp(frames[t], M[t], W[t] if W else None)[0])
    grid = mesh.Grid(w, h)
    D = fitted['deltas'][t].reshape(grid.ny, grid.nx, 2)
    vx, vy = np.meshgrid(np.arange(grid.nx) * grid.cell, np.arange(grid.ny) * grid.cell)
    fig = plt.figure(figsize=(4.8, 3.6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.imshow(cv2.cvtColor(warp(frames[t], M[t])[0], cv2.COLOR_BGR2GRAY), cmap='gray', vmin=0, vmax=255, alpha=.55)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    for iy in range(grid.ny):
        ax.plot(vx[iy], vy[iy], color='white', lw=.4, alpha=.7)
    for ix in range(grid.nx):
        ax.plot(vx[:, ix], vy[:, ix], color='white', lw=.4, alpha=.7)
    ax.quiver(vx, vy, D[..., 0], D[..., 1], color=ORANGE, angles='xy', scale_units='xy', scale=.25, width=.006)
    fig.savefig(OUT / 'pipe_mesh.png', dpi=100, bbox_inches=None, pad_inches=0); plt.close(fig)
    info['pipeline'] = dict(persistent=len(persistent), tracks=int(vis[r].sum()))


def error_maps(info):
    seq, start = 'freiburg2_rpy', 1629
    frames, g, truth, valid, _ = tum_truth(TUM, seq, start)
    cv2.setRNGSeed(0)
    ours, _ = homography.align(frames)
    sift, _ = baselines.sift_homography(frames)
    err = {}
    for name, M in (('sift', sift), ('ours', ours)):
        e = np.full(valid.shape, np.nan)
        for t in range(len(frames)):
            v = valid[t]
            e[t, v] = np.linalg.norm(homography.project(np.linalg.inv(M[t]), g[v]) - truth[t, v], axis=1)
        err[name] = e
    t = int(np.nanargmax(np.nanpercentile(err['sift'], 95, axis=1) - np.nanpercentile(err['ours'], 95, axis=1)))
    r = len(frames) // 2
    xs, ys = np.unique(g[:, 0]), np.unique(g[:, 1])
    step = xs[1] - xs[0]
    for name in err:
        E = np.full((len(ys), len(xs)), np.nan)
        E[np.searchsorted(ys, g[:, 1]), np.searchsorted(xs, g[:, 0])] = err[name][t]
        fig = plt.figure(figsize=(4.8, 3.6), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
        ax.imshow(cv2.cvtColor(frames[r], cv2.COLOR_BGR2GRAY), cmap='gray', vmin=0, vmax=255, alpha=.45)
        cmap = plt.get_cmap('inferno').copy(); cmap.set_bad((0, 0, 0, 0))
        ax.imshow(np.ma.masked_invalid(E), cmap=cmap, vmin=0, vmax=1.5, alpha=.88, interpolation='nearest',
                  extent=(xs[0] - step / 2, xs[-1] + step / 2, ys[-1] + step / 2, ys[0] - step / 2))
        ax.set_xlim(0, frames[0].shape[1]); ax.set_ylim(frames[0].shape[0], 0)
        fig.savefig(OUT / f'em_{name}.png', dpi=100, bbox_inches=None, pad_inches=0); plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.0, 0.32))
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1.5), cmap='inferno'), cax=ax, orientation='horizontal',
                 ticks=[0, 0.5, 1, 1.5]).set_label('error against 3D truth (px; 1.5 = 1.5 or more)', fontsize=7)
    ax.tick_params(labelsize=7)
    fig.savefig(OUT / 'em_colorbar.pdf'); plt.close(fig)
    info['error_maps'] = dict(window=f'{seq}_{start}', frame=t, frame_p95={n: float(np.nanpercentile(err[n][t], 95)) for n in err})


def difference_images(info):
    for tag, seq, start in (('on', 'freiburg2_desk', 1756), ('miss', 'freiburg3_structure_texture_near', 1047)):
        frames, g, truth, valid, _ = tum_truth(TUM, seq, start)
        r, t = len(frames) // 2, 0
        cv2.setRNGSeed(0)
        M, _ = homography.align(frames)
        fitted = mesh.fit(frames, M)
        gated = mesh.local_warps(M, fitted)
        if tag == 'on':
            sides = (('SIFT + MAGSAC', baselines.sift_homography(frames)[0], None), ('ours + gated mesh', M, gated))
            pipeline_images(frames, M, fitted, gated, t, info)
        else:
            sides = (('ours (gate off)', M, None), ('ours + mesh forced on', M, mesh.mesh_always(frames, M)))
        save_jpg(f'{tag}_ref.jpg', frames[r]); save_jpg(f'{tag}_src.jpg', frames[t])
        row = dict(window=f'{seq}_{start}', gate=fitted['reason'])
        for side, (name, Ms, Ws) in zip('ab', sides):
            Wt = Ws[t] if Ws else None
            img, v = warp(frames[t], Ms[t], Wt)
            save_diff(f'{tag}_diff_{side}.png', img, frames[r], v)
            row[side] = dict(name=name, frame_p95=frame_p95(Ms, Wt, t, g, truth, valid),
                             window_p95=registration_error(Ms, g, truth, valid, Ws)['p95_px'])
        info[tag] = row


def images():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    livephoto_images(info)
    error_maps(info)
    difference_images(info)
    (OUT / 'images.json').write_text(json.dumps(info, indent=1, default=float) + '\n')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what == 'livephoto':
        OUT.mkdir(parents=True, exist_ok=True)
        livephoto_images({})
    if what in ('charts', 'all'):
        charts()
    if what in ('images', 'all'):
        images()
