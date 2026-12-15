import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

import baselines
import homography
import mesh
from evaluation import (live_photo_path, read_video, registration_error, synthetic_error,
                        synthetic_windows, tum_truth)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
DATA = HERE / 'data'
SPLITS = json.loads((HERE / 'splits.json').read_text())


def timed(fn, *args):
    cv2.setRNGSeed(0)
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def livephoto(video):
    frames = read_video(video)
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30
    cv2.setRNGSeed(0)
    M, _ = homography.align(frames)
    out = RESULTS / 'livephoto'
    out.mkdir(parents=True, exist_ok=True)
    fixed = [homography.warp_to_reference(f, m) for f, m in zip(frames, M)]
    cv2.imwrite(str(out / 'average_raw.jpg'), np.mean([f.astype(float) for f in frames], 0).astype(np.uint8))
    cv2.imwrite(str(out / 'average_fixed.jpg'), np.mean([f.astype(float) for f in fixed], 0).astype(np.uint8))
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out / 'fixed.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in fixed:
        writer.write(f)
    writer.release()
    np.save(out / 'matrices.npy', np.array(M))


def synthetic(data):
    rows = {}
    for key, seed, F, L, O2I in synthetic_windows(data):
        row = dict(true_family='homography' if seed == 89 else 'similarity', frames=len(F))
        cv2.setRNGSeed(0)
        M, info = homography.align(F)
        row['ours'] = dict(synthetic_error(M, L, O2I), family=info['family'], route=info['route'],
                           persistent_tracks=info['persistent_tracks'])
        for name, fn in (('sift', baselines.sift_homography), ('orb', baselines.orb_homography)):
            row[name] = synthetic_error(fn(F)[0], L, O2I)
        rows[key] = row
        print(key, flush=True)
    (RESULTS / 'synthetic.json').write_text(json.dumps(rows, indent=1) + '\n')


def tum_window(root, split, seq, start, lightglue=None):
    frames, g, truth, valid, info = tum_truth(root, seq, start)
    low = info['oracle_H_p95_px'] < SPLITS['parallax_threshold_px']
    row = dict(window=f'{seq}_{start}', split=split, sequence=seq, start=start,
               parallax='low' if low else 'strong', **info)
    (M, detail), s = timed(homography.align, frames)
    row['ours'] = dict(registration_error(M, g, truth, valid), seconds=s, family=detail['family'], route=detail['route'])
    fitted, s = timed(mesh.fit, frames, M)
    row['ours_mesh'] = dict(registration_error(M, g, truth, valid, mesh.local_warps(M, fitted)), seconds=s,
                            mesh_used=fitted['used'], gate=fitted['reason'])
    W, s = timed(mesh.mesh_always, frames, M)
    row['ours_mesh_always'] = dict(registration_error(M, g, truth, valid, W), seconds=s)
    for name, fn in (('sift', baselines.sift_homography), ('orb', baselines.orb_homography)):
        (B, detail), s = timed(fn, frames)
        row[name] = dict(registration_error(B, g, truth, valid), seconds=s, **detail)
    if lightglue is not None and low:
        (B, detail), s = timed(lightglue, frames)
        row['lightglue'] = dict(registration_error(B, g, truth, valid), seconds=s, **detail)
    return row


def tum(root, lightglue_dir=None, only=None):
    cv2.setNumThreads(1)                       # one thread, so the timings compare fairly
    lightglue = None
    if lightglue_dir:
        import torch
        torch.set_num_threads(1)
        lightglue = baselines.LightGlue(lightglue_dir)
    path = RESULTS / 'tum.json'
    rows = json.loads(path.read_text()) if only and path.exists() else {}
    for split in ('dev', 'test'):
        for w in SPLITS[split]['windows']:
            seq, start = w['sequence'], w['start']
            key = f'{seq}_{start}'
            if only and key not in only:
                continue
            if not (Path(root) / f'rgbd_dataset_{seq}' / 'rgb.txt').exists():
                print(f'Skipping {key} (missing data)')
                continue
            rows[key] = tum_window(root, split, seq, start, lightglue)
            path.write_text(json.dumps(rows, indent=1) + '\n')
            print(key, flush=True)
    if rows:
        save_windows(rows.values())


def save_windows(rows):
    methods = ('ours', 'ours_mesh', 'ours_mesh_always', 'sift', 'orb', 'lightglue')
    with (RESULTS / 'tum_windows.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['window', 'split', 'parallax', 'oracle_H_p95_px'] +
                     [f'{m}_p95_px' for m in methods] + ['mesh_used', 'ours_seconds', 'lightglue_seconds'])
        for r in sorted(rows, key=lambda r: (r['split'], r['sequence'], r['start'])):
            errors = [f"{r[m]['p95_px']:.3f}" if m in r else '' for m in methods]
            lg_time = f"{r['lightglue']['seconds']:.2f}" if 'lightglue' in r else ''
            out.writerow([r['window'], r['split'], r['parallax'], f"{r['oracle_H_p95_px']:.3f}",
                          *errors, r['ours_mesh']['mesh_used'], f"{r['ours']['seconds']:.2f}", lg_time])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('livephoto')
    p.add_argument('video', type=Path, nargs='?', default=live_photo_path())
    p = sub.add_parser('synthetic')
    p.add_argument('data', type=Path, nargs='?', default=DATA / 'synthetic')
    p = sub.add_parser('tum')
    p.add_argument('root', type=Path, nargs='?', default=DATA / 'tum')
    p.add_argument('--lightglue', nargs='?', const=baselines.LightGlue.MODEL,
                   help='include LightGlue with pretrained weights or a local model folder')
    p.add_argument('--only', nargs='*', help='window names such as freiburg2_rpy_20')
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.command == 'livephoto':
        livephoto(args.video)
    elif args.command == 'synthetic':
        synthetic(args.data)
    elif args.command == 'tum':
        tum(args.root, args.lightglue, args.only)


if __name__ == '__main__':
    main()
