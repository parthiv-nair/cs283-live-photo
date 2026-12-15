import cv2
import numpy as np


def _feature_H(frames, detector, norm, ratio):
    r = len(frames) // 2
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    kp_r, de_r = detector.detectAndCompute(gray[r], None)
    bf = cv2.BFMatcher(norm)
    M, fails = [], 0
    for t, g in enumerate(gray):
        if t == r:
            M.append(np.eye(3)); continue
        kp, de = detector.detectAndCompute(g, None)
        H = None
        if de is not None and len(kp) >= 8:
            good = [m for m, n in (p for p in bf.knnMatch(de, de_r, k=2) if len(p) == 2) if m.distance < ratio * n.distance]
            if len(good) >= 8:
                src = np.float32([kp[m.queryIdx].pt for m in good]); dst = np.float32([kp_r[m.trainIdx].pt for m in good])
                cv2.setRNGSeed(0)
                H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 1.0, maxIters=5000, confidence=.999)
        if H is None:
            H = M[-1] if M else np.eye(3); fails += 1
        M.append(np.asarray(H, float))
    return list(M), dict(failed_frames=fails)


def orb_homography(frames):
    return _feature_H(frames, cv2.ORB_create(nfeatures=3500, scaleFactor=1.2, nlevels=8, fastThreshold=12), cv2.NORM_HAMMING, .8)


def sift_homography(frames):
    return _feature_H(frames, cv2.SIFT_create(4000), cv2.NORM_L2, .75)


class LightGlue:
    MAX_POINTS = 1024

    MODEL = 'ETH-CVG/lightglue_superpoint'

    def __init__(self, model=MODEL):
        import torch
        from transformers import LightGlueForKeypointMatching
        self.torch = torch
        self.model = LightGlueForKeypointMatching.from_pretrained(str(model)).eval()
        self.model.keypoint_detector.keypoint_decoder.max_keypoints = self.MAX_POINTS

    def features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image = self.torch.from_numpy(gray)[None, None].float().div_(255)
        out = self.model.keypoint_detector(image)
        points = out.keypoints[0] * image.new_tensor([gray.shape[1], gray.shape[0]])
        return points, out.descriptors[0]

    def correspondences(self, src, dst, height, width):
        from torch.nn.utils.rnn import pad_sequence
        torch = self.torch
        points = pad_sequence([src[0], dst[0]], batch_first=True)[None]
        descriptors = pad_sequence([src[1], dst[1]], batch_first=True)[None]
        lengths = torch.tensor([len(src[0]), len(dst[0])])
        mask = (torch.arange(points.shape[2]) < lengths[:, None]).int()[None]
        matches = self.model._match_image_pair(points, descriptors, height, width, mask=mask)[0]
        ids = matches[0, 0, :len(src[0])].long()
        ok = (ids >= 0) & (ids < len(dst[0]))
        return src[0][ok].numpy(), dst[0][ids[ok]].numpy()

    def __call__(self, frames):
        with self.torch.inference_mode():
            h, w = frames[0].shape[:2]
            r = len(frames) // 2
            reference = self.features(frames[r])
            M, fails = [], 0
            for t, frame in enumerate(frames):
                if t == r:
                    M.append(np.eye(3)); continue
                src, dst = self.correspondences(self.features(frame), reference, h, w)
                H = None
                if len(src) >= 8:
                    cv2.setRNGSeed(0)
                    H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 1.0, maxIters=5000, confidence=.999)
                if H is None:
                    H = M[-1] if M else np.eye(3); fails += 1
                M.append(np.asarray(H, float))
        return M, dict(failed_frames=fails)
