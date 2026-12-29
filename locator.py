"""CPU-only runtime and PyTorch model for VisionDAQ full-frame 3-orientation quad line locator."""

from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
LOCATOR_ONNX = ROOT / "out/phase4/locator.onnx"
LOC_H, LOC_W = 288, 448
STRIDE = 8
NUM_ORI = 3  # 0: upright [-35, +35], 1: CW90 [+55, +125], 2: CCW90 [-125, -55]


def letterbox(frame, dst_w=LOC_W, dst_h=LOC_H):
    """Resize BGR image preserving aspect ratio into (dst_h, dst_w) with centered padding."""
    h, w = frame.shape[:2]
    scale = min(dst_w / w, dst_h / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv.resize(
        frame,
        (nw, nh),
        interpolation=cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR,
    )
    pad_x = (dst_w - nw) // 2
    pad_y = (dst_h - nh) // 2
    canvas = np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def preprocess_locator(frame):
    canvas, scale, pad_x, pad_y = letterbox(frame, LOC_W, LOC_H)
    rgb = cv.cvtColor(canvas, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.transpose(rgb, (2, 0, 1))[None]
    return np.ascontiguousarray(x), (scale, pad_x, pad_y, frame.shape[1], frame.shape[0])


def quad_iou(q1, q2):
    """Polygon IoU for two convex-ish 4-point quads."""
    p1 = np.asarray(q1, np.float32).reshape(4, 2)
    p2 = np.asarray(q2, np.float32).reshape(4, 2)
    if (
        p1[:, 0].max() <= p2[:, 0].min()
        or p2[:, 0].max() <= p1[:, 0].min()
        or p1[:, 1].max() <= p2[:, 1].min()
        or p2[:, 1].max() <= p1[:, 1].min()
    ):
        return 0.0
    a1 = abs(cv.contourArea(p1))
    a2 = abs(cv.contourArea(p2))
    if a1 < 1.0 or a2 < 1.0:
        return 0.0
    try:
        inter, _ = cv.intersectConvexConvex(cv.convexHull(p1), cv.convexHull(p2))
    except cv.error:
        return 0.0
    union = a1 + a2 - inter
    return float(inter / union) if union > 1e-5 else 0.0


def canonicalize_quad(quad):
    """Ensure ordered [TL, TR, BR, BL] has valid positive chirality while preserving reading orientation."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    u = q[1] - q[0]
    v = q[3] - q[0]
    if u[0] * v[1] - u[1] * v[0] < 0:
        q = q[[3, 2, 1, 0]]
    return q


def warp_line_quad(frame, quad, pad_x=0.04, pad_y=0.01):
    """Perspective-rectify an ordered [TL, TR, BR, BL] quad into a horizontal line crop."""
    q = canonicalize_quad(quad)
    u_top = q[1] - q[0]
    u_bot = q[2] - q[3]
    v_left = q[3] - q[0]
    v_right = q[2] - q[1]
    w_len = 0.5 * (float(np.linalg.norm(u_top)) + float(np.linalg.norm(u_bot)))
    h_len = 0.5 * (float(np.linalg.norm(v_left)) + float(np.linalg.norm(v_right)))
    if w_len < 12 or h_len < 6:
        return None
    src = np.array(
        [
            q[0] - pad_x * u_top - pad_y * v_left,
            q[1] + pad_x * u_top - pad_y * v_right,
            q[2] + pad_x * u_bot + pad_y * v_right,
            q[3] - pad_x * u_bot + pad_y * v_left,
        ],
        np.float32,
    )
    out_w = max(40, min(640, round(w_len * (1.0 + 2.0 * pad_x))))
    out_h = max(16, min(240, round(h_len * (1.0 + 2.0 * pad_y))))
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        np.float32,
    )
    M = cv.getPerspectiveTransform(src, dst)
    return cv.warpPerspective(
        frame, M, (out_w, out_h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


def sort_detections(dets):
    """Sort multi-row/multi-meter detections cleanly: top-to-bottom rows, left-to-right within row."""
    if len(dets) <= 1:
        return dets
    enriched = []
    for d in dets:
        q = np.asarray(d["quad"], np.float32)
        cx, cy = float(q[:, 0].mean()), float(q[:, 1].mean())
        h = 0.5 * (float(np.linalg.norm(q[3] - q[0])) + float(np.linalg.norm(q[2] - q[1])))
        w = 0.5 * (float(np.linalg.norm(q[1] - q[0])) + float(np.linalg.norm(q[2] - q[3])))
        enriched.append((d, cx, cy, w, h))

    enriched.sort(key=lambda item: item[2])
    rows = []
    for item in enriched:
        placed = False
        for row in rows:
            ref_y = float(np.mean([r[2] for r in row]))
            ref_h = float(np.mean([r[4] for r in row]))
            if abs(item[2] - ref_y) <= 0.65 * max(ref_h, item[4]):
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])
    ordered = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        ordered.extend(item[0] for item in row)
    return ordered


def decode_heatmap(hm_logits, quad_off, meta, score_thresh=0.35, iou_thresh=0.35, max_dets=8):
    """Decode 3-orientation heatmap (1,3,gh,gw) + offsets (1,24,gh,gw) into ordered detections."""
    scale, pad_x, pad_y, orig_w, orig_h = meta
    hm_all = 1.0 / (1.0 + np.exp(-np.clip(hm_logits[0], -20, 20)))  # (3, gh, gw)
    n_ori, gh, gw = hm_all.shape

    cands = []
    for ori in range(n_ori):
        hm = hm_all[ori]
        dilated = cv.dilate(hm.astype(np.float32), np.ones((3, 3), np.uint8))
        peaks = (hm >= dilated - 1e-7) & (hm >= score_thresh)
        ys, xs = np.where(peaks)
        for gy, gx in zip(ys.tolist(), xs.tolist()):
            sc = float(hm[gy, gx])
            cx = (gx + 0.5) * STRIDE
            cy = (gy + 0.5) * STRIDE
            off = quad_off[0, ori * 8 : (ori + 1) * 8, gy, gx].reshape(4, 2)
            pts_in = np.stack([cx + off[:, 0] * LOC_W, cy + off[:, 1] * LOC_H], axis=1)
            pts = np.stack(
                [(pts_in[:, 0] - pad_x) / scale, (pts_in[:, 1] - pad_y) / scale],
                axis=1,
            )
            pts[:, 0] = np.clip(pts[:, 0], 0, orig_w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, orig_h - 1)
            pts = canonicalize_quad(pts)
            w_len = 0.5 * (float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3])))
            h_len = 0.5 * (float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1])))
            if w_len < 16 or h_len < 7 or w_len / max(h_len, 1.0) < 0.9:
                continue
            u = pts[1] - pts[0]
            angle = float(np.degrees(np.arctan2(u[1], u[0])))
            cands.append(
                dict(
                    quad=pts.tolist(),
                    score=round(sc, 4),
                    ori=ori,
                    bbox=[
                        float(pts[:, 0].min()),
                        float(pts[:, 1].min()),
                        float(pts[:, 0].max()),
                        float(pts[:, 1].max()),
                    ],
                    angle_deg=round(angle, 2),
                )
            )

    cands.sort(key=lambda c: -c["score"])
    kept = []
    for c in cands:
        if all(quad_iou(c["quad"], k["quad"]) < iou_thresh for k in kept):
            kept.append(c)
            if len(kept) >= max_dets:
                break
    return sort_detections(kept)


@lru_cache(maxsize=2)
def locator_session(model_path=str(LOCATOR_ONNX)):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def locate_lines(frame, score_thresh=0.35, iou_thresh=0.35, max_dets=8, model_path=LOCATOR_ONNX, *, enhance=False):
    x, meta = preprocess_locator(frame)
    hm, off = locator_session(str(model_path)).run(None, {"image": x})
    base = decode_heatmap(hm, off, meta, score_thresh=score_thresh, iou_thresh=iou_thresh, max_dets=max_dets)
    if not enhance or not base or len(base) >= max_dets:
        return base
    h, w = frame.shape[:2]
    anchor = max(base, key=lambda d: d["score"])
    x0, y0, x1, y1 = anchor["bbox"]
    if anchor["ori"] or x1 - x0 > .26 * w or w < 640:
        return base
    # A compact horizontal display can have peers to either side. Scan only
    # this band on acquisition/relock, never during successful tracking.
    tw, th = round(.56*w), min(h, round(.56*w*LOC_H/LOC_W))
    top = max(0, min(h-th, round((y0+y1-th)/2)))
    candidates = []
    for left in (0, w-tw):
        tile = frame[top:top+th, left:left+tw]
        for d in locate_lines(tile, max(score_thresh,.42), iou_thresh, max_dets, model_path):
            a,b,c,e = d["bbox"]
            if d["ori"] or c-a > .25*w or (left and a<3) or (not left and c>tw-4):
                continue
            d.update(quad=(np.asarray(d["quad"])+[left,top]).tolist(),
                     bbox=[a+left,b+top,c+left,e+top], tile=True)
            candidates.append(d)
    for d in sorted(candidates,key=lambda d:-d["score"]):
        if all(quad_iou(d["quad"], k["quad"]) < iou_thresh for k in base):
            base.append(d)
            if len(base) >= max_dets:
                break
    return sort_detections(base)


def build_torch_locator():
    """Lightweight depthwise-separable FPN 3-orientation quad detector (~290K params)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class DSBlock(nn.Module):
        def __init__(self, cin, cout, stride=1):
            super().__init__()
            self.res = stride == 1 and cin == cout
            self.net = nn.Sequential(
                nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
                nn.BatchNorm2d(cin),
                nn.ReLU(inplace=True),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            y = self.net(x)
            return x + y if self.res else y

    class QuadLocator(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 24, 3, 2, 1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                DSBlock(24, 32, 1),
            )
            self.s2 = nn.Sequential(
                DSBlock(32, 48, 2),
                DSBlock(48, 48, 1),
            )
            self.s3 = nn.Sequential(
                DSBlock(48, 80, 2),
                DSBlock(80, 80, 1),
                DSBlock(80, 80, 1),
            )
            self.s4 = nn.Sequential(
                DSBlock(80, 128, 2),
                DSBlock(128, 128, 1),
                DSBlock(128, 128, 1),
            )
            self.s5 = nn.Sequential(
                DSBlock(128, 160, 2),
                DSBlock(160, 160, 1),
            )
            self.l5 = nn.Conv2d(160, 80, 1, bias=False)
            self.l4 = nn.Conv2d(128, 80, 1, bias=False)
            self.l3 = nn.Conv2d(80, 80, 1, bias=False)
            self.l2 = nn.Conv2d(48, 80, 3, 2, 1, bias=False)
            self.fuse = nn.Sequential(
                nn.BatchNorm2d(80),
                nn.ReLU(inplace=True),
                DSBlock(80, 80, 1),
                DSBlock(80, 80, 1),
            )
            self.hm_head = nn.Sequential(
                nn.Conv2d(80, 48, 3, 1, 1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.Conv2d(48, NUM_ORI, 1),
            )
            self.off_head = nn.Sequential(
                nn.Conv2d(80, 64, 3, 1, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, NUM_ORI * 8, 1),
            )
            nn.init.constant_(self.hm_head[-1].bias, -2.19)

        def forward(self, x):
            c1 = self.stem(x)
            c2 = self.s2(c1)
            c3 = self.s3(c2)
            c4 = self.s4(c3)
            c5 = self.s5(c4)
            p5 = self.l5(c5)
            p4 = self.l4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
            p3 = (
                self.l3(c3)
                + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
                + self.l2(c2)
            )
            f = self.fuse(p3)
            return self.hm_head(f), self.off_head(f)

    return QuadLocator()
