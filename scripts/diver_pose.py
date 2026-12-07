"""Pose model NS-AQA trained on divers, mapped to the five COCO joints the counters read.

Model code, config and weights are NS-AQA's, non-commercial: they stay under data/external/nsaqa (gitignored).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

EXTERNAL = Path(__file__).resolve().parent.parent / "data/external/nsaqa"
WEIGHTS = EXTERNAL / "weights/diver_pose_model_best.pth"
WEIGHTS_SHA256 = "6ed228d7a2ec1288556947eb579abd2409144d54135ca9d63895bc75f17c8aef"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MPII_TO_COCO = {13: 5, 12: 6, 3: 11, 2: 12, 9: 0}
INPUT, HEATMAP, CROP_MARGIN = 256, 64, 1.25
CHECKPOINT_PREFIXES = ("module.", "backbone.", "keypoint_head.")


def bare(key: str) -> str:
    for prefix in CHECKPOINT_PREFIXES:
        key = key.removeprefix(prefix)
    return key


class DiverPose:
    def __init__(self, device: str = "cuda", weights: Path = WEIGHTS, sha256: str = WEIGHTS_SHA256):
        if hashlib.sha256(weights.read_bytes()).hexdigest() != sha256:
            raise RuntimeError(f"{weights} is not the registered weights file")
        sys.path.insert(0, str(EXTERNAL))
        import pose_hrnet

        config = yaml.safe_load((EXTERNAL / "w32_256x256_adam_lr1e-3.yaml").read_text())
        self.model = pose_hrnet.get_pose_net(config, is_train=False)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict({bare(k): v for k, v in state.get("state_dict", state).items()})
        self.device = device
        self.model.eval().to(device)

    @torch.no_grad()
    def __call__(self, frame: np.ndarray, box) -> np.ndarray:
        x0, y0, x1, y1 = map(float, box[:4])
        cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, CROP_MARGIN * max(x1 - x0, y1 - y0)
        scale = INPUT / side
        to_crop = np.array([[scale, 0, INPUT / 2 - cx * scale], [0, scale, INPUT / 2 - cy * scale]], np.float32)
        crop = cv2.warpAffine(frame, to_crop, (INPUT, INPUT), flags=cv2.INTER_LINEAR)
        normalized = (crop[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD
        heat = self.model(torch.from_numpy(normalized.transpose(2, 0, 1)[None]).to(self.device))[0].float().cpu().numpy()
        flat = heat.reshape(len(heat), -1)
        peak, confidence = flat.argmax(1), flat.max(1)
        cell = side / HEATMAP
        joints = np.stack([cx - side / 2 + (peak % HEATMAP + 0.5) * cell, cy - side / 2 + (peak // HEATMAP + 0.5) * cell, confidence], 1)
        out = np.zeros((17, 3), np.float32)
        for mpii, coco in MPII_TO_COCO.items():
            out[coco] = joints[mpii]
        return out
