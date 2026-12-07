"""Candidate pose models behind rtmlib's call: model(frame, bboxes=[box]) -> keypoints (1, K, 2), scores (1, K)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

WEIGHTS = Path(__file__).resolve().parent.parent / "data/external/skeletons"
os.environ.setdefault("HF_HOME", str(WEIGHTS / "hf"))

RTMW_ZIP = WEIGHTS / "rtmw-x_384x288.zip"
RTMW_ZIP_SHA256 = "a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd"
RTMW_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
RTMW_ONNX = WEIGHTS / "rtmw-x_384x288" / "end2end.onnx"
HRNET_MPII = WEIGHTS / "hrnet_w32_mpii_256x256.pth"
HRNET_MPII_SHA256 = "6c4f923ff3e8bba040cb7ffb5470feaf5d25b33575f858e42c02fea6d0fc6319"
HRNET_MPII_URL = "https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w32_mpii_256x256-6c4f923f_20200812.pth"
VITPOSE, VITPOSE_REVISION = "usyd-community/vitpose-plus-huge", "9f36d7aec1800d23e97f10c2e74393aee92aa53f"
COCO_EXPERT = 0


class BoxPose:
    def __init__(self, pose):
        self.pose = pose

    def __call__(self, frame: np.ndarray, bboxes) -> tuple[np.ndarray, np.ndarray]:
        joints = self.pose(frame, bboxes[0])
        return joints[None, :, :2], joints[None, :, 2]


class VitPosePlus:
    def __init__(self, device: str):
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

        self.device, self.dtype = device, torch.float16 if device == "cuda" else torch.float32
        self.processor = VitPoseImageProcessor.from_pretrained(VITPOSE, revision=VITPOSE_REVISION)
        self.model = VitPoseForPoseEstimation.from_pretrained(VITPOSE, revision=VITPOSE_REVISION, dtype=self.dtype).eval().to(device)

    @torch.no_grad()
    def __call__(self, frame: np.ndarray, bboxes) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = map(float, bboxes[0][:4])
        boxes = [[[x0, y0, x1 - x0, y1 - y0]]]
        pixels = self.processor(np.ascontiguousarray(frame[:, :, ::-1]), boxes=boxes, return_tensors="pt")["pixel_values"]
        outputs = self.model(pixels.to(self.device, self.dtype), dataset_index=torch.full((1,), COCO_EXPERT, device=self.device))
        outputs.heatmaps = outputs.heatmaps.float().cpu()
        pose = self.processor.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
        return pose["keypoints"].numpy()[None], pose["scores"].numpy()[None]


def build(arm: str, device: str = "cuda"):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no GPU for the pose model")
    if arm == "W":
        from rtmlib import RTMPose

        from scripts.extract_pose import resolve_device

        model = RTMPose(str(RTMW_ONNX), model_input_size=(288, 384), backend="onnxruntime", device=resolve_device(device))
        if device == "cuda" and "CUDAExecutionProvider" not in model.session.get_providers():
            raise RuntimeError("the pose model is not on the GPU")
        return model
    if arm == "V":
        return VitPosePlus(device)
    from scripts.diver_pose import DiverPose

    if arm == "M":
        return BoxPose(DiverPose(device, HRNET_MPII, HRNET_MPII_SHA256))
    if arm == "H":
        return BoxPose(DiverPose(device))
    raise ValueError(f"unknown arm {arm}")
