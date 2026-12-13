"""Frame preprocessing, ported from dataloaders/video_transforms.py
(MultiRestrictSize + MultiToTensor with one scale, no flip). The arithmetic is
kept line-for-line so outputs match the original exactly.
"""
import cv2
import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def to_rgb_float(img: np.ndarray) -> np.ndarray:
    """Grayscale -> 3-channel by replication (matches cv2.imread's default)."""
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img.astype(np.float32)


def network_size(h, w, max_long_edge, stride=16, align_corners=True):
    """(H, W) the network runs at: long edge capped, then snapped to the stride."""
    sc = 1.
    long_edge = h if h > w else w
    if max_long_edge is not None and long_edge > max_long_edge:
        sc *= float(max_long_edge) / long_edge
    new_h, new_w = int(sc * h), int(sc * w)

    if align_corners:
        if (new_h - 1) % stride != 0:
            new_h = int(np.around((new_h - 1) / stride) * stride + 1)
        if (new_w - 1) % stride != 0:
            new_w = int(np.around((new_w - 1) / stride) * stride + 1)
    else:
        if new_h % stride != 0:
            new_h = int(np.around(new_h / stride) * stride)
        if new_w % stride != 0:
            new_w = int(np.around(new_w / stride) * stride)
    return new_h, new_w


def image_to_tensor(img: np.ndarray, max_long_edge, stride=16, align_corners=True):
    """HxW or HxWxC uint8 image -> normalized (1, 3, H', W') float32 tensor."""
    img = to_rgb_float(img)
    h, w = img.shape[:2]
    new_h, new_w = network_size(h, w, max_long_edge, stride, align_corners)
    if (new_h, new_w) != (h, w):
        img = cv2.resize(img, dsize=(new_w, new_h), interpolation=cv2.INTER_CUBIC)

    img = img / 255.
    img -= MEAN
    img /= STD
    return torch.from_numpy(img.transpose((2, 0, 1))).unsqueeze(0)
