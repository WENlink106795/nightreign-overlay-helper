"""Small, lazily loaded ONNX CPU classifier; no training dependencies at runtime."""

from __future__ import annotations

import numpy as np

from nightreign_overlay.plugins.map_detect.map_info import Position
from nightreign_overlay.plugins.map_detect.resources import get_data_path

_CROP_RADIUS = 32
_CROP_SIZE = _CROP_RADIUS * 2

# Output 0 is null; numbered training assets start at output 1.
# Sum the probabilities of visual variants of the same building category.
BASE_CLASSES = {
    0: (0,),
    30: (1,),
    38: (2,),
    524: (2,),
    32: (3,),
    34: (4,),
    525: (4,),
    501: (5,),
    500: (6,),
    41: (7, 8),
    510: (7, 8),
    40: (9, 10, 11),
    511: (9, 10, 11),
    37: (12,),
    535: (13,),
    536: (14,),
}


def _to_rgb_array(image: np.ndarray) -> np.ndarray:
    """Ensure the source image is a 3-channel uint8 RGB array without PIL overhead."""
    if image.ndim == 2:
        rgb = np.repeat(image[:, :, None], 3, axis=2)
    elif image.shape[2] == 3:
        rgb = image
    else:
        rgb = image[:, :, :3]
    return rgb if rgb.dtype == np.uint8 else rgb.astype(np.uint8, copy=False)


def _extract_padded_crops(image: np.ndarray, positions: list[Position]) -> np.ndarray:
    """Extract 64x64 zero-padded RGB crops around each (x, y) point using direct NumPy slicing."""
    rgb = _to_rgb_array(image)
    height, width = rgb.shape[:2]
    crops = np.zeros((len(positions), _CROP_SIZE, _CROP_SIZE, 3), dtype=np.uint8)
    for idx, (x, y) in enumerate(positions):
        x0, y0 = x - _CROP_RADIUS, y - _CROP_RADIUS
        x1, y1 = x0 + _CROP_SIZE, y0 + _CROP_SIZE
        if x0 >= 0 and y0 >= 0 and x1 <= width and y1 <= height:
            crops[idx] = rgb[y0:y1, x0:x1]
            continue
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(width, x1), min(height, y1)
        if sx1 > sx0 and sy1 > sy0:
            crops[idx, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return crops


class PoiCnn:
    """Own one reusable CPU session per detector with bounded non-spinning inference threads."""

    def __init__(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        # Disable thread pool spin-waiting so idle ORT threads never contend with the game.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            get_data_path("poi_cnn/epoch-42.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, image: np.ndarray, positions: list[Position]) -> tuple[np.ndarray, np.ndarray]:
        """Crop native 750-map pixels, pad edges, and infer all requested points once."""
        crops = _extract_padded_crops(image, positions)
        batch = np.ascontiguousarray(crops.transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0)
        outputs = self.session.run(["base_logits", "corner_logits"], {"images": batch})
        probabilities = []
        for logits in outputs:
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities.append(exp / exp.sum(axis=1, keepdims=True))
        return probabilities[0], probabilities[1]
