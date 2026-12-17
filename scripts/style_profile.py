"""Deterministic appearance measurements; not a trained glyph generator."""
from dataclasses import asdict, dataclass
import numpy as np
import cv2
@dataclass
class StyleProfile:
    foreground_rgb: tuple
    median_stroke_width_px: float
    glyph_height_px: int
    glyph_width_px: int
    edge_density: float
    contrast: float
    def to_dict(self): return asdict(self)
def extract_style_profile(rgb: np.ndarray, mask: np.ndarray) -> StyleProfile:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]:
        raise ValueError("rgb 必须为 HxWx3，mask 必须与图像尺寸一致")
    ink = mask > 0
    ys, xs = np.where(ink)
    if len(xs) < 8: raise ValueError("参考文字像素不足，无法提取稳定风格")
    color = tuple(int(round(v)) for v in np.median(rgb[ink].astype(np.float32), axis=0))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    widths = dist[dist > 0] * 2.0
    edges = cv2.Canny(gray, 60, 160)
    local = gray[ink]
    return StyleProfile(color, float(np.median(widths)) if widths.size else 0.0,
        int(ys.max()-ys.min()+1), int(xs.max()-xs.min()+1),
        float(np.count_nonzero(edges & ink) / max(1, np.count_nonzero(ink))),
        float(np.percentile(local, 90)-np.percentile(local, 10)))
