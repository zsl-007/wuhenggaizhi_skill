"""Heuristic reference-conditioned glyph rendering without the original font."""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .font_detector import load_font
from .style_profile import extract_style_profile

def reference_ink_mask(reference_rgb: np.ndarray) -> np.ndarray:
    if reference_rgb.ndim != 3 or reference_rgb.shape[2] != 3:
        raise ValueError("参考区域必须是 RGB 图像")
    h, w = reference_rgb.shape[:2]
    if h < 3 or w < 3:
        raise ValueError("参考文字区域太小")
    border = np.concatenate((reference_rgb[0], reference_rgb[-1], reference_rgb[:, 0], reference_rgb[:, -1]))
    bg = np.median(border.astype(np.float32), axis=0)
    distance = np.linalg.norm(reference_rgb.astype(np.float32) - bg, axis=2)
    threshold = max(10.0, float(np.percentile(distance, 70)) * 0.42)
    mask = (distance >= threshold).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    cleaned = np.zeros_like(mask)
    min_area = max(2, int(h * w * 0.00015))
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == idx] = 255
    if np.count_nonzero(cleaned) < 8:
        raise ValueError("无法从参考区域分离文字笔画")
    return cleaned

def _fit_mask(text: str, bounds, font_dir: str, initial_size: int, weight: str):
    x0, y0, x1, y1 = bounds
    bw, bh = x1 - x0, y1 - y0
    if bw < 2 or bh < 2:
        raise ValueError("目标文字框尺寸无效")
    chosen = None
    for size in range(max(8, int(initial_size)), max(6, int(initial_size * .4)) - 1, -1):
        font, path = load_font(font_dir, size, weight, text=text)
        box = font.getbbox(text)
        if box[2] - box[0] <= bw and box[3] - box[1] <= bh:
            chosen = (font, path, size, box)
            break
    if chosen is None:
        raise RuntimeError("替换文字无法在原文字框内排版；请缩短文字或扩大版面")
    font, path, size, box = chosen
    font3 = ImageFont.truetype(path, size * 3)
    box3 = font3.getbbox(text)
    glyph = Image.new("L", (bw * 3, bh * 3), 0)
    draw = ImageDraw.Draw(glyph)
    gw, gh = box3[2] - box3[0], box3[3] - box3[1]
    draw.text((max(0, (bw * 3 - gw) // 2 - box3[0]),
               max(0, (bh * 3 - gh) // 2 - box3[1])),
              text, font=font3, fill=255)
    alpha = cv2.resize(np.asarray(glyph), (bw, bh), interpolation=cv2.INTER_AREA)
    return alpha, path, size

def render_reference_styled(background_rgb: np.ndarray, reference_rgb: np.ndarray,
                            text: str, bounds, font_dir: str,
                            initial_size: int, weight: str = "regular"):
    """Transfer measured ink appearance to glyphs from any locally installed content font."""
    ref_mask = reference_ink_mask(reference_rgb)
    profile = extract_style_profile(reference_rgb, ref_mask)
    alpha, font_path, font_size = _fit_mask(text, bounds, font_dir, initial_size, weight)
    current = cv2.distanceTransform((alpha > 96).astype(np.uint8), cv2.DIST_L2, 5)
    current_width = float(np.median(current[current > 0]) * 2) if np.any(current > 0) else 0
    delta = profile.median_stroke_width_px - current_width
    if abs(delta) >= 1.0:
        radius = max(1, min(3, int(round(abs(delta) / 2))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        binary = (alpha > 96).astype(np.uint8) * 255
        binary = cv2.dilate(binary, kernel, iterations=1) if delta > 0 else cv2.erode(binary, kernel, iterations=1)
        alpha = cv2.GaussianBlur(binary, (3, 3), 0.45)
    x0, y0, x1, y1 = bounds
    out = background_rgb.copy().astype(np.float32)
    color = np.asarray(profile.foreground_rgb, dtype=np.float32)
    a = alpha.astype(np.float32)[:, :, None] / 255.0
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - a) + color * a
    return np.clip(out, 0, 255).astype(np.uint8), {
        "render_mode": "reference_conditioned_heuristic",
        "font_path_content_geometry_only": font_path,
        "font_size_px": font_size,
        "style_profile": profile.to_dict(),
        "style_generator": "heuristic_not_neural",
    }
