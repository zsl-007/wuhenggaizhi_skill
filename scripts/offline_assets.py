"""Validate local model bundle. This module never downloads weights."""
from pathlib import Path
import os
import json
ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DIRS = ("assets/models/paddleocr/det", "assets/models/paddleocr/rec")
STYLE_FILES = ("style_encoder.pth", "glyph_generator.pth")
def enforce_offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
def validate_assets(root=ROOT, require_style=False):
    missing = [str(root / p) for p in REQUIRED_DIRS if not (root / p).is_dir()]
    style_dir = root / "assets/models/msd_font"
    missing_style = [str(style_dir / p) for p in STYLE_FILES if not (style_dir / p).is_file()]
    if require_style:
        missing.extend(missing_style)
    return {"ready_for_ocr": not any(str(root / p) in missing for p in REQUIRED_DIRS),
            "ready_for_style_generation": not missing_style, "missing": missing,
            "missing_style": missing_style, "network_downloads": "disabled_by_environment"}
if __name__ == "__main__":
    enforce_offline()
    result = validate_assets()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ready_for_ocr"] else 2)
