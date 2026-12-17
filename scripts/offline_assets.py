"""Validate offline model/font assets. This module never downloads anything."""
from pathlib import Path
import os, json
ROOT = Path(__file__).resolve().parents[1]
def enforce_offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"

def _has_files(path: Path) -> bool:
    return path.is_dir() and any(p.is_file() for p in path.rglob("*"))

def validate_assets(root=ROOT):
    det = root / "assets/models/paddleocr/det"
    rec = root / "assets/models/paddleocr/rec"
    fonts = root / "assets/fonts"
    missing = [str(p) for p in (det, rec) if not _has_files(p)]
    font_files = [p for p in fonts.rglob("*") if p.suffix.lower() in {".ttf", ".otf", ".ttc"}] if fonts.exists() else []
    return {
        "ready_for_ocr": not missing,
        "missing_ocr_assets": missing,
        "local_font_count": len(font_files),
        "style_generator": "not_implemented_neural_model",
        "lama_backend": "not_available_in_strict_offline_mode",
        "network_downloads": "disabled",
    }

if __name__ == "__main__":
    enforce_offline()
    result = validate_assets()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ready_for_ocr"] else 2)
