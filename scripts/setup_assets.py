"""Offline asset check only. No HTTP requests or model/font downloads."""
from pathlib import Path
import json
from .offline_assets import ROOT, enforce_offline, validate_assets

def main():
    enforce_offline()
    result = validate_assets()
    manifest = {
        "mode": "offline_only",
        "fonts": sorted(
            str(p.relative_to(ROOT)) for p in (ROOT / "assets/fonts").rglob("*")
            if p.suffix.lower() in {".ttf", ".otf", ".ttc"}
        ) if (ROOT / "assets/fonts").exists() else [],
        "model_validation": result,
    }
    out = ROOT / "assets" / "offline_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if not result["ready_for_ocr"]:
        raise SystemExit("离线 OCR 模型未准备齐全；请按 assets/models/README.md 从本地介质拷贝模型。")

if __name__ == "__main__":
    main()
