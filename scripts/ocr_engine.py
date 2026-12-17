from dataclasses import dataclass
from pathlib import Path
import os
import numpy as np

@dataclass
class OCRLine:
    text: str
    score: float
    polygon: np.ndarray

class LocalPaddleOCR:
    """PaddleOCR using explicitly provisioned local weights only."""
    def __init__(self, language="ch", device="gpu:0", model_root="assets/models/paddleocr"):
        root = Path(model_root)
        det = root / "det"
        rec = root / "rec"
        if not det.is_dir() or not rec.is_dir():
            raise RuntimeError(
                "全离线 OCR 模型缺失：需要本地目录 "
                f"{det} 和 {rec}。请先准备模型文件，程序不会联网下载。"
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        try:
            from paddleocr import PaddleOCR
        except ImportError as e:
            raise RuntimeError("请先安装匹配 CUDA 的 PaddlePaddle 和 requirements.txt 依赖") from e
        common = dict(
            lang=language,
            device=device,
            text_detection_model_dir=str(det.resolve()),
            text_recognition_model_dir=str(rec.resolve()),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        try:
            self.engine = PaddleOCR(**common)
            self.v = 3
        except TypeError:
            # PaddleOCR 2.x compatibility; only local model directories are accepted.
            self.engine = PaddleOCR(
                lang=language, use_gpu=device.startswith("gpu"),
                det_model_dir=str(det.resolve()), rec_model_dir=str(rec.resolve()),
                use_angle_cls=False, show_log=False,
            )
            self.v = 2

    def recognize(self, image):
        out = []
        if self.v == 3:
            pages = self.engine.predict(image)
            for page in pages or []:
                data = getattr(page, "json", {})
                if callable(data):
                    data = data()
                if not isinstance(data, dict):
                    data = getattr(page, "res", {}) or {}
                data = data.get("res", data)
                for t, s, p in zip(
                    data.get("rec_texts", []), data.get("rec_scores", []),
                    data.get("rec_polys", data.get("dt_polys", []))
                ):
                    a = np.asarray(p, dtype=np.float32)
                    if a.ndim == 2 and len(a) >= 4:
                        out.append(OCRLine(str(t), float(s), a[:4]))
        else:
            for page in self.engine.ocr(image, cls=False) or []:
                for item in page or []:
                    out.append(OCRLine(
                        str(item[1][0]), float(item[1][1]),
                        np.asarray(item[0], dtype=np.float32)
                    ))
        return out
