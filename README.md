# 无痕改字 Skill
本地图片单行文字替换：PaddleOCR 本地识别、OpenCV 背景修复、Pillow 重绘；可选 LaMa 本地修复后端。

## 安装
建议 Python 3.10–3.12：
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_assets.py
```
首次 PaddleOCR 初始化下载模型至本机缓存；首次字体设置需联网。后续图像推理离线完成。

## 使用
```bash
python -m scripts.main --input input.png --target "待改文字" --replacement "替换文字"
```
可选：`--output result.png`、`--report result.json`、`--font-dir assets/fonts`、`--inpaint-engine opencv|lama|hybrid`。
LaMa 可选安装：`pip install -r requirements-lama.txt`，首次运行需下载模型。默认 hybrid 当前采用稳定的 OpenCV Telea；复杂背景可显式指定 `--inpaint-engine lama`。

## 限制
仅支持 JPG/JPEG/PNG、最大 1MB、单行文字。普通办公文档为目标场景；复杂纹理和被文字遮挡的图案不能保证无痕恢复。字体识别为视觉近似匹配。微软雅黑、宋体、楷体仅检测系统安装版本，不打包专有字体。开源字体各自遵循上游许可证。