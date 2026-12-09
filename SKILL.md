---
name: 无痕改字
description: 本地识别图片单行文字，分析排版、修复背景并按原风格替换。支持 JPG/JPEG/PNG，最大 1MB。
---
# 无痕改字
用户提供图片、待改文字和替换文字时调用。仅用于用户有权修改的图片，不得用于伪造证件或篡改正式记录。
安装：`pip install -r requirements.txt`，首次联网运行 `python scripts/setup_assets.py`。
执行：`python -m scripts.main --input input.png --target "原文" --replacement "新文"`。
流程：本地 PaddleOCR 检测单行文字并唯一匹配；分析文字区域、颜色和高度；系统字体优先，其次本地免费字体；OpenCV Telea 修复背景；Pillow 在原文本框内绘制替换文字，超宽时自动缩小字号；输出原格式和分辨率并生成 JSON 报告。
可选 LaMa：`pip install -r requirements-lama.txt`，然后添加 `--inpaint-engine lama`。默认 hybrid 采取保守策略使用 OpenCV；复杂背景由用户明确选择 LaMa，避免静默引入大模型结果。
首次下载模型和字体需要联网，后续处理完全本地。复杂纹理、文字覆盖线条时无法保证像素级无痕，需人工检查。OCR 失败、目标不存在、多处匹配、低置信度、非单行或输入不合规均报错，不猜测位置。