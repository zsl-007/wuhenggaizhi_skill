---
name: 无痕改字
description: 本地识别图片单行文字，分析版式与参考文字视觉风格、修复背景并替换。支持 JPG/JPEG/PNG，最大 1MB。
---
# 无痕改字

仅处理用户有权修改的图片，不用于伪造证件或篡改正式记录。

## 严格离线部署
基准硬件 NVIDIA GPU 16GB VRAM。模型和字体通过离线介质预先放入 assets/models/ 与 assets/fonts/。python -m scripts.setup_assets 仅检查资产，不会联网下载。OCR 模型缺失时停止并报告。

## 执行
python -m scripts.main --input input.png --target "原文" --replacement "新文" --device gpu:0

默认 reference 模式会估计参考文字墨色、笔画粗细和边缘抗锯齿，再迁移到本地内容字体生成的新字形。原字体名称和原字体文件不是必要条件；本地内容字体仍用于提供新字符结构。该算法是确定性视觉特征迁移，不是神经字形生成模型。

背景修复默认 OpenCV。严格离线模式下 LaMa 暂时禁用，避免第三方包通过 torch.hub 自动下载权重。OCR 未找到目标、重复匹配、低置信度、非单行或输入不合规均报错。复杂纹理及遮挡内容必须人工检查。
