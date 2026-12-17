# 无痕改字 Skill

本地图片单行文字替换：OCR 定位、背景修复、参考文字视觉特征提取与风格化重绘。支持 JPG/JPEG/PNG，最大 1MB。

## 部署目标

基准硬件 NVIDIA GPU 16GB VRAM，全程离线。模型权重不随 Git 仓库分发；须在联网准备机上按上游许可取得后复制至 assets/models/。离线机器运行前执行：

    python -m scripts.offline_assets

安装建议 Python 3.10–3.12。先按目标 CUDA 版本安装匹配的 PaddlePaddle GPU 包，再安装 requirements.txt。

    python -m venv .venv
    pip install -r requirements.txt
    python -m scripts.main --input input.png --target "待改文字" --replacement "替换文字"

## 当前风格迁移实现

默认 --render-mode reference：从原文字区域估计墨色、笔画粗细和抗锯齿边缘，再把这些特征迁移到由本地内容字体生成的替换字形上。内容字体只负责提供新字符的结构，不要求与原字体同款；程序不会尝试识别原字体名称。

这是可解释、确定性的视觉特征迁移，不是神经 few-shot font generation。MSD-Font 仍作为后续研究基线，当前没有声称已适配其中文生成器或权重。若无本地中文字体，程序明确报错，不联网下载。

可用 --render-mode legacy 选择旧版简单字体渲染。输出 JSON 报告会记录实际渲染模式和特征参数。

## 背景修复与限制

默认 OpenCV Telea；LaMa 可选本地后端，但须预先准备权重。复杂纹理、文字压线或遮挡图案需人工复核。OCR 找不到目标、重复匹配或置信度不足时必须报错，不猜测位置。
