# 无痕改字 Skill

本地图片单行文字替换：OCR 定位、背景修复、文字视觉特征提取与替换渲染。输入 JPG/JPEG/PNG，最大 1MB。

## 部署目标

基准硬件为 NVIDIA GPU 16GB VRAM，全程离线。模型权重不随 Git 仓库分发；须在联网准备机上按上游许可取得后复制至 assets/models/。离线机器运行前执行：

    python -m scripts.offline_assets

该检查不会下载模型。缺少 OCR 本地模型时会报错。PaddleOCR 本地模型目录与具体版本的加载适配仍需在目标 CUDA 环境验收。

## 安装与使用

建议 Python 3.10–3.12。先按目标 CUDA 版本安装匹配的 PaddlePaddle GPU 包，再安装项目依赖：

    python -m venv .venv
    pip install -r requirements.txt
    python -m scripts.main --input input.png --target "待改文字" --replacement "替换文字"

## 新版风格方案

不再把识别原字体名称并下载同款字体作为关键路径。新增 scripts/style_profile.py，从参考文字区域测量前景色、笔画宽度、字面尺寸、边缘密度和对比度，作为少样本字形生成器的条件特征。

研究基线优先评估 MSD-Font（CVPR 2024）。它是 few-shot font generation 研究，不是可直接套用到任意图片的现成插件；模型结构、中文字符集、权重来源、推理显存和照片域效果都必须验证。当前提交建立特征提取和离线资产约定，尚未完成神经字形生成。字体渲染仍保留为回退路径。

默认 OpenCV Telea；LaMa 作为可选本地修复模型。复杂纹理、文字压线或遮挡图案时需人工复核。OCR 找不到目标、重复匹配或置信度不足时必须报错，不猜测位置。
