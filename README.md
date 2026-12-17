# 无痕改字 Skill

本地图片单行文字替换：OCR 定位、背景修复、参考文字视觉特征提取与风格化重绘。支持 JPG/JPEG/PNG，最大 1MB。

## NVIDIA 16GB / 全程离线部署

本仓库不包含模型权重。联网准备机上按上游许可证取得 PaddleOCR 中文检测、识别模型及运行依赖，然后通过可信离线介质复制到：
- assets/models/paddleocr/det/
- assets/models/paddleocr/rec/
- assets/fonts/（至少一款支持目标中文字符的 TTF/OTF/TTC 字体）

不要把权重直接提交 Git。联网准备机上可先准备通用依赖 wheel：

    python -m pip download -r requirements.txt -d wheelhouse

再按实际 CUDA/驱动版本下载匹配的 PaddlePaddle GPU wheel 放入 wheelhouse。将 wheelhouse、项目代码、OCR 模型和字体通过离线介质转移。离线机上执行：

    python -m pip install --no-index --find-links wheelhouse -r requirements.txt
    python -m pip install --no-index --find-links wheelhouse paddlepaddle-gpu

其中 paddlepaddle-gpu 的包名和版本须以所选 CUDA 对应的官方安装说明为准；不要照抄不匹配的版本。模型与依赖全部就位后，运行前执行：

    python -m scripts.setup_assets
    python -m scripts.offline_assets

这两个命令只检查和记录本地文件，不访问网络。OCR 模型缺失时主程序会停止并报错。PaddlePaddle GPU 包必须按实际 CUDA/驱动版本在联网准备机下载对应 wheel，再用本地 wheelhouse 安装；不要把 CPU wheel 当成 GPU 版。

## 使用

    python -m scripts.main --input input.png --target "待改文字" --replacement "替换文字" --device gpu:0

默认 --render-mode reference：从原文字区域估计墨色、笔画粗细和抗锯齿边缘，再将这些外观特征迁移到本地内容字体生成的新字形。内容字体只提供新字符结构，不要求与原字体同款。该算法是确定性视觉特征迁移，不是神经 few-shot 字体生成器。MSD-Font 仍是研究评估方向，尚未完成中文模型适配或权重集成。

## 背景修复边界

默认 OpenCV Telea。严格离线配置下 LaMa 明确禁用，因为当前 Python 包可能经 torch.hub 下载权重；程序拒绝触发该网络行为。复杂纹理、文字压线或遮挡图案需人工复核。
