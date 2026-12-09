from pathlib import Path
from PIL import Image, ImageOps
MAX_BYTES=1024*1024
ALLOWED={".jpg",".jpeg",".png"}
def load_image(path):
 p=Path(path)
 if p.suffix.lower() not in ALLOWED: raise ValueError("仅支持 JPG、JPEG、PNG")
 if not p.is_file(): raise FileNotFoundError(f"图片不存在：{p}")
 if p.stat().st_size>MAX_BYTES: raise ValueError("图片超过 1MB 限制")
 try:
  with Image.open(p) as im: im.verify()
  with Image.open(p) as im:
   fmt=(im.format or p.suffix[1:]).upper()
   if fmt=="JPG": fmt="JPEG"
   return ImageOps.exif_transpose(im).copy(),fmt,p
 except Exception as e: raise ValueError(f"图片损坏或无法解码：{e}") from e
def save_image(im,path,fmt):
 p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
 if fmt=="JPEG":
  if im.mode not in ("RGB","L"):
   rgba=im.convert("RGBA"); bg=Image.new("RGBA",im.size,"white"); bg.alpha_composite(rgba); im=bg.convert("RGB")
  im.save(p,format="JPEG",quality=95,subsampling=0,optimize=True)
 elif fmt=="PNG": im.save(p,format="PNG",optimize=True)
 else: raise ValueError(f"不支持输出格式：{fmt}")
