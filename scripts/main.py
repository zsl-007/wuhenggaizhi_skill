import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
from .image_io import load_image,save_image
from .ocr_engine import LocalPaddleOCR
from .text_analyzer import polygon_bounds,analyze
from .background_cleaner import make_mask,repair
from .text_renderer import render
from .style_transfer import render_reference_styled

def single(s,label):
 if not s or not s.strip(): raise ValueError(f"{label}不能为空")
 if "\n" in s or "\r" in s: raise ValueError(f"第一版仅支持单行文字：{label}")
 return s.strip()

def padded_reference(rgb,bounds,padding_ratio=.22):
 x0,y0,x1,y1=bounds; h,w=rgb.shape[:2]
 pad_x=max(3,int((x1-x0)*padding_ratio)); pad_y=max(3,int((y1-y0)*padding_ratio))
 return rgb[max(0,y0-pad_y):min(h,y1+pad_y),max(0,x0-pad_x):min(w,x1+pad_x)].copy()

def run(a):
 target=single(a.target,"待改文字"); replacement=single(a.replacement,"替换文字")
 im,fmt,src=load_image(a.input); size=im.size; rgba=im.mode=="RGBA"; rgb=np.asarray(im.convert("RGB"))
 scale=2 if max(rgb.shape[:2])<1400 else 1
 infer=cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) if scale!=1 else rgb
 ocr=LocalPaddleOCR(device=a.device,model_root=a.ocr_model_dir)
 lines=ocr.recognize(cv2.cvtColor(infer,cv2.COLOR_RGB2BGR))
 matches=[(line,np.asarray(line.polygon,dtype=np.float32)/scale) for line in lines if line.text.strip()==target]
 if not matches:
  near=[x.text for x in lines if target in x.text or x.text in target]
  raise ValueError(f"未找到待修改文字：{target}"+(f"；相近识别结果：{near[:5]}" if near else ""))
 if len(matches)>1: raise ValueError("待修改文字出现多处，无法安全确定目标："+str([polygon_bounds(p,size) for _,p in matches]))
 line,poly=matches[0]
 if line.score<a.min_ocr_confidence: raise ValueError(f"OCR 置信度过低：{line.score:.3f}")
 bounds=polygon_bounds(poly,size); color,height,weight=analyze(im,bounds)
 reference=padded_reference(rgb,bounds)
 mask=make_mask(rgb,poly,a.mask_dilation); clean=repair(rgb,mask,a.inpaint_radius,a.inpaint_engine)
 if a.render_mode=="reference":
  styled,info=render_reference_styled(clean,reference,replacement,bounds,a.font_dir,max(8,int(height*1.12)),weight,reference_text=target)
  from PIL import Image
  out=Image.fromarray(styled)
 else:
  out,info=render(clean,replacement,bounds,color,a.font_dir,max(8,int(height*1.12)),weight)
  info["render_mode"]="legacy_font_fallback"
 if rgba:
  out=out.convert("RGBA"); out.putalpha(im.getchannel("A"))
 if out.size!=size: raise RuntimeError("输出分辨率异常")
 dest=a.output or str(src.with_name(src.stem+"_edited"+src.suffix)); save_image(out,dest,fmt)
 report={"input":str(src),"output":dest,"format":fmt,"image_size":list(size),"target":target,"replacement":replacement,"ocr_confidence":line.score,"bounds_xyxy":list(bounds),"polygon":poly.round(2).tolist(),"estimated_color_rgb":list(color),"estimated_glyph_height_px":height,"estimated_weight":weight,**info,"notes":["reference 模式为确定性视觉特征迁移，不是神经字形生成模型。","hybrid 使用 Telea 与 Navier-Stokes 混合修复，不是深度学习修复模型。","复杂纹理、渐变或文字覆盖图形时请人工复核。"]}
 Path(a.report or dest+".report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
 return report

def main():
 p=argparse.ArgumentParser(description="本地无痕改字")
 p.add_argument("--input",required=True); p.add_argument("--target",required=True); p.add_argument("--replacement",required=True)
 p.add_argument("--output"); p.add_argument("--report"); p.add_argument("--font-dir",default="assets/fonts")
 p.add_argument("--ocr-model-dir",default="assets/models/paddleocr"); p.add_argument("--device",default="gpu:0")
 p.add_argument("--render-mode",choices=["reference","legacy"],default="reference")
 p.add_argument("--min-ocr-confidence",type=float,default=.55); p.add_argument("--inpaint-radius",type=float,default=3); p.add_argument("--mask-dilation",type=int,default=2); p.add_argument("--inpaint-engine",choices=["opencv","lama","hybrid"],default="hybrid")
 a=p.parse_args()
 try: print(json.dumps({"ok":True,**run(a)},ensure_ascii=False,indent=2))
 except Exception as e: print(json.dumps({"ok":False,"error":str(e)},ensure_ascii=False),file=sys.stderr); sys.exit(2)
if __name__=="__main__": main()
