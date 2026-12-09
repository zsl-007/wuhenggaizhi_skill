import cv2
import numpy as np
def make_mask(rgb,poly,dilation=2):
 h,w=rgb.shape[:2]; pts=np.asarray(poly,dtype=np.int32).reshape((-1,1,2))
 region=np.zeros((h,w),np.uint8); cv2.fillPoly(region,[pts],255)
 x0=max(0,int(pts[:,:,0].min())-2); y0=max(0,int(pts[:,:,1].min())-2)
 x1=min(w,int(pts[:,:,0].max())+3); y1=min(h,int(pts[:,:,1].max())+3)
 crop=rgb[y0:y1,x0:x1]
 if crop.size==0: raise ValueError("文字遮罩区域为空")
 border=np.concatenate([crop[0],crop[-1],crop[:,0],crop[:,-1]])
 bg=np.median(border,axis=0); diff=np.linalg.norm(crop.astype(float)-bg,axis=2)
 local=np.zeros((h,w),np.uint8); local[y0:y1,x0:x1]=(diff>max(16,np.percentile(diff,45))).astype(np.uint8)*255
 local=cv2.dilate(local,np.ones((3,3),np.uint8),iterations=max(1,dilation))
 region=cv2.dilate(region,np.ones((5,5),np.uint8),iterations=1)
 return cv2.dilate(cv2.bitwise_and(local,region),np.ones((3,3),np.uint8),iterations=max(1,dilation))
def repair_opencv(rgb,mask,radius=3):
 if mask is None or not np.any(mask): raise ValueError("未生成有效修复遮罩")
 bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
 return cv2.cvtColor(cv2.inpaint(bgr,mask,float(radius),cv2.INPAINT_TELEA),cv2.COLOR_BGR2RGB)
def repair_lama(rgb,mask):
 """Optional local LaMa backend. Model weights are cached locally by its package."""
 try: from simple_lama_inpainting import SimpleLama
 except ImportError as e: raise RuntimeError("未安装 LaMa 可选依赖；执行 pip install -r requirements-lama.txt") from e
 from PIL import Image
 if mask is None or not np.any(mask): raise ValueError("未生成有效修复遮罩")
 result=SimpleLama()(Image.fromarray(rgb),Image.fromarray(mask))
 return np.asarray(result.convert("RGB"))
def repair(rgb,mask,radius=3,engine="opencv"):
 if engine=="lama": return repair_lama(rgb,mask)
 if engine=="opencv": return repair_opencv(rgb,mask,radius)
 if engine=="hybrid":
  # Conservative default: deterministic OpenCV first. LaMa can be selected explicitly
  # for difficult backgrounds to avoid silently changing the whole image.
  return repair_opencv(rgb,mask,radius)
 raise ValueError(f"未知修复引擎：{engine}")
