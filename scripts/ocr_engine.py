from dataclasses import dataclass
import numpy as np
@dataclass
class OCRLine:
 text:str
 score:float
 polygon:np.ndarray
class LocalPaddleOCR:
 def __init__(self,language="ch"):
  try: from paddleocr import PaddleOCR
  except ImportError as e: raise RuntimeError("请先安装 requirements.txt 中的 PaddleOCR") from e
  try:
   self.engine=PaddleOCR(device="cpu",lang=language,use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False)
   self.v=3
  except TypeError:
   self.engine=PaddleOCR(use_angle_cls=False,lang=language,use_gpu=False,show_log=False); self.v=2
 def recognize(self,image):
  out=[]
  if self.v==3:
   pages=self.engine.predict(image)
   for page in pages or []:
    data=getattr(page,"json",{})
    if callable(data): data=data()
    if not isinstance(data,dict): data=getattr(page,"res",{}) or {}
    data=data.get("res",data)
    for t,s,p in zip(data.get("rec_texts",[]),data.get("rec_scores",[]),data.get("rec_polys",data.get("dt_polys",[]))):
     a=np.asarray(p,dtype=np.float32)
     if a.ndim==2 and len(a)>=4: out.append(OCRLine(str(t),float(s),a[:4]))
  else:
   for page in self.engine.ocr(image,cls=False) or []:
    for item in page or []:
     out.append(OCRLine(str(item[1][0]),float(item[1][1]),np.asarray(item[0],dtype=np.float32)))
  return out
