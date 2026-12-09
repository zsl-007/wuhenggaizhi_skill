import numpy as np
def polygon_bounds(poly,size):
 w,h=size; p=np.asarray(poly)
 x0=max(0,int(np.floor(p[:,0].min()))); y0=max(0,int(np.floor(p[:,1].min())))
 x1=min(w,int(np.ceil(p[:,0].max()))+1); y1=min(h,int(np.ceil(p[:,1].max()))+1)
 if x1<=x0 or y1<=y0: raise ValueError("OCR 返回无效文字区域")
 return x0,y0,x1,y1
def analyze(image,bounds):
 a=np.asarray(image.convert("RGB")); x0,y0,x1,y1=bounds; c=a[y0:y1,x0:x1]
 if c.size==0: raise ValueError("文字区域为空")
 border=np.concatenate([c[0],c[-1],c[:,0],c[:,-1]])
 bg=np.median(border,axis=0); d=np.linalg.norm(c.astype(float)-bg,axis=2)
 ink=c[d>=max(18,float(np.percentile(d,65)))]
 color=tuple(int(x) for x in (np.median(ink,axis=0) if len(ink) else np.median(c.reshape(-1,3),axis=0)))
 mask=np.linalg.norm(c.astype(float)-np.array(color),axis=2)<95
 ys,xs=np.where(mask)
 height=max(1,int(ys.max()-ys.min()+1)) if len(ys) else y1-y0
 weight="bold" if mask.mean()>0.24 else "regular"
 return color,height,weight
