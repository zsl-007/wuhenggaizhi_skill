"""Conservative text masks and offline hybrid OpenCV inpainting."""
import cv2
import numpy as np

def make_mask(rgb,poly,dilation=2):
    h,w=rgb.shape[:2]
    pts=np.asarray(poly,dtype=np.int32).reshape((-1,1,2))
    if len(pts)<3: raise ValueError("OCR 多边形无效")
    x0=max(0,int(pts[:,:,0].min())); y0=max(0,int(pts[:,:,1].min()))
    x1=min(w,int(pts[:,:,0].max())+1); y1=min(h,int(pts[:,:,1].max())+1)
    if x1<=x0 or y1<=y0: raise ValueError("文字遮罩区域为空")
    # Add a context ring so the local background estimate is not taken from the glyph box edge.
    pad=max(4,int(max(x1-x0,y1-y0)*.16))
    rx0=max(0,x0-pad); ry0=max(0,y0-pad); rx1=min(w,x1+pad); ry1=min(h,y1+pad)
    crop=rgb[ry0:ry1,rx0:rx1].astype(np.float32)
    poly_local=pts.copy(); poly_local[:,:,0]-=rx0; poly_local[:,:,1]-=ry0
    region=np.zeros(crop.shape[:2],np.uint8)
    cv2.fillPoly(region,[poly_local],255)
    # Estimate background from the outer ring; robust MAD threshold adapts to image contrast.
    ring=np.zeros_like(region); ring[:]=255
    inner=cv2.dilate(region,np.ones((9,9),np.uint8),iterations=1)
    ring[inner>0]=0
    samples=crop[ring>0]
    if len(samples)<8:
        samples=np.concatenate([crop[0],crop[-1],crop[:,0],crop[:,-1]],axis=0)
    bg=np.median(samples,axis=0)
    dist=np.linalg.norm(crop-bg,axis=2)
    ring_dist=dist[ring>0]
    med=float(np.median(ring_dist)) if ring_dist.size else 0.0
    mad=float(np.median(np.abs(ring_dist-med))) if ring_dist.size else 0.0
    threshold=max(12.0,med+3.0*1.4826*mad)
    # Include only pixels within the OCR polygon plus a small anti-alias margin.
    local=(dist>=threshold).astype(np.uint8)*255
    local=cv2.bitwise_and(local,cv2.dilate(region,np.ones((3,3),np.uint8),iterations=1))
    local=cv2.dilate(local,np.ones((3,3),np.uint8),iterations=max(1,int(dilation)))
    mask=np.zeros((h,w),np.uint8)
    mask[ry0:ry1,rx0:rx1]=local
    return mask

def repair_opencv(rgb,mask,radius=3,method=cv2.INPAINT_TELEA):
    if mask is None or not np.any(mask): raise ValueError("未生成有效修复遮罩")
    bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    fixed=cv2.inpaint(bgr,mask,float(radius),method)
    return cv2.cvtColor(fixed,cv2.COLOR_BGR2RGB)

def repair_lama(rgb,mask):
    raise RuntimeError("严格离线版本暂不启用 LaMa：尚未实现经过验证的本地 checkpoint 加载器。")

def repair_hybrid(rgb,mask,radius=3):
    """Blend Telea detail propagation and Navier-Stokes smooth continuation."""
    if mask is None or not np.any(mask): raise ValueError("未生成有效修复遮罩")
    telea=repair_opencv(rgb,mask,radius,cv2.INPAINT_TELEA).astype(np.float32)
    ns=repair_opencv(rgb,mask,max(1,radius),cv2.INPAINT_NS).astype(np.float32)
    # Prefer Telea near boundaries (less halo), NS in broad interiors (smoother gradients).
    dist=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
    maxd=max(1.0,float(dist.max()))
    weight=np.clip(dist/(maxd*.75),0,1)[:,:,None]
    blended=telea*(1.0-weight*.38)+ns*(weight*.38)
    return np.clip(blended,0,255).astype(np.uint8)

def repair(rgb,mask,radius=3,engine="opencv"):
    if engine=="lama": return repair_lama(rgb,mask)
    if engine=="opencv": return repair_opencv(rgb,mask,radius)
    if engine=="hybrid": return repair_hybrid(rgb,mask,radius)
    raise ValueError(f"未知修复引擎：{engine}")
