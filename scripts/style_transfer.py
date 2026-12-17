"""Reference-conditioned deterministic rendering with adaptive glyph fitting."""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .font_detector import ranked_candidates, load_font
from .style_profile import extract_style_profile

def reference_ink_mask(reference_rgb: np.ndarray) -> np.ndarray:
    if reference_rgb.ndim != 3 or reference_rgb.shape[2] != 3:
        raise ValueError("参考区域必须是 RGB 图像")
    h,w=reference_rgb.shape[:2]
    if h<3 or w<3: raise ValueError("参考文字区域太小")
    # Estimate paper/background from the outer context ring; robust to a few border glyph pixels.
    border=np.concatenate((reference_rgb[0],reference_rgb[-1],reference_rgb[:,0],reference_rgb[:,-1]))
    bg=np.median(border.astype(np.float32),axis=0)
    distance=np.linalg.norm(reference_rgb.astype(np.float32)-bg,axis=2)
    sample=distance[distance<=np.percentile(distance,65)]
    med=float(np.median(sample)) if sample.size else 0.0
    mad=float(np.median(np.abs(sample-med))) if sample.size else 0.0
    threshold=max(9.0,med+3.2*1.4826*mad)
    mask=(distance>=threshold).astype(np.uint8)*255
    # Remove isolated compression noise, retain small Chinese dots/strokes.
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    cleaned=np.zeros_like(mask); min_area=max(2,int(h*w*0.00008))
    for idx in range(1,count):
        if stats[idx,cv2.CC_STAT_AREA]>=min_area: cleaned[labels==idx]=255
    if np.count_nonzero(cleaned)<8: raise ValueError("无法从参考区域分离文字笔画")
    return cleaned

def _measure_mask(mask):
    ys,xs=np.where(mask>0)
    if len(xs)<8: return 0,0,0.0
    d=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
    widths=d[d>0]*2
    return int(ys.max()-ys.min()+1),int(xs.max()-xs.min()+1),float(np.median(widths)) if widths.size else 0.0

def _render_candidate(text,font,bw,bh):
    box=font.getbbox(text)
    gw=max(1,box[2]-box[0]); gh=max(1,box[3]-box[1])
    canvas=Image.new("L",(gw+8,gh+8),0)
    ImageDraw.Draw(canvas).text((4-box[0],4-box[1]),text,font=font,fill=255)
    return np.asarray(canvas)

def _fit_mask(text,bounds,font_dir,initial_size,weight,profile,style_hint="sans"):
    x0,y0,x1,y1=bounds; bw=x1-x0; bh=y1-y0
    if bw<2 or bh<2: raise ValueError("目标文字框尺寸无效")
    paths=ranked_candidates(font_dir,text,weight,style_hint)
    if not paths: raise RuntimeError("没有找到覆盖替换文字全部字符的本地字体")
    # Choose the largest height-fitting font. Horizontal scaling is applied after rasterization,
    # so longer replacement strings do not force an unnecessarily tiny font size.
    best=None
    for path in paths:
        for size in range(max(8,int(initial_size*1.18)),max(7,int(initial_size*.48))-1,-1):
            try: font=ImageFont.truetype(str(path),size)
            except Exception: break
            box=font.getbbox(text); gw=box[2]-box[0]; gh=box[3]-box[1]
            if gh<=bh*.94 and gw>0:
                # Favor reference-like glyph height and stroke thickness, not filename alone.
                raw=_render_candidate(text,font,bw,bh)
                _,_,stroke=_measure_mask(raw)
                stroke_penalty=abs(stroke-profile.median_stroke_width_px)/max(1.0,profile.median_stroke_width_px)
                height_penalty=abs(gh/max(1,bh)-0.82)
                score=stroke_penalty*.55+height_penalty*.45
                if best is None or score<best[0]: best=(score,path,size,font,box,gw,gh)
                break
    if best is None: raise RuntimeError("替换文字高度无法适配原文字框；请扩大版面或缩短文字")
    _,path,size,font,box,gw,gh=best
    # Render at 3x, then scale independently in X/Y to fit. Keep height close to original
    # while allowing moderate horizontal compression/expansion.
    font3=ImageFont.truetype(str(path),size*3)
    box3=font3.getbbox(text); w3=max(1,box3[2]-box3[0]); h3=max(1,box3[3]-box3[1])
    glyph=Image.new("L",(w3+12,bh*3),0)
    ImageDraw.Draw(glyph).text((6-box3[0],max(0,(bh*3-h3)//2-box3[1])),text,font=font3,fill=255)
    target_w=max(1,int(bw*.96)); target_h=max(1,int(bh*.92))
    scale=min(target_h/max(1,h3),target_w/max(1,w3))
    # Limit compression to avoid visibly condensed Chinese glyphs; if more is needed, reduce size.
    if w3*scale < target_w*.68:
        scale=min(scale,target_w*.68/max(1,w3))
    new_w=max(1,int(w3*scale)); new_h=max(1,int(h3*scale))
    glyph=glyph.crop((0,0,w3+12,bh*3))
    glyph=glyph.resize((new_w,max(1,int(bh*3*new_h/(bh*3)))),Image.Resampling.LANCZOS)
    alpha=np.zeros((bh,bw),dtype=np.uint8)
    small=np.asarray(glyph)
    ox=max(0,(bw-small.shape[1])//2); oy=max(0,(bh-small.shape[0])//2)
    hh=min(bh,small.shape[0]); ww=min(bw,small.shape[1])
    alpha[oy:oy+hh,ox:ox+ww]=small[:hh,:ww]
    # Adjust weight toward the reference profile after scaling.
    current=cv2.distanceTransform((alpha>96).astype(np.uint8),cv2.DIST_L2,5)
    current_width=float(np.median(current[current>0])*2) if np.any(current>0) else 0
    delta=profile.median_stroke_width_px-current_width
    if abs(delta)>=1.0:
        radius=max(1,min(2,int(round(abs(delta)/2))))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1))
        binary=(alpha>96).astype(np.uint8)*255
        binary=cv2.dilate(binary,kernel,iterations=1) if delta>0 else cv2.erode(binary,kernel,iterations=1)
        alpha=cv2.GaussianBlur(binary,(3,3),0.45)
    return alpha,str(path),size,{"horizontal_scale":round(new_w/max(1,w3),3),"font_candidates_considered":len(paths)}

def render_reference_styled(background_rgb,reference_rgb,text,bounds,font_dir,initial_size,
                            weight="regular",reference_text=None,style_hint="sans"):
    ref_mask=reference_ink_mask(reference_rgb)
    profile=extract_style_profile(reference_rgb,ref_mask)
    alpha,font_path,font_size,fit_info=_fit_mask(text,bounds,font_dir,initial_size,weight,profile,style_hint)
    x0,y0,x1,y1=bounds
    out=background_rgb.copy().astype(np.float32)
    color=np.asarray(profile.foreground_rgb,dtype=np.float32)
    a=alpha.astype(np.float32)[:,:,None]/255.0
    out[y0:y1,x0:x1]=out[y0:y1,x0:x1]*(1.0-a)+color*a
    return np.clip(out,0,255).astype(np.uint8),{
        "render_mode":"reference_conditioned_heuristic",
        "font_path_content_geometry_only":font_path,
        "font_size_px":font_size,
        "font_fit":fit_info,
        "style_profile":profile.to_dict(),
        "style_generator":"heuristic_not_neural",
    }
