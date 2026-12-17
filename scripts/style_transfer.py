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

def _fit_mask(text,bounds,font_dir,initial_size,weight,profile,style_hint="sans",reference_text=None,reference_mask=None):
    x0,y0,x1,y1=bounds; bw=x1-x0; bh=y1-y0
    if bw<2 or bh<2: raise ValueError("目标文字框尺寸无效")
    paths=ranked_candidates(font_dir,text+(reference_text or ""),weight,style_hint)
    if not paths: raise RuntimeError("没有找到覆盖替换文字全部字符的本地字体")
    # Rank candidate families by how their original-text rendering resembles the observed reference.
    # Then fit the replacement using height-preserving horizontal scaling, not global shrink-to-fit.
    best=None
    for path in paths:
        for size in range(max(8,int(initial_size*1.18)),max(7,int(initial_size*.42))-1,-1):
            try: font=ImageFont.truetype(str(path),size)
            except Exception: break
            box=font.getbbox(text); gw=max(1,box[2]-box[0]); gh=max(1,box[3]-box[1])
            if gh>bh*.94: continue
            height_scale=min(1.0,(bh*.92)/max(1,gh))
            width_scale=min(1.0,(bw*.96)/max(1,gw*height_scale))
            if width_scale<.70: continue
            stroke_penalty=0.0
            if reference_text and reference_mask is not None:
                try:
                    ref_font=ImageFont.truetype(str(path),size)
                    rendered=_render_candidate(reference_text,ref_font,bw,bh)
                    _,_,candidate_stroke=_measure_mask(rendered)
                    _,_,observed_stroke=_measure_mask(reference_mask)
                    stroke_penalty=abs(candidate_stroke-observed_stroke)/max(1.0,observed_stroke)
                except Exception:
                    stroke_penalty=.25
            height_penalty=abs(gh/max(1,bh)-.82)
            compression_penalty=max(0.0,.90-width_scale)
            score=stroke_penalty*.50+height_penalty*.30+compression_penalty*.20
            if best is None or score<best[0]:
                best=(score,path,size,font,box,gw,gh,height_scale,width_scale)
    if best is None:
        raise RuntimeError("替换文字无法在原文字框内保持可读宽度；请缩短文字或扩大版面")
    _,path,size,font,box,gw,gh,height_scale,width_scale=best
    font3=ImageFont.truetype(str(path),size*3)
    box3=font3.getbbox(text); w3=max(1,box3[2]-box3[0]); h3=max(1,box3[3]-box3[1])
    glyph=Image.new("L",(w3+12,bh*3),0)
    ImageDraw.Draw(glyph).text((6-box3[0],max(0,(bh*3-h3)//2-box3[1])),text,font=font3,fill=255)
    glyph=glyph.crop((0,0,w3+12,bh*3))
    # Independent X/Y resampling preserves visual cap-height while fitting the available line width.
    new_w=max(1,int(w3*height_scale*width_scale))
    new_h=max(1,int(h3*height_scale))
    glyph=glyph.resize((new_w,new_h),Image.Resampling.LANCZOS)
    alpha=np.zeros((bh,bw),dtype=np.uint8)
    small=np.asarray(glyph)
    ox=max(0,(bw-small.shape[1])//2); oy=max(0,(bh-small.shape[0])//2)
    hh=min(bh,small.shape[0]); ww=min(bw,small.shape[1])
    alpha[oy:oy+hh,ox:ox+ww]=small[:hh,:ww]
    current=cv2.distanceTransform((alpha>96).astype(np.uint8),cv2.DIST_L2,5)
    current_width=float(np.median(current[current>0])*2) if np.any(current>0) else 0
    delta=profile.median_stroke_width_px-current_width
    if abs(delta)>=1.0:
        radius=max(1,min(2,int(round(abs(delta)/2))))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1))
        binary=(alpha>96).astype(np.uint8)*255
        binary=cv2.dilate(binary,kernel,iterations=1) if delta>0 else cv2.erode(binary,kernel,iterations=1)
        alpha=cv2.GaussianBlur(binary,(3,3),0.45)
    return alpha,str(path),size,{"horizontal_scale":round(width_scale,3),"vertical_scale":round(height_scale,3),"font_candidates_considered":len(paths)}

def render_reference_styled(background_rgb,reference_rgb,text,bounds,font_dir,initial_size,weight="regular",reference_text=None,style_hint="sans"):
    ref_mask=reference_ink_mask(reference_rgb)
    profile=extract_style_profile(reference_rgb,ref_mask)
    alpha,font_path,font_size,fit_info=_fit_mask(text,bounds,font_dir,initial_size,weight,profile,style_hint,reference_text,ref_mask)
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
