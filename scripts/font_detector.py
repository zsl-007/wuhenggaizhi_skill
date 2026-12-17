"""Offline Chinese font discovery and visual-metric-aware ranking."""
from pathlib import Path
import os
from functools import lru_cache

EXT={".ttf",".otf",".ttc"}
PREFERRED=("microsoft yahei","微软雅黑","source han sans","思源黑体","noto sans cjk","notosanssc","wqy","文泉驿")
SANS=("sans","hei","黑体","雅黑","gothic","noto sans","source han")
SERIF=("serif","song","宋体","明朝","ming","仿宋")
BOLD=("bold","heavy","black","semibold","demibold","粗","黑体")

def candidates(font_dir):
    roots=[]
    if os.name=="nt":
        roots=[Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"]
    else:
        roots=[Path("/usr/share/fonts"),Path("/usr/local/share/fonts"),Path.home()/".fonts",
               Path.home()/".local/share/fonts",Path("/System/Library/Fonts"),Path("/Library/Fonts")]
    found={str(p.resolve()):p for r in roots if r.exists() for p in r.rglob("*") if p.suffix.lower() in EXT}
    local=Path(font_dir)
    if local.exists():
        for p in local.rglob("*"):
            if p.suffix.lower() in EXT: found[str(p.resolve())]=p
    return sorted(found.values(),key=lambda p:str(p).lower())

@lru_cache(maxsize=1024)
def _font_metadata(path):
    try:
        from fontTools.ttLib import TTFont, TTCollection
        fonts=TTCollection(str(path),lazy=True).fonts if Path(path).suffix.lower()==".ttc" else [TTFont(str(path),lazy=True)]
        names=[]
        for f in fonts:
            if "name" in f:
                for n in f["name"].names:
                    if n.nameID in (1,2,4,6,16,17):
                        try: names.append(n.toUnicode().lower())
                        except Exception: pass
        return " ".join(names)
    except Exception:
        return Path(path).stem.lower()

@lru_cache(maxsize=1024)
def _supports(path,text):
    if not text: return True
    try:
        from fontTools.ttLib import TTFont, TTCollection
        fonts=TTCollection(str(path),lazy=True).fonts if Path(path).suffix.lower()==".ttc" else [TTFont(str(path),lazy=True)]
        available=set()
        for font in fonts:
            for table in font["cmap"].tables:
                if table.isUnicode(): available.update(table.cmap.keys())
        return all(ord(ch) in available for ch in text if not ch.isspace())
    except Exception:
        return False

def ranked_candidates(font_dir,text,weight="regular",style_hint="sans"):
    paths=[p for p in candidates(font_dir) if _supports(str(p),text)]
    def score(p):
        name=_font_metadata(str(p))
        s=0
        if any(x in name for x in PREFERRED): s-=8
        if style_hint=="sans":
            s-=5 if any(x in name for x in SANS) else 0
            s+=5 if any(x in name for x in SERIF) else 0
        elif style_hint=="serif":
            s-=5 if any(x in name for x in SERIF) else 0
            s+=5 if any(x in name for x in SANS) else 0
        is_bold=any(x in name for x in BOLD)
        if weight=="bold": s+=0 if is_bold else 2
        else: s+=2 if is_bold else 0
        return (s,str(p).lower())
    return sorted(paths,key=score)

def load_font(font_dir,size,weight="regular",text=None,style_hint="sans"):
    from PIL import ImageFont
    paths=ranked_candidates(font_dir,text or "",weight,style_hint)
    for p in paths:
        try: return ImageFont.truetype(str(p),size),str(p)
        except Exception: continue
    if text:
        raise RuntimeError("未找到覆盖全部替换字符的本地字体；请把已授权的中文 TTF/OTF/TTC 放入 assets/fonts")
    return ImageFont.load_default(),"Pillow default"
