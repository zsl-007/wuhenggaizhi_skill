from pathlib import Path
import os
from functools import lru_cache
EXT={".ttf",".otf",".ttc"}
def candidates(font_dir):
 roots=[]
 if os.name=="nt": roots=[Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"]
 else: roots=[Path("/usr/share/fonts"),Path("/usr/local/share/fonts"),Path.home()/".fonts",Path.home()/".local/share/fonts",Path("/System/Library/Fonts"),Path("/Library/Fonts")]
 system=[p for r in roots if r.exists() for p in r.rglob("*") if p.suffix.lower() in EXT]
 local=[p for p in Path(font_dir).rglob("*") if p.suffix.lower() in EXT] if Path(font_dir).exists() else []
 priority=("msyh","microsoftyahei","simsun","simkai","sourcehansans","notosanssc")
 return sorted(system,key=lambda p:(0 if any(x in p.name.lower() for x in priority) else 1,str(p)))+sorted(local)
@lru_cache(maxsize=512)
def _supports(path,text):
 if not text: return True
 try:
  from fontTools.ttLib import TTFont, TTCollection
  fonts = TTCollection(str(path), lazy=True).fonts if path.suffix.lower()==".ttc" else [TTFont(str(path),lazy=True)]
  available=set()
  for font in fonts:
   for table in font["cmap"].tables:
    if table.isUnicode(): available.update(table.cmap.keys())
  return all(ord(ch) in available for ch in text if not ch.isspace())
 except Exception:
  # Unknown font containers are not assumed to support the requested script.
  return False
def load_font(font_dir,size,weight="regular",text=None):
 from PIL import ImageFont
 paths=candidates(font_dir)
 paths.sort(key=lambda p:(0 if (weight=="bold" and any(x in p.name.lower() for x in ("bold","heavy"))) else 1,str(p)))
 for p in paths:
  if not _supports(p,text): continue
  try: return ImageFont.truetype(str(p),size),str(p)
  except Exception: pass
 if text:
  raise RuntimeError("未找到覆盖全部替换字符的本地字体；请把已授权的中文 TTF/OTF/TTC 放入 assets/fonts")
 return ImageFont.load_default(),"Pillow default"
