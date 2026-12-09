from pathlib import Path
import os
EXT={".ttf",".otf",".ttc"}
def candidates(font_dir):
 roots=[]
 if os.name=="nt": roots=[Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"]
 else: roots=[Path("/usr/share/fonts"),Path("/usr/local/share/fonts"),Path.home()/".fonts",Path.home()/".local/share/fonts",Path("/System/Library/Fonts"),Path("/Library/Fonts")]
 system=[p for r in roots if r.exists() for p in r.rglob("*") if p.suffix.lower() in EXT]
 local=[p for p in Path(font_dir).rglob("*") if p.suffix.lower() in EXT] if Path(font_dir).exists() else []
 priority=("msyh","microsoftyahei","simsun","simkai","sourcehansans","notosanssc")
 return sorted(system,key=lambda p:(0 if any(x in p.name.lower() for x in priority) else 1,str(p)))+sorted(local)
def load_font(font_dir,size,weight="regular"):
 from PIL import ImageFont
 paths=candidates(font_dir)
 paths.sort(key=lambda p:(0 if (weight=="bold" and any(x in p.name.lower() for x in ("bold","heavy"))) else 1,str(p)))
 for p in paths:
  try: return ImageFont.truetype(str(p),size),str(p)
  except Exception: pass
 return ImageFont.load_default(),"Pillow default"
