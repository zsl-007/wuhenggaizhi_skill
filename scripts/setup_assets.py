from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"assets/fonts"
ASSETS=[
("LXGWWenKai-Regular.ttf","https://github.com/lxgw/LxgwWenKai/raw/refs/heads/main/fonts/TTF/LXGWWenKai-Regular.ttf","LXGW WenKai","https://github.com/lxgw/LxgwWenKai/blob/main/OFL.txt"),
("SourceHanSansSC-VF.otf","https://github.com/adobe-fonts/source-han-sans/raw/refs/heads/release/Variable/OTF/SourceHanSansSC-VF.otf","Source Han Sans SC","https://github.com/adobe-fonts/source-han-sans/blob/release/LICENSE.txt"),
("SourceHanSerifSC-VF.otf","https://github.com/adobe-fonts/source-han-serif/raw/refs/heads/release/Variable/OTF/SourceHanSerifSC-VF.otf","Source Han Serif SC","https://github.com/adobe-fonts/source-han-serif/blob/release/LICENSE.txt")]
def main():
 OUT.mkdir(parents=True,exist_ok=True); manifest=[]
 for name,url,family,license_url in ASSETS:
  p=OUT/name; status="present"
  if not p.exists():
   try:
    req=Request(url,headers={"User-Agent":"wuhenggaizhi-skill"})
    with urlopen(req,timeout=90) as r: data=r.read()
    if len(data)<10000: raise RuntimeError("download too small")
    p.write_bytes(data); status="downloaded"
   except Exception as e: status=f"failed: {e}"
  digest=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
  manifest.append({"file":name,"family":family,"license_url":license_url,"sha256":digest,"status":status})
  print(f"{family}: {status}")
 (OUT/"font_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
 if not any(x["sha256"] for x in manifest): raise SystemExit("字体下载失败；请检查网络或手动安装授权字体")
if __name__=="__main__": main()
