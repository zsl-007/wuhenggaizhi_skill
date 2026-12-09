from PIL import Image,ImageDraw
from .font_detector import load_font
def render(rgb,text,bounds,color,font_dir,initial_size,weight):
 x0,y0,x1,y1=bounds; bw=x1-x0; bh=y1-y0
 chosen=None
 for size in range(max(8,int(initial_size)),max(6,int(initial_size*.45))-1,-1):
  font,path=load_font(font_dir,size,weight); box=font.getbbox(text)
  if box[2]-box[0]<=bw and box[3]-box[1]<=bh:
   chosen=(font,path,size,box); break
 if chosen is None:
  font,path=load_font(font_dir,max(6,int(initial_size*.45)),weight); chosen=(font,path,max(6,int(initial_size*.45)),font.getbbox(text))
 font,path,size,box=chosen; w=box[2]-box[0]; h=box[3]-box[1]
 im=Image.fromarray(rgb.copy()); d=ImageDraw.Draw(im)
 d.text((x0+max(0,(bw-w)//2)-box[0],y0+max(0,(bh-h)//2)-box[1]),text,font=font,fill=color)
 return im,{"font_path":path,"font_size_px":size,"rendered_width":w,"rendered_height":h}
