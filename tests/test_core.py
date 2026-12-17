import unittest
import numpy as np
from scripts.main import single,padded_reference
from scripts.text_analyzer import polygon_bounds
from scripts.style_transfer import reference_ink_mask,render_reference_styled
from scripts.background_cleaner import repair_lama,make_mask,repair_hybrid

class CoreTests(unittest.TestCase):
 def test_single(self): self.assertEqual(single(" 名称 ","目标"),"名称")
 def test_multiline(self):
  with self.assertRaises(ValueError): single("甲\n乙","目标")
 def test_empty(self):
  with self.assertRaises(ValueError): single(" ","目标")
 def test_bounds(self):
  self.assertEqual(polygon_bounds([[1.2,2.1],[10.2,2.1],[10.2,8.1],[1.2,8.1]],(20,20)),(1,2,12,10))
 def test_reference_mask(self):
  ref=np.full((40,80,3),255,np.uint8); ref[10:30,20:60]=20
  mask=reference_ink_mask(ref); self.assertGreater(np.count_nonzero(mask),100)
 def test_reference_renderer_preserves_canvas(self):
  bg=np.full((60,120,3),255,np.uint8); ref=bg[10:50,10:110].copy(); ref[15:35,25:45]=0
  result,meta=render_reference_styled(bg,ref,"A",(10,10,110,50),"assets/fonts",28,"regular")
  self.assertEqual(result.shape,bg.shape); self.assertIn("horizontal_scale",meta["font_fit"])
 def test_padded_reference(self):
  rgb=np.zeros((100,200,3),dtype=np.uint8)
  self.assertEqual(padded_reference(rgb,(50,30,100,60)).shape,(42,72,3))
 def test_mask_is_local_to_polygon(self):
  rgb=np.full((80,120,3),245,np.uint8); rgb[30:40,40:80]=20
  poly=[[40,30],[80,30],[80,40],[40,40]]
  mask=make_mask(rgb,poly)
  self.assertGreater(np.count_nonzero(mask),0)
  self.assertEqual(np.count_nonzero(mask[:20]),0)
 def test_hybrid_preserves_canvas(self):
  rgb=np.full((40,60,3),220,np.uint8); rgb[15:25,20:40]=0
  mask=np.zeros((40,60),np.uint8); mask[14:26,19:41]=255
  result=repair_hybrid(rgb,mask)
  self.assertEqual(result.shape,rgb.shape); self.assertTrue(np.isfinite(result).all())
 def test_lama_is_blocked_offline(self):
  with self.assertRaisesRegex(RuntimeError,"严格离线"):
   repair_lama(np.zeros((8,8,3),dtype=np.uint8),np.ones((8,8),dtype=np.uint8))
if __name__=="__main__": unittest.main()
