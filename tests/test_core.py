import unittest
import numpy as np
from scripts.main import single
from scripts.text_analyzer import polygon_bounds
from scripts.style_transfer import reference_ink_mask, render_reference_styled
class CoreTests(unittest.TestCase):
 def test_single(self): self.assertEqual(single(" 名称 ","目标"),"名称")
 def test_multiline(self):
  with self.assertRaises(ValueError): single("甲\n乙","目标")
 def test_empty(self):
  with self.assertRaises(ValueError): single(" ","目标")
 def test_bounds(self):
  self.assertEqual(polygon_bounds([[1.2,2.1],[10.2,2.1],[10.2,8.1],[1.2,8.1]],(20,20)),(1,2,11,9))
 def test_reference_mask(self):
  ref=np.full((40,80,3),255,np.uint8); ref[10:30,20:60]=20
  mask=reference_ink_mask(ref)
  self.assertGreater(np.count_nonzero(mask),100)
 def test_reference_renderer_preserves_canvas(self):
  try:
   import cv2
   from scripts.style_transfer import render_reference_styled
   bg=np.full((60,120,3),255,np.uint8)
   ref=bg[10:50,10:110].copy(); ref[15:35,25:45]=0
   # Use a font available in CI; if no CJK font exists the renderer must fail clearly.
   result,meta=render_reference_styled(bg,ref,"A",(10,10,110,50),"assets/fonts",28,"regular")
   self.assertEqual(result.shape,bg.shape)
   self.assertEqual(meta["style_generator"],"heuristic_not_neural")
  except RuntimeError as e:
   self.assertIn("字体",str(e))
if __name__=="__main__": unittest.main()
