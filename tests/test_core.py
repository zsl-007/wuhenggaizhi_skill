import unittest
import numpy as np
from scripts.main import single
from scripts.text_analyzer import polygon_bounds
from scripts.style_transfer import reference_ink_mask, render_reference_styled
from scripts.background_cleaner import repair_lama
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
  mask=reference_ink_mask(ref)
  self.assertGreater(np.count_nonzero(mask),100)
 def test_reference_renderer_preserves_canvas(self):
  bg=np.full((60,120,3),255,np.uint8)
  ref=bg[10:50,10:110].copy(); ref[15:35,25:45]=0
  result,meta=render_reference_styled(bg,ref,"A",(10,10,110,50),"assets/fonts",28,"regular")
  self.assertEqual(result.shape,bg.shape)
  self.assertEqual(meta["style_generator"],"heuristic_not_neural")
 def test_lama_is_blocked_offline(self):
  with self.assertRaisesRegex(RuntimeError,"严格离线"):
   repair_lama(np.zeros((8,8,3),dtype=np.uint8),np.ones((8,8),dtype=np.uint8))
if __name__=="__main__": unittest.main()
