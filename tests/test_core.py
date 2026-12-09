import unittest
from scripts.main import single
from scripts.text_analyzer import polygon_bounds
class CoreTests(unittest.TestCase):
 def test_single(self): self.assertEqual(single(" 名称 ","目标"),"名称")
 def test_multiline(self):
  with self.assertRaises(ValueError): single("甲\n乙","目标")
 def test_empty(self):
  with self.assertRaises(ValueError): single(" ","目标")
 def test_bounds(self):
  self.assertEqual(polygon_bounds([[1.2,2.1],[10.2,2.1],[10.2,8.1],[1.2,8.1]],(20,20)),(1,2,11,9))
if __name__=="__main__": unittest.main()
