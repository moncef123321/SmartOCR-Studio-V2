import unittest,numpy as np
from core import metrics,map_boxes,detection_scores,preprocess
class CoreTests(unittest.TestCase):
    def test_edit(self):
        r=metrics('abc','axc'); self.assertEqual(r['substitutions'],1); self.assertAlmostEqual(r['CER'],1/3)
    def test_edit_empty(self): self.assertEqual(metrics('a','')['deletions'],1)
    def test_detection(self): self.assertEqual(detection_scores([[0,0,10,10]],[[0,0,10,10]])['F1'],1)
    def test_inverse(self): self.assertEqual(map_boxes([[0,0,20,20]],np.diag([2,2,1])),[[0,0,10,10]])
    def test_image(self):
        a=np.full((100,100,3),255,np.uint8); b,m,_=preprocess(a,'Complet'); self.assertEqual(b.shape,(100,100))
if __name__=='__main__': unittest.main()
