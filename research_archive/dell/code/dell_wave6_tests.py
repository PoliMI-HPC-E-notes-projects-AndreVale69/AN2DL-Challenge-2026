"""Lightweight CPU checks for KL direction, T, no softmax of probabilities and fold guard."""
import unittest,copy
import numpy as np,torch
from dell_wave6_student import loss
from dell_wave6_teacher_v2 import targets,provenance,scope,verify_targets
from dell_wave4_contract import clean
class KD(unittest.TestCase):
    def test_alpha_zero(self):
        s=torch.randn(8,10,requires_grad=True);y=torch.arange(8);v,ce,kd=loss(s,y,None,0.,4.)
        self.assertTrue(torch.equal(v,torch.nn.functional.cross_entropy(s,y)));self.assertEqual(kd.item(),0.)
    def test_kl(self):
        s=torch.randn(8,10,requires_grad=True);y=torch.arange(8);q=torch.randn(8,10).softmax(1).requires_grad_(True)
        v,ce,kl=loss(s,y,q,.7,4.);expect=16*(q.detach()*(q.detach().log()-torch.log_softmax(s/4,1))).sum(1).mean()
        self.assertTrue(torch.allclose(kl,expect,atol=2e-6));self.assertTrue(torch.allclose(v,.3*ce+.7*expect,atol=2e-6))
        v.backward();self.assertIsNone(q.grad);self.assertTrue(torch.isfinite(s.grad).all())
    def test_extreme(self):
        s=torch.tensor([[1e4,-1e4]+[0.]*8],requires_grad=True);q=torch.tensor([[0.,1.]+[0.]*8]);v,_,_=loss(s,torch.tensor([0]),q,.7,4.);v.backward();self.assertTrue(torch.isfinite(v));self.assertTrue(torch.isfinite(s.grad).all())
    def test_temperature_aggregation(self):
        l=np.zeros((1,4,10));l[0,0,0]=10;l[0,1,1]=7
        q=targets(l,4.);v=torch.tensor(l/4).softmax(-1).mean(1).numpy()
        self.assertTrue(np.allclose(q,v,atol=1e-12));self.assertFalse(np.allclose(q,torch.tensor(l.mean(1)/4).softmax(-1).numpy()))
    def test_leakage(self):
        p,c,tr,va=provenance(4);d=clean().query('fold != 0').reset_index(drop=True)
        self.assertEqual(len(tr),1779);self.assertEqual(len(va),603)
        for k,v in [('fold',3),('train_ids_sha256','wrong'),('train_count',2985)]:
            cc=copy.deepcopy(c);cc[k]=v
            with self.assertRaises(Exception):scope(4,cc,d)
        q=np.full((len(tr),10),.1);ids=tr.id.to_numpy(dtype=str);verify_targets(ids,q,tr,va)
        bad=ids.copy();bad[0]=va.id.iloc[0]
        with self.assertRaises(Exception):verify_targets(bad,q,tr,va)
        bad=ids.copy();bad[0]=ids[1]
        with self.assertRaises(Exception):verify_targets(bad,q,tr,va)
if __name__=='__main__':unittest.main(verbosity=2)
