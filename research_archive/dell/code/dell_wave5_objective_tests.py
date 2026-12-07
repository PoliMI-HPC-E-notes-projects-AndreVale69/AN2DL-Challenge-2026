"""Lightweight analytic CPU tests for the added objectives and metric convention."""
import unittest
import numpy as np,torch
from dell_wave5_train import auxiliary,stats,nested_subsets,partition
from dell_wave2_finetune import head
from dell_wave5_cache import data
class Objectives(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42);self.h=head(False);self.c=torch.randn(5,1280,requires_grad=True);self.g=torch.randn(5,1280,requires_grad=True);self.y=torch.arange(5)
    def test_detach(self):
        for k in ('supervised','embedding','prediction','augmentation'):
            with self.subTest(k=k):
                v=auxiliary(k,self.h,self.c,self.g,self.y).mean();dc,dg=torch.autograd.grad(v,(self.c,self.g),allow_unused=True)
                self.assertIsNone(dc);self.assertTrue(torch.isfinite(dg).all().item());self.assertGreater(dg.abs().sum().item(),0.)
    def test_identical(self):
        for k in ('embedding','prediction'):
            v=auxiliary(k,self.h,self.c,self.c.clone().detach().requires_grad_(),self.y)
            self.assertLess(v.abs().max().item(),1e-6)
    def test_kl_direction(self):
        from dell_wave5_train import deterministic_logits
        with torch.no_grad():
            a=deterministic_logits(self.h,self.c).softmax(1);b=deterministic_logits(self.h,self.g).log_softmax(1)
            expect=(a*(a.log()-b)).sum(1)
        self.assertTrue(torch.allclose(auxiliary('prediction',self.h,self.c,self.g,self.y),expect,atol=1e-6))
    def test_macro_ten(self):
        y=np.zeros(5,int);p=np.eye(10)[y];self.assertAlmostEqual(stats(y,p)['macro_f1'],.1)
    def test_partition_nested(self):
        d,p=data()
        for f in (1,2,3,4):
            tr,va=partition(d,p,f);s=nested_subsets(d,tr,42)
            self.assertTrue(np.array_equal(s[1.],tr))
            self.assertTrue(set(s[.25])<=set(s[.5])<=set(s[.75])<=set(s[1.]))
if __name__=='__main__':unittest.main(verbosity=2)
