"""Exhaustive CLI dispatch contract plus geometry transform smoke tests (CPU only)."""
import unittest,contextlib,io
from unittest.mock import patch
import w10_geom as g
class TestGeometry(unittest.TestCase):
    def test_all_dispatch(self):
        # Every legal arm/seed/fold/mode, both documented and historical syntax.
        for a in g.supported_arms():
            for s in (42,44):
                for f in (1,2,3,4):
                    for mode in ('clean','full'):
                        for prefix in ([],['evaluate']):
                            with patch.object(g,'evaluate',return_value='ok') as mock:
                                self.assertEqual(g.main(prefix+[a,str(s),str(f),mode]),'ok')
                                mock.assert_called_once_with(a,s,f,mode=='full')
                    with patch.object(g,'evaluate') as mock:
                        g.main([a,str(s),str(f)]);mock.assert_called_once_with(a,s,f,False)
            with patch.object(g,'aggregate') as mock:g.main(['aggregate',a]);mock.assert_called_once_with(a)
    def test_invalid(self):
        for args in ([],['D','42','0'],['D','43','1'],['bad','42','1'],['D','42','1','bad'],['D','42'],['aggregate']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):g.parse_cli(args)
    def test_transform_matrix(self):
        import numpy as np,torch
        # Check every corruption dispatch for N0/N2 and both full/clean modes,
        # with the model and I/O boundary mocked, without using reserved data.
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import pandas as pd
        for a,norm in [('A','N0'),('B','N2'),('C','N0'),('D','N2')]+[(x,'N2') for x in g.supported_arms() if x not in g.ARMS]:
            for full in (False,True):
                with TemporaryDirectory() as tmp:
                    x=np.zeros((2,3,8,8),np.float32);p=np.full((2,10),.1);v=pd.DataFrame({'label':[0,1]})
                    with patch.object(g,'O',Path(tmp)),patch.object(g,'network',return_value=(None,{'config':{'arch':a,'norm':norm},'checkpoint_sha256':'mock'})),patch.object(g,'members',return_value=(None,v)),patch.object(g,'sha',return_value='mock'),patch.object(g.fit9,'thermal_ok'),patch.object(g,'rendered',return_value=x) as render,patch.object(g,'predict',return_value=p),patch.object(g,'load',return_value={c:p for c in g.BENCH}),patch.object(g,'tta',return_value=({i:p for i in range(16)},{'ordinary':p},{})),patch.object(g,'profile',return_value={}),patch.object(g,'save_probs'),patch.object(g,'write'):
                        q=g.evaluate(a,42,1,full)
                        self.assertEqual(set(q['conditions']),set(g.BENCH if full else ['identity']))
                        self.assertEqual(len(q['translation']),12)
                        self.assertEqual([call.args for call in render.call_args_list],[(norm,1,c) for c in (g.BENCH if full else ['identity'])])
        # Real tensor rotation/translation, all predeclared normalized-space transforms.
        x=torch.arange(64,dtype=torch.float32).reshape(1,1,8,8)
        for angle in range(16):self.assertEqual(g.M.spatial(x,22.5*angle).shape,x.shape)
        for n in (2,4,8):
            for dx,dy in ((n,0),(-n,0),(0,n),(0,-n)):
                z=g.shifted(x,dx,dy);self.assertEqual(z.shape,x.shape)
                if dx>0:self.assertTrue((z[...,:dx]==0).all())
                if dy>0:self.assertTrue((z[...,:dy,:]==0).all())
                if dx<0:self.assertTrue((z[...,dx:]==0).all())
                if dy<0:self.assertTrue((z[...,dy:,:]==0).all())
if __name__=='__main__':unittest.main(verbosity=2)
