import unittest
import numpy as np
import uco48_reconstruct as u

class TestReconstruction(unittest.TestCase):
    def test_exact_rank_three(self):
        rng=np.random.default_rng(5)
        a=rng.normal(size=(400,3));b=rng.normal(size=(3,48))
        y=500+a@b
        valid,c,d,x,eig,r=u.reconstruct(y)
        self.assertEqual(r["electrical_distance_rank"],3)
        self.assertAlmostEqual(r["three_dimensional_inertia_fraction"],1.,places=9)
        self.assertLess(r["three_dimensional_relative_stress"],1e-6)
    def test_constant_channels(self):
        t=np.arange(20.)
        y=np.tile(t[:,None],(1,48));y[:,0]=100;y[:,1]=1023
        v,c,d,x,eig,r=u.reconstruct(y)
        self.assertEqual(r["constant_channels"],[1,2])
        self.assertTrue(np.isnan(x[0]).all())
        self.assertTrue(np.isnan(c[1]).all())
        self.assertEqual(v.sum(),46)
    def test_all_constant(self):
        v,c,d,x,eig,r=u.reconstruct(np.zeros((100,48)))
        self.assertEqual(r["active_channels"],0)
        self.assertIsNone(r["three_dimensional_relative_stress"])
        self.assertEqual(u.edges(d,v,2),[])
    def test_distance_formula(self):
        rng=np.random.default_rng(9)
        y=rng.normal(size=(64,48))
        valid,c,d=u.correlation(y)
        self.assertAlmostEqual(d[0,1]**2,2*(1-c[0,1]))
        self.assertTrue(np.allclose(d,d.T));self.assertTrue(np.allclose(np.diag(d),0))
    def test_rotation_invariance(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(48,3));q=np.linalg.qr(rng.normal(size=(3,3)))[0]
        np.testing.assert_allclose(u.distances(x),u.distances(x@q+3),atol=1e-12)
    def test_split(self):
        t=np.linspace(0,10,400)
        v=np.column_stack([np.sin(2*np.pi*t),np.sin(4*np.pi*t),np.cos(6*np.pi*t)])
        y=500+v@np.random.default_rng(12).normal(size=(3,48))
        r=u.reconstruct(y)[-1]["split_half_repeatability"]
        self.assertGreater(r["pair_distance_pearson"],.99)
if __name__=="__main__":unittest.main()
