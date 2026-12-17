import unittest
import numpy as np
from .run import ARCHES,environment,run_table
import pandas as pd
from .paired_inference import COMP,A_random_reset,B_fixed_input,seed_stream,validate_inputs
from .static_evaluator import route_matrix,replace_electricity
class Zero:
    def predict(self,state,deterministic):
        assert deterministic
        return np.zeros(29,np.float32),None
class TestPaired(unittest.TestCase):
    def test_all_environments(self):
        comp=dict(zip(COMP,[.3,.04,.06,.12,.15,.03,.1,.1,.1]))
        for arch in ARCHES:
            env=environment(arch,'ACP I')
            try:
                seed_stream(42)
                a=A_random_reset(env,Zero(),comp,100.)
                seed_stream(42)
                ref,_=env.reset()
                np.testing.assert_array_equal(a['before'],ref)
                self.assertTrue(.5<=a['actual_mass']<=2.)
                for mass in [1.,100.]:
                    b=B_fixed_input(env,Zero(),comp,mass)
                    np.testing.assert_allclose(b['actual'],list(comp.values()),rtol=1e-6)
                    self.assertEqual(b['actual_mass'],mass)
                    self.assertAlmostEqual(route_matrix([list(comp.values())],[b['ip']]).sum(),1.,places=6)
            finally:env.close()
    def test_invalid_options(self):
        x=dict.fromkeys(COMP,1/9)
        for bad in [dict.fromkeys(COMP,100/9),{},dict(x,food=float('nan')),dict(x,food=-1.)]:
            with self.assertRaises(ValueError):validate_inputs(bad,1.)
        for m in [0.,-1.,float('inf')]:
            with self.assertRaises(ValueError):validate_inputs(x,m)
    def test_input_keys(self):
        row=dict(iso3='AAA',ssp='SSP1',year=2030,acp='ACP I',alignment='MA',strength=.8,policy_arch='EU',eval_arch='US',total_mass=100.,**dict.fromkeys(COMP,1/9))
        for rows in [[row,row],[dict(row,ssp='SSP4')],[dict(row,alignment='LA')],[dict(row,year=2020)],[dict(row,eval_arch=None)],[dict(row,policy_arch='unknown')],[row,dict(row,alignment='HA',strength=1.,policy_arch='JPN')]]:
            with self.assertRaises(ValueError):run_table(pd.DataFrame(rows),'B_fixed_input',42,None)
    def test_cancel(self):
        self.assertEqual(replace_electricity(-80,10,150,10,150),-80)
if __name__=='__main__':unittest.main()
