import unittest
import numpy as np
from experiment_d_metrics import contrasts, measures, summarize, effects, weights


class TestD(unittest.TestCase):
    def test_baselines(self):
        real = np.zeros((4,4,2))
        real[:,0,0]=[1,2,3,4]
        tool = real.copy()
        tool[:,2]=real[:,0]
        w = weights(np.array(['NE','NE','ES','SN']))
        np.testing.assert_allclose(w[:,0]+w[:,1],.5)
        for p,expected in [(real,100),(tool,0),(real*0,0)]:
            result=summarize(measures(contrasts(real),contrasts(p)),w)
            np.testing.assert_allclose(result['J_pct'],expected)
        zero=contrasts(real*0)
        self.assertTrue(np.isnan(summarize(measures(zero,zero),w)['J_pct']).all())

    def test_paired_draws(self):
        x=np.zeros((1,4,2,2,1))
        x[0,0,1,:,0]=[5,-3]
        self.assertEqual(contrasts(effects(x))['J'].item(),1)

    def test_seed_pairing_and_raw_differences(self):
        from experiment_d_metrics import aggregate, SEEDS
        real=np.zeros((4,4,2))
        real[:,0,0]=[1,2,3,4]
        predictions={('D1',s):real*0 for s in SEEDS}
        predictions.update({('D3',s):real*v for s,v in zip(SEEDS,[0,1,1])})
        _,rows=aggregate('test','test2',np.arange(4),np.array(['EN','EN','NS','NS']),
                         np.zeros(4,bool),real,predictions,real[:,0].mean(0))
        values={r['seed']:r['value'] for r in rows if r['arm']=='D3-D1'
                and r['group']=='test2' and r['metric']=='J_pct'}
        np.testing.assert_allclose([values[s] for s in [*SEEDS,'mean']],[0,100,100,200/3])
