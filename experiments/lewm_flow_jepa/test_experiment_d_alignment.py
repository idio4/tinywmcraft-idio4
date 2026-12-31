"""Cross-check D's auxiliary and ordinary action alignment against B on train scenes."""
import unittest
from unittest.mock import patch
import torch

import experiment_d as d
from interaction_finetune import interaction_loss, _native_loss


class Alignment(unittest.TestCase):
    @unittest.skipUnless((d.RUNS/'dev/train/native_flow_jepa.npy').exists(),'requires worker caches')
    def test_quartet_matches_b_and_shares_noise(self):
        for name in d.MODELS:
            model,_,_=d._load_source(name)
            model.eval()
            ctx,z=d._read_model_cache(d.RUNS/'dev/train',name,'cpu')
            ctx,z=ctx[:2],z[:2]
            with torch.no_grad():
                pair,joint,parts=d.auxiliary_losses(model,name,ctx,z,3072)
                for i,key in [(0,'ab'),(2,'cd')]:
                    loss,ref=interaction_loss(model,name,ctx[:,i:i+2],z[:,i:i+2],3072)
                    torch.testing.assert_close(loss,parts[key],rtol=2e-5,atol=2e-6)
                    torch.testing.assert_close(ref['predicted_delta'],parts['predicted_effects'][:,i:i+2],
                                               atol=2e-5,rtol=2e-5)
                native=d._native_generated_loss(model,name,ctx,z,[0,1,2,3],362)
                old=_native_loss(model,name,ctx.flatten(0,1),z.flatten(0,1),362)
                torch.testing.assert_close(native,old)
                copies=ctx[:,:1].expand(-1,4,-1,-1)
                with patch.object(model,'predict',wraps=model.predict) as called:
                    same=d._predicted_effects(model,name,copies,z,3072)[0]
                    if name=='flow_jepa':
                        noise=called.call_args.kwargs['noise'].reshape(2,4,2,8,1,128)
                        self.assertTrue(torch.equal(noise,noise[:,:1,:1].expand_as(noise)))
                        self.assertFalse(torch.equal(noise[0],noise[1]))
                torch.testing.assert_close(same,same[:,:1].expand_as(same),atol=2e-5,rtol=2e-5)
