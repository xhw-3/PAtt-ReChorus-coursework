"""Numerical and causal invariants of the adapted probability attention."""
import argparse
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ReChorus/src'))
from models.sequential.PAtt import PAtt, PAttBlock, pair_determinants, probabilistic_logits
from helpers.BaseRunner import BaseRunner


class ProbabilityAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_vectorized_determinants_match_explicit_submatrices(self):
        q=torch.randn(2,5,7,dtype=torch.float64).square()
        kernel=q@q.transpose(1,2)
        actual=pair_determinants(kernel)
        expected=torch.empty_like(actual)
        for i in range(5):
            for j in range(5):
                sub=kernel[:,[i,j]][:,:,[i,j]] + 1e-5*torch.eye(2,dtype=q.dtype)
                expected[:,i,j]=torch.linalg.det(sub)
        torch.testing.assert_close(actual,expected,atol=1e-9,rtol=1e-9)

    def test_normalizer_matches_unique_pairs(self):
        q=torch.randn(1,4,6,dtype=torch.float64).square()
        kernel=q@q.transpose(1,2)
        det=pair_determinants(kernel)
        logits=probabilistic_logits(kernel,torch.ones(1,4,dtype=torch.bool))
        normalizer=sum(det[0,i,j] for i in range(4) for j in range(i))
        expected=-(det[0,-1]/normalizer)
        expected[-1]-=kernel[0,-1,-1]
        torch.testing.assert_close(logits[0,-1],expected)

    def test_no_future_leakage_even_with_multiple_blocks(self):
        layers=torch.nn.ModuleList([PAttBlock(8,0) for _ in range(2)]).eval()
        x=torch.randn(2,5,8)
        y=x.clone(); y[:,3:]=torch.randn(2,2,8)*3
        valid=torch.ones(2,5,dtype=torch.bool)
        for block in layers:
            x,y=block(x,valid),block(y,valid)
        torch.testing.assert_close(x[:,:3],y[:,:3])

    def test_padding_does_not_change_real_outputs(self):
        block=PAttBlock(8,0).eval()
        x=torch.randn(1,3,8)
        padded=torch.cat([x,torch.randn(1,2,8)*100],dim=1)
        a=block(x,torch.ones(1,3,dtype=torch.bool))
        b=block(padded,torch.tensor([[True,True,True,False,False]]))
        torch.testing.assert_close(a,b[:,:3])
        torch.testing.assert_close(b[:,3:],torch.zeros_like(b[:,3:]))

    def test_singleton_batch_length_one_and_gradients(self):
        p=PAtt.parse_model_args(argparse.ArgumentParser())
        args=p.parse_args([]); args.device=torch.device('cpu'); args.dropout=0
        model=PAtt(args,SimpleNamespace(n_items=20,n_users=4))
        out=model({'history_items':torch.tensor([[1]]),'lengths':torch.tensor([1]),'item_id':torch.tensor([[2,3]])})
        loss=model.loss(out); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(out['prediction'].shape,(1,2))

    def test_metrics_include_pessimistic_ties(self):
        # ranks are 1, 2, 3 respectively (ties count against the positive).
        values=np.array([[3,2,1],[2,2,1],[1,2,3]])
        got=BaseRunner.evaluate_method(values,[1,2],['HR','NDCG'])
        self.assertAlmostEqual(got['HR@1'],1/3)
        self.assertAlmostEqual(got['HR@2'],2/3)
        self.assertAlmostEqual(got['NDCG@2'],(1+1/np.log2(3))/3)


if __name__=='__main__':
    unittest.main(verbosity=2)
