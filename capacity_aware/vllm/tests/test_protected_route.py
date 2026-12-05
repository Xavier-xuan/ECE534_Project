import importlib.util
import unittest

import torch

from vllm_global_drop.protected_route import route_protected
from vllm_global_drop.rank_route import route_rank


def dense(logits,routes,first):
    ids,ws,valid = routes
    matrix = torch.zeros((len(logits),32),device=logits.device)
    e,s = valid.nonzero(as_tuple=True)
    rows=ids[e,s]
    assert ((rows>=0)&(rows<len(logits))).all()
    assert (rows*32+e).unique().numel() == rows.numel()
    matrix[rows,e] = ws[e,s]
    return matrix


def top8(z):
    p=z.float().softmax(-1)
    ids=z.argsort(dim=-1,descending=True,stable=True)[:,:8]
    ws=p.gather(1,ids)
    return ws/ws.sum(1,keepdim=True),ids


class ProtectedRoutes(unittest.TestCase):
    def check(self,device):
        g=torch.Generator().manual_seed(901)
        for size,gamma,nterm,k4 in ((521,.5,17,True),(267,1.5,17,False),(257,1,0,True),
                                    (63,.5,13,True),(197,1.7,197,True),
                                    (89,1,1,False),(89,1,1,True)):
            z=torch.randn((size,128),generator=g).to(torch.bfloat16)
            # Force conflicts and ties in native policy. Pass its exact order randomized
            # to check that top4 priority uses logits rather than assuming sorted IDs.
            z[:,:4] += 3
            w,ids=top8(z)
            perm=torch.tensor([6,3,5,2,7,4,0,1])
            native=w[:,perm],ids[:,perm]
            terms=torch.randperm(size,generator=g)[:nterm]
            output=[]
            for owner in range(4):
                arg=dict(first_expert=32*owner,local_experts=32,world_size=4,
                         gamma=gamma,min_weight=1/16,prefer_top4=k4)
                ref=dense(z,route_protected(z,terminal_indices=terms,original_top8=native,**arg),0)
                if device=="cuda":
                    zz=z.to(device)
                    actual=dense(zz,route_protected(zz,terminal_indices=terms.to(device),
                                 original_top8=tuple(a.to(device) for a in native),**arg),0).cpu()
                    torch.testing.assert_close(actual,ref,atol=2e-6,rtol=2e-5)
                else:
                    actual=ref
                output.append(actual)
            output=torch.cat(output,1)
            original=torch.zeros_like(output).scatter_(1,ids,w)
            torch.testing.assert_close(output[terms],original[terms])
            self.assertTrue(((output>0).sum(1)<=8).all())
            is_term=torch.zeros(size,dtype=torch.bool)
            is_term[terms]=True
            for src in torch.tensor_split(torch.arange(size),4):
                cap=int(gamma*len(src)*8/128)
                mandatory=(original[src[is_term[src]]]>0).sum(0)
                self.assertTrue(((output[src]>0).sum(0)<=mandatory.clamp_min(cap)).all())

    def test_cpu(self):
        self.check("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),"CUDA / Triton")
    def test_gpu_cpu_parity(self):
        self.check("cuda")

    def test_readout_only_preserves_existing_when_it_cannot_conflict(self):
        z=torch.randn(509,128,generator=torch.Generator().manual_seed(102))
        terms=torch.tensor([12])
        z[12,32:64]=-20.
        args=dict(first_expert=32,local_experts=32,world_size=4,gamma=1.,min_weight=1/16)
        before=dense(z,route_rank(z,**args),32)
        after=dense(z,route_protected(z,terminal_indices=terms,prefer_top4=False,**args),32)
        torch.testing.assert_close(before,after)


if __name__=="__main__":
    unittest.main()
