"""Two fixed-grid allocation kernels. No GPU count is read back by the scheduler."""
import torch
import triton
import triton.language as tl


@triton.jit
def _reserve(ORIG, OW, TERMS, TERM_MASK, IDS, WS, VALID,
             first, slots, nterm, width, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    k = tl.program_id(1)*BLOCK + tl.arange(0,BLOCK)
    token = tl.load(TERMS+k,k<nterm,other=0).to(tl.int32)
    r = tl.arange(0,8)
    origin = token[:,None]*8+r[None,:]
    is_expert = tl.load(ORIG+origin)==(first+expert)
    valid = tl.sum(is_expert.to(tl.int32),axis=1)>0
    weight = tl.sum(tl.where(is_expert,tl.load(OW+origin),0.),axis=1)
    out = expert*width+slots+k
    tl.store(IDS+out,token,k<nterm)
    tl.store(WS+out,weight,k<nterm)
    tl.store(VALID+out,valid,k<nterm)
    if expert==0:
        tl.store(TERM_MASK+token,1,k<nterm)


@triton.jit
def _choose(P, ORIG, OW, NOM, NW, NV, TERMS, TERM_MASK, IDS, WS, VALID,
            first, base, extra, small, large, slots, nterm, width,
            INPUT_BLOCK: tl.constexpr, OUT_BLOCK: tl.constexpr, TERM_BLOCK: tl.constexpr,
            TOP4: tl.constexpr, HAS_TERMS: tl.constexpr):
    e = tl.program_id(0)
    src = tl.program_id(1)
    n = base+(src<extra).to(tl.int32)
    cap = tl.where(src<extra,large,small)
    start = src*base+tl.minimum(src,extra)
    slot0 = src*small+tl.minimum(src,extra)*(large-small)
    if cap==0:
        return
    remaining = cap
    if HAS_TERMS:
        j = tl.arange(0,TERM_BLOCK)
        t = tl.load(TERMS+j,j<nterm,other=-1)
        mandatory = tl.load(VALID+e*width+slots+j,j<nterm,other=False)
        remaining = cap - tl.sum(((t>=start)&(t<start+n)&mandatory).to(tl.int32),axis=0)

    lane = tl.arange(0,INPUT_BLOCK)
    if TOP4:
        # Invert the floor-partitioned, disjoint nomination windows.
        active = lane<n
        token = start+lane
        slot = (((lane.to(tl.int64)+1)*cap-1)//n).to(tl.int32)
        npos = e*slots+slot0+slot
        chosen = tl.load(NV+npos,active,other=False) & (tl.load(NOM+npos,active,other=-1)==token)
    else:
        active = lane<cap
        npos = e*slots+slot0+lane
        token = tl.load(NOM+npos,active,other=0).to(tl.int32)
        chosen = tl.load(NV+npos,active,other=False)
    priority = chosen.to(tl.int32)
    if TOP4:
        for rank in tl.static_range(4):
            match = tl.load(ORIG+token*8+rank,active,other=-1)==first+e
            priority = tl.where(match,5-rank,priority)
    if HAS_TERMS:
        ordinary = ~tl.load(TERM_MASK+token,active,other=False)
        active = active & ordinary
    # Positive FP32 probability bits have the same ordering as their values.
    # Source-relative row ID breaks ties without perturbing distinct probabilities.
    p = tl.load(P+token*128+(first+e),active,other=0.)
    row = token-start
    key = ((priority.to(tl.uint64)<<56) |
           (p.to(tl.uint32,bitcast=True).to(tl.uint64)<<24) |
           ((0xffffff-row).to(tl.uint64)&0xffffff))
    keys = tl.where(active & (priority>0),key,0)
    if OUT_BLOCK == 1:
        # Keep the one winning key as a one-lane vector for subsequent stores.
        winners = tl.full((1,), 0, tl.uint64) + tl.max(keys, axis=0)
    else:
        winners = tl.topk(keys,OUT_BLOCK)
    j = tl.arange(0,OUT_BLOCK)
    kept = (j<remaining)&(winners!=0)
    picked = 0xffffff-(winners&0xffffff).to(tl.int32)
    picked = tl.where(kept,picked,0)
    token_out = start+picked
    pos = (((picked.to(tl.int64)+1)*cap-1)//n).to(tl.int32)
    weight = tl.load(NW+e*slots+slot0+pos,kept,other=0.)
    if TOP4:
        for rank in tl.static_range(4):
            match = tl.load(ORIG+token_out*8+rank,kept,other=-1)==first+e
            weight = tl.where(match,tl.load(OW+token_out*8+rank,kept,other=0.),weight)
    out = e*width+slot0+j
    tl.store(IDS+out,token_out,j<cap)
    tl.store(WS+out,weight,j<cap)
    tl.store(VALID+out,kept,j<cap)


def allocate(probs,ids,ws,nominations,terms,first,local,world,geometry,prefer_top4):
    base, extra, small, large, slots, _ = geometry
    if max(base+bool(extra),len(terms)) > 32768:
        raise ValueError("Protected router supports up to 32768 token rows per source and terminal list")
    width = slots+len(terms)
    shape = (local,width)
    out_ids = torch.empty(shape,dtype=torch.long,device=probs.device)
    out_ws = torch.empty(shape,dtype=torch.float32,device=probs.device)
    valid = torch.empty(shape,dtype=torch.bool,device=probs.device)
    flags = torch.zeros(len(probs) if len(terms) else 1,dtype=torch.bool,device=probs.device)
    if len(terms):
        _reserve[(local,triton.cdiv(len(terms),16))](ids,ws,terms,flags,out_ids,out_ws,valid,
                first,slots,len(terms),width,16)
    if slots:
        top = triton.next_power_of_2(max(small,large))
        block = triton.next_power_of_2(base+bool(extra)) if prefer_top4 else top
        _choose[(local,world)](probs,ids,ws,*nominations,terms,flags,out_ids,out_ws,valid,
            first,base,extra,small,large,slots,len(terms),width,block,top,
            triton.next_power_of_2(max(len(terms),1)),prefer_top4,bool(len(terms)),num_warps=8)
    return out_ids,out_ws,valid
