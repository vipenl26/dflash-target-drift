"""Greedy verifier adapted from the pinned DFlash checkpoint source."""
import torch
from transformers import DynamicCache

@torch.inference_mode()
def speculative(target, draft, ids, max_new_tokens, eos, observer=None, block_observer=None):
    n=ids.shape[1]
    end=n+max_new_tokens
    block=draft.block_size
    mask=draft.config.dflash_config['mask_token_id']
    tokens=torch.full((1,end+block),mask,dtype=torch.long,device=ids.device)
    positions=torch.arange(tokens.shape[1],device=ids.device)[None]
    tc,dc=DynamicCache(),DynamicCache()
    def features(output):
        return torch.cat([output.hidden_states[i+1] for i in draft.target_layer_ids],dim=-1)
    out=target(ids,position_ids=positions[:,:n],past_key_values=tc,
               use_cache=True,logits_to_keep=1,output_hidden_states=True)
    tokens[:,:n]=ids
    tokens[:,n]=out.logits[:,-1].argmax(-1)
    hidden=features(out)
    start=n
    blocks=[]
    while start<end:
        candidates=tokens[:,start:start+block].clone()
        proposed=target.lm_head(draft(target_hidden=hidden,
            noise_embedding=target.model.embed_tokens(candidates),
            position_ids=positions[:,dc.get_seq_length():start+block],
            past_key_values=dc,use_cache=True,is_causal=False)[:,-block+1:]).argmax(-1)
        dc.crop(start)
        candidates[:,1:]=proposed
        out=target(candidates,position_ids=positions[:,start:start+block],
            past_key_values=tc,use_cache=True,output_hidden_states=True)
        posterior=out.logits.argmax(-1)
        accepted=int(candidates[:,1:].eq(posterior[:,:-1]).cumprod(-1).sum().item())
        if block_observer is not None:
            prefix=torch.cat([tokens[:,:start],candidates[:,:1]],dim=1)
            available=min(block-1,max(0,end-start-1))
            if available and not torch.isin(prefix[0,n:],eos).any():
                proposals=candidates[:,1:available+1]
                proposal_stops=torch.isin(proposals[0],eos).nonzero(as_tuple=True)[0]
                if len(proposal_stops):
                    proposals=proposals[:,:int(proposal_stops[0].item())+1]
                block_observer(prefix,proposals,out.logits[:,:proposals.shape[1]],accepted)
        if observer is not None and accepted < block-1:
            prefix=torch.cat([tokens[:,:start],candidates[:,:accepted+1]],dim=1)
            if prefix.shape[1] < end and not torch.isin(prefix[0,n:],eos).any():
                observer(prefix, candidates[0,accepted+1], out.logits[0,accepted], accepted+1)
        committed=candidates[:,:accepted+1]
        tokens[:,start:start+accepted+1]=committed
        tokens[:,start+accepted+1]=posterior[:,accepted]
        remaining=end-start
        observable=committed[:,:remaining]
        stops=torch.isin(observable[0],eos).nonzero(as_tuple=True)[0]
        visible=min(accepted+1,remaining)
        if len(stops): visible=int(stops[0].item())+1
        blocks.append(dict(accepted_draft_tokens=accepted,proposed_draft_tokens=block-1,
            committed_tokens=accepted+1,visible_committed_tokens=visible,
            censored=visible<accepted+1,first_rejection_position=(accepted+1 if accepted<block-1 else None)))
        start+=accepted+1
        tc.crop(start)
        hidden=features(out)[:,:accepted+1]
        if len(stops): break
    result=tokens[:,:min(start,end)]
    stops=torch.isin(result[0,n:],eos).nonzero(as_tuple=True)[0]
    if len(stops): result=result[:,:n+int(stops[0].item())+1]
    return result,blocks
