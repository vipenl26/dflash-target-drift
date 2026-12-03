"""DSpark drafter (Qwen3 target), inference-only port for transformers 4.57.

Adapted from DeepSpec (MIT), https://github.com/deepseek-ai/DeepSpec at
005e03b81cec38b7da6399833d609ee89a2587f2, pinned copy in third_party/deepspec:
  deepspec/modeling/dspark/qwen3/modeling.py   (attention, layer, backbone)
  deepspec/modeling/dspark/markov_head.py      (VanillaMarkov)
  deepspec/modeling/dspark/common.py           (AcceptRatePredictor, features)
  deepspec/eval/dspark/draft_ops.py            (block proposal)

Why a port: the upstream package imports Gemma 4 modules and pins
transformers 5.10.2; the project environment has transformers 4.57.6.
Only the inference path is kept (no anchors, flex masks or losses).

Differences that matter in 4.57:
  * The checkpoint config stores rope_theta only inside rope_parameters
    (transformers 5 layout). 4.57 reads config.rope_theta and would fall back
    to 10000. load_dspark() copies the value across and asserts it.
  * Weights load with load_state_dict(strict=True), not from_pretrained, so a
    missing or renamed tensor is an error, not a silent random init.

Drafting rule (matches DeepSpec eval): the draft block is
[current token, mask x (block_size-1)]; all block_size output positions give
draft tokens (position i predicts token start+1+i). The Markov head adds a
low-rank bias from the previous token, so tokens are chosen one at a time
inside the block. Greedy: argmax at each step.
"""
from pathlib import Path

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)


def _rotary(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    n = q.size(-2)
    q = q * cos[..., -n:, :] + rotate_half(q) * sin[..., -n:, :]
    k = k * cos + rotate_half(k) * sin
    return q, k


class DSparkAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.heads // self.kv_heads
        self.scaling = self.head_dim ** -0.5
        self.is_causal = False
        bias = config.attention_bias
        h = config.hidden_size
        self.q_proj = nn.Linear(h, self.heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(h, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(h, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, h, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden, context, position_embeddings, past_key_values=None):
        b, n = hidden.shape[:2]
        c = context.shape[1]
        q = self.q_norm(self.q_proj(hidden).view(b, n, self.heads, self.head_dim)).transpose(1, 2)
        k = torch.cat([self.k_proj(context), self.k_proj(hidden)], 1).view(b, c + n, self.kv_heads, self.head_dim)
        v = torch.cat([self.v_proj(context), self.v_proj(hidden)], 1).view(b, c + n, self.kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = _rotary(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx, {'sin': sin, 'cos': cos})
        impl = self.config._attn_implementation
        fn = eager_attention_forward if impl == 'eager' else ALL_ATTENTION_FUNCTIONS[impl]
        out, _ = fn(self, q, k, v, None, dropout=0.0, scaling=self.scaling, is_causal=False)
        return self.o_proj(out.reshape(b, n, self.heads * self.head_dim))


class DSparkLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DSparkAttention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden, context, position_embeddings, past_key_values=None):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), context, position_embeddings, past_key_values)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class VanillaMarkov(nn.Module):
    """Bias(prev token) = W2 W1[prev]; rank r, untied from the backbone."""

    def __init__(self, vocab_size, rank):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)

    def bias(self, prev_ids):
        return self.markov_w2(self.markov_w1(prev_ids.long()))


class AcceptRatePredictor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, 1)

    def forward(self, features):
        return self.proj(features).squeeze(-1)


class DSparkDraft(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert str(config.markov_head_type).lower() == 'vanilla', config.markov_head_type
        self.config = config
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)
        self.target_layer_ids = list(config.target_layer_ids)
        h = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, h)
        self.layers = nn.ModuleList(DSparkLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(h, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(len(self.target_layer_ids) * h, h, bias=False)
        self.hidden_norm = Qwen3RMSNorm(h, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(h, config.vocab_size, bias=False)
        self.markov_head = VanillaMarkov(config.vocab_size, int(config.markov_rank))
        self.confidence_head = None
        if config.enable_confidence_head:
            assert config.confidence_head_with_markov
            self.confidence_head = AcceptRatePredictor(h + int(config.markov_rank))

    def target_features(self, hidden_states):
        """Concatenate the tapped target layers (hidden_states[0] is the embedding)."""
        return torch.cat([hidden_states[i + 1] for i in self.target_layer_ids], dim=-1)

    def backbone(self, context_features, block_ids, position_ids, past_key_values):
        hidden = self.embed_tokens(block_ids)
        context = self.hidden_norm(self.fc(context_features))
        pe = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, context, pe, past_key_values)
        return self.norm(hidden)

    def propose(self, context_features, current_token, start, position_ids, past_key_values, temperature=0.0,
                generator=None):
        """Draft block. Returns (draft_ids [1, block_size], confidence [block_size] or None).

        context_features: target features for positions not yet in the draft cache
        (cache length .. start). The cache is cropped back to `start` after the call.
        temperature 0 (default): greedy, the argmax at each step (the code path before 2026-11-24, unchanged).
        temperature T > 0 (2026-11-24, docs/dspark-ladder-plan-2026-11-24.md): each step samples one token from
        softmax((logits + Markov bias(previous token)) / T) with torch.multinomial(generator=generator). The next
        step's Markov bias uses the sampled token.
        """
        bs = self.block_size
        block = torch.full((1, bs), self.mask_token_id, dtype=torch.long, device=current_token.device)
        block[:, 0] = current_token
        pos = position_ids[:, past_key_values.get_seq_length():start + bs]
        hidden = self.backbone(context_features, block, pos, past_key_values)
        past_key_values.crop(start)
        base = self.lm_head(hidden[:, :bs])
        prev = block[:, 0]
        drafts = []
        if temperature > 0:
            for i in range(bs):
                step = (base[:, i] + self.markov_head.bias(prev)).float() / float(temperature)
                probs = torch.softmax(step, -1)
                prev = torch.multinomial(probs, 1, generator=generator)[:, 0]
                drafts.append(prev)
        else:
            for i in range(bs):
                prev = (base[:, i] + self.markov_head.bias(prev)).argmax(-1)
                drafts.append(prev)
        drafts = torch.stack(drafts, 1)
        confidence = None
        if self.confidence_head is not None:
            prev_ids = torch.cat([block[:, :1], drafts[:, :-1]], 1)
            feats = torch.cat([hidden[:, :bs], self.markov_head.markov_w1(prev_ids).to(hidden.dtype)], -1)
            confidence = self.confidence_head(feats).float().sigmoid()[0]
        return drafts, confidence


def dspark_config(path):
    """Read a DSpark config.json into a 4.57 Qwen3Config with rope_theta fixed."""
    import json
    raw = json.loads((Path(path) / 'config.json').read_text())
    assert raw['architectures'] == ['Qwen3DSparkModel'], raw['architectures']
    rope = raw.pop('rope_parameters', None) or {}
    assert rope.get('rope_type', 'default') == 'default', rope
    if 'rope_theta' not in raw:
        raw['rope_theta'] = rope['rope_theta']
    raw.pop('dtype', None)
    config = Qwen3Config(**raw)
    for key in ('block_size', 'mask_token_id', 'target_layer_ids', 'num_anchors', 'markov_rank',
                'markov_head_type', 'enable_confidence_head', 'confidence_head_with_markov',
                'num_target_layers'):
        setattr(config, key, raw[key])
    assert float(config.rope_theta) == float(raw['rope_theta'])
    config._attn_implementation = 'sdpa'
    return config


def load_dspark(path, device='cuda', dtype=torch.bfloat16, attn='sdpa'):
    from safetensors.torch import load_file
    config = dspark_config(path)
    config._attn_implementation = attn
    with torch.device('meta'):
        model = DSparkDraft(config)
    model = model.to_empty(device=device)
    state = load_file(str(Path(path) / 'model.safetensors'), device=str(device))
    model.load_state_dict(state, strict=True)
    model = model.to(dtype)
    # rotary inv_freq is a non-persistent buffer: rebuild it on the real device
    # after the dtype cast so it stays float32 (as from_pretrained keeps it).
    model.rotary_emb = Qwen3RotaryEmbedding(config, device=device)
    return model.eval().requires_grad_(False)


def load_dspark_shared(path, target, device='cuda:0'):
    """load_dspark, but embed_tokens and lm_head use the target's tensors (saves 1.55 GB on a shared GPU).

    The DSpark checkpoint stores both as copies of the Qwen3-4B tied embedding; this is checked bit for bit
    before sharing (on 2026-11-21 both were equal). The state is read on the CPU, so the GPU holds one copy only.
    """
    from safetensors.torch import load_file
    config = dspark_config(path)
    config._attn_implementation = 'sdpa'
    state = load_file(str(Path(path) / 'model.safetensors'), device='cpu')
    shared = target.model.embed_tokens.weight
    assert target.lm_head.weight.data_ptr() == shared.data_ptr(), 'target embeddings are not tied'
    reference = shared.detach().cpu()
    for key in ('embed_tokens.weight', 'lm_head.weight'):
        assert torch.equal(state.pop(key), reference), f'{key} differs from the target embedding'
    del reference
    with torch.device('meta'):
        model = DSparkDraft(config)
    embed, head = model.embed_tokens, model.lm_head
    model.embed_tokens, model.lm_head = torch.nn.Identity(), torch.nn.Identity()
    model = model.to_empty(device=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model = model.to(torch.bfloat16)
    del embed, head
    model.embed_tokens, model.lm_head = target.model.embed_tokens, target.lm_head
    model.rotary_emb = Qwen3RotaryEmbedding(config, device=device)
    return model.eval().requires_grad_(False)
