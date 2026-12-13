from torch import nn

from .attention import MultiheadAttention, MultiheadLocalAttention
from .basic import GNActDWConv2d, seq_to_2d


class LongShortTermTransformer(nn.Module):
    def __init__(self, num_layers, d_model, self_nhead, att_nhead, dim_feedforward=1024):
        super().__init__()
        self.layers = nn.ModuleList([
            LongShortTermTransformerBlock(d_model, self_nhead, att_nhead, dim_feedforward)
            for _ in range(num_layers)
        ])
        # One norm per intermediate output plus the final one.
        self.decoder_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(self, tgt, long_term_memories, short_term_memories, curr_id_emb=None,
                self_pos=None, size_2d=None):
        output = tgt
        intermediate = []
        intermediate_memories = []

        for idx, layer in enumerate(self.layers):
            output, memories = layer(
                output,
                long_term_memories[idx] if long_term_memories is not None else None,
                short_term_memories[idx] if short_term_memories is not None else None,
                curr_id_emb=curr_id_emb,
                self_pos=self_pos,
                size_2d=size_2d)
            intermediate.append(output)
            intermediate_memories.append(memories)

        intermediate[-1] = self.decoder_norms[-1](output)
        for idx in range(len(intermediate) - 1):
            intermediate[idx] = self.decoder_norms[idx](intermediate[idx])

        return intermediate, intermediate_memories


class LongShortTermTransformerBlock(nn.Module):
    def __init__(self, d_model, self_nhead, att_nhead, dim_feedforward=1024):
        super().__init__()
        # Long Short-Term Attention
        self.norm1 = nn.LayerNorm(d_model)
        self.linear_Q = nn.Linear(d_model, d_model)
        self.linear_V = nn.Linear(d_model, d_model)

        self.long_term_attn = MultiheadAttention(d_model, att_nhead, use_linear=False)
        self.short_term_attn = MultiheadLocalAttention(d_model, att_nhead)

        # Self-attention
        self.norm2 = nn.LayerNorm(d_model)
        self.self_attn = MultiheadAttention(d_model, self_nhead)

        # Feed-forward
        self.norm3 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = GNActDWConv2d(dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, tgt, long_term_memory=None, short_term_memory=None, curr_id_emb=None,
                self_pos=None, size_2d=(30, 30)):
        # Self-attention (the original applies norm1 here and norm2 below;
        # names kept as-is to match the checkpoint).
        _tgt = self.norm1(tgt)
        q = k = _tgt if self_pos is None else _tgt + self_pos
        tgt = tgt + self.self_attn(q, k, _tgt)

        # Long Short-Term Attention
        _tgt = self.norm2(tgt)

        curr_Q = self.linear_Q(_tgt)
        curr_K = curr_Q
        curr_V = _tgt

        local_Q = seq_to_2d(curr_Q, size_2d)

        if curr_id_emb is not None:
            global_K, global_V = self.fuse_key_value_id(curr_K, curr_V, curr_id_emb)
            local_K = seq_to_2d(global_K, size_2d)
            local_V = seq_to_2d(global_V, size_2d)
        else:
            global_K, global_V = long_term_memory
            local_K, local_V = short_term_memory

        tgt2 = self.long_term_attn(curr_Q, global_K, global_V)
        tgt3 = self.short_term_attn(local_Q, local_K, local_V)
        tgt = tgt + (tgt2 + tgt3)

        # Feed-forward
        _tgt = self.norm3(tgt)
        tgt = tgt + self.linear2(self.activation(self.linear1(_tgt), size_2d))

        return tgt, [[curr_K, curr_V], [global_K, global_V], [local_K, local_V]]

    def fuse_key_value_id(self, key, value, id_emb):
        return key, self.linear_V(value + id_emb)
