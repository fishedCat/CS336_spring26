import torch
import torch.nn as nn
from .causal_mha import Causal_multihead_self_attention
from .swi_glu import SwiGLU
from .rms_norm import RMSNorm

class transformer_block(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta):
        super().__init__()
        self.cmha = Causal_multihead_self_attention(d_model, num_heads, max_seq_len, theta)
        # ----------------------------------swiglu_ablation----------------------------------
        # self.pwffn = SiLU(d_model, d_ff)
        self.pwffn = SwiGLU(d_model, d_ff)
         # ----------------------------------layer_norm_ablation----------------------------------
        self.rms1 = RMSNorm(d_model)
        self.rms2 = RMSNorm(d_model)

    def forward(self, x, token_pos=None):
        # x [batch, sequence_length, d_model]
        if token_pos is None:
            batch, seq_len, _ = x.shape
            token_pos = torch.arange(seq_len, device=x.device, dtype=torch.long)
            token_pos = token_pos.unsqueeze(0).repeat(batch, 1)
        x_ori = x
        x = self.rms1(x)
        x = self.cmha(x, token_pos)
        # ----------------------------------pre_norm_ablation----------------------------------
        x = x + x_ori
        # x = self.cmha(x, token_pos)

        x_ori = x
        x = self.rms2(x)
        x = self.pwffn(x)
        # ----------------------------------pre_norm_ablation----------------------------------
        x = x + x_ori
        # x = self.pwffn(x)
        return x

from .linear import Linear
from .embedding import Embedding
from .module import softmax

class transformer_lm(nn.Module):
    def __init__(self, vocab_size, context_length, num_layers, d_model, num_heads, d_ff, rope_theta):
        super().__init__()
        self.em = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            transformer_block(d_model, num_heads, d_ff, context_length, rope_theta) 
            for _ in range(num_layers)])
        # ----------------------------------layer_norm_ablation----------------------------------
        self.rms = RMSNorm(d_model)
        
        self.out = Linear(d_model, vocab_size)    

    def forward(self, x):
        batch, seq_len = x.shape
        token_pos = torch.arange(seq_len, device=x.device, dtype=torch.long)
        token_pos = token_pos.unsqueeze(0).repeat(batch, 1)
        
        x = self.em(x)
        for layer in self.layers:
            x = layer(x, token_pos)
        x = self.rms(x)
        x = self.out(x)
        # out_pro = softmax(x, -1)
        return x