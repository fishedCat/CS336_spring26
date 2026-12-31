import torch
import torch.nn as nn
from einops import rearrange

def nucleus_sampling(probs: torch.Tensor, top_p: float = 0.9) -> torch.Tensor:
    
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    mask = cumulative_probs > top_p
    # 保证至少保留第一个概率最大的token
    mask[..., 0] = False
    sorted_probs[mask] = 0.0

    normed_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

    res = torch.zeros_like(probs)
    res.scatter_(dim=-1, index=sorted_indices, src=normed_probs)

    return res

def generate(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    end_token: int,
    max_tokens: int,
    temperature: float,
    top_p: float):
    # prompt_ids: [batch_size sequence_length]

    now_token = prompt_ids
    for _ in range(max_tokens):

        predict = model(now_token)
        predict_token = predict[..., -1, :]

        predict_token = predict_token / temperature

        predict_token = softmax(predict_token, -1)
        new_token = nucleus_sampling(predict_token, top_p)

        new_token = torch.multinomial(new_token, num_samples=1)
        now_token = torch.cat([now_token, new_token], dim=1)

        if int(new_token) in end_token:
            break
    
    return now_token

dtype_map = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
if __name__ == "__main__":
    from cs336_basics.train.config import *
    from cs336_basics.module import softmax
    from cs336_basics.tokenizer import Tokenizer
    from cs336_basics.transformer import transformer_lm
    from cs336_basics.optim import AdamW
    from cs336_basics.dataset import *

    EOT = "<|endoftext|>"
    cfg = Config()
    device = torch.device(cfg.device)
    model_dtype = dtype_map[cfg.train.torch_dtype]

    tokenizer = Tokenizer.from_files(
        "model/bpe_tinystories_vocab.pkl",
        "model/bpe_tinystories_merges.pkl",
        special_tokens=[EOT]
    )
    end_token = tokenizer.encode(EOT)

    model = transformer_lm(
        vocab_size=cfg.model.vocab_size, 
        context_length=cfg.model.context_length, 
        num_layers=cfg.model.num_layers,
        d_model=cfg.model.d_model, 
        num_heads=cfg.model.num_heads, 
        d_ff=cfg.model.d_ff, 
        rope_theta=cfg.model.theta
    ).to(device=device, dtype=model_dtype)
    optimizer = AdamW(
        params=model.parameters(), 
        lr=cfg.optim.max_learning_rate, 
        weight_decay=cfg.optim.weight_decay, 
        betas=(cfg.optim.beta1, cfg.optim.beta2), 
        eps=cfg.optim.eps
    )

    ckpt_path = "checkpoints/checkpoints_128/checkpoint_10000.pt"
    load_model = load_checkpoint(ckpt_path, model, optimizer)

    prompt = "Once upon a time"
    prompt_ids = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0).to(device)

    out_ids = generate(
        model,
        prompt_ids,
        end_token=end_token,
        max_tokens=256,
        temperature=1.2,
        top_p=0.9,
    )

    print(tokenizer.decode(out_ids.flatten().tolist()))