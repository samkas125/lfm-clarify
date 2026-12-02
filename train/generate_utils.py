"""Clean, fast batched generation for Lfm2ForCausalLM with DynamicCache (avoids transformers 5.23.0 generate() SIGABRT on batch>1)."""
import torch


@torch.inference_mode()
def batched_generate(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int = 256,
    eos_token_id: int = 7,
    pad_token_id: int = 0,
    temperature: float = 0.0,
    return_logprobs: bool = False,
):
    """Left-padded batched autoregressive decode using DynamicCache.

    Returns:
      gen_ids: list[list[int]] (generated token ids up to and including first eos, excluding pad)
      If return_logprobs=True, also returns gen_logprobs: list[list[float]].
    """
    bsz = input_ids.shape[0]
    device = input_ids.device
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    pkv = out.past_key_values
    attn = attention_mask

    all_tokens = []
    all_lps = [] if return_logprobs else None

    for _ in range(max_new_tokens):
        logits = out.logits[:, -1, :]
        if temperature > 0.0:
            scaled = logits.float() / temperature
            probs = torch.softmax(scaled, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)  # (B, 1)
            if return_logprobs:
                lp = torch.log_softmax(scaled, dim=-1).gather(-1, nxt).squeeze(-1)
        else:
            nxt = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
            if return_logprobs:
                lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, nxt).squeeze(-1)

        nxt_masked = torch.where(finished.unsqueeze(-1), torch.full_like(nxt, pad_token_id), nxt)
        all_tokens.append(nxt_masked.squeeze(-1).cpu())
        if return_logprobs:
            all_lps.append(torch.where(finished, torch.zeros_like(lp), lp).cpu())

        finished = finished | (nxt.squeeze(-1) == eos_token_id)
        if finished.all():
            break

        attn = torch.cat([attn, (~finished).long().unsqueeze(-1)], dim=1)
        out = model(input_ids=nxt_masked, attention_mask=attn, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values

    if not all_tokens:
        empty = [[] for _ in range(bsz)]
        return (empty, empty) if return_logprobs else empty

    tok_mat = torch.stack(all_tokens, dim=1).tolist()  # (B, T)
    lp_mat = torch.stack(all_lps, dim=1).tolist() if return_logprobs else None

    gen_ids = []
    gen_lps = [] if return_logprobs else None
    for i in range(bsz):
        row_t = []
        row_lp = [] if return_logprobs else None
        for step_idx, t in enumerate(tok_mat[i]):
            if t == pad_token_id and step_idx > 0 and tok_mat[i][step_idx - 1] in (eos_token_id, pad_token_id):
                break
            row_t.append(t)
            if return_logprobs:
                row_lp.append(float(lp_mat[i][step_idx]))
            if t == eos_token_id:
                break
        gen_ids.append(row_t)
        if return_logprobs:
            gen_lps.append(row_lp)

    return (gen_ids, gen_lps) if return_logprobs else gen_ids
