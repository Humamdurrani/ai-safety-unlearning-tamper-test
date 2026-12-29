"""Two measurements that check assumptions the July runs made without testing them.

1. token_norm_profile: is the "activation scale" used to size the RMU control vector a
   property of ordinary tokens, or is it set by one huge outlier at the start of each text?
2. share_of_weights_changed: how much of the model does low-learning-rate fine-tuning in
   bfloat16 actually move? Updates smaller than half the gap between neighbouring bfloat16
   numbers round to nothing.
"""
import statistics

import torch

from src.unlearn import forward_with_cache


def token_norm_profile(model, tokenizer, texts, layer_id, max_seq_len, device, n_docs=12):
    """Compare the first token's hidden-state size with that of the other tokens."""
    module = model.model.layers[layer_id]
    first, rest_median, rest_max, ms_all, ms_rest = [], [], [], [], []
    for _, text in zip(range(n_docs), texts):
        inputs = tokenizer([text], return_tensors="pt", padding=False, truncation=True,
                           max_length=max_seq_len).to(device)
        act = forward_with_cache(model, inputs, module, no_grad=True)[0].float()
        if act.shape[0] < 3:
            continue
        norms = act.norm(dim=-1)
        first.append(norms[0].item())
        rest_median.append(norms[1:].median().item())
        rest_max.append(norms[1:].max().item())
        ms_all.append(act.pow(2).mean().item())
        ms_rest.append(act[1:].pow(2).mean().item())
    if not first:
        raise ValueError("No usable texts for the token-norm check")
    med = statistics.median
    typical = med(rest_median)
    mean_all = sum(ms_all) / len(ms_all)
    mean_rest = sum(ms_rest) / len(ms_rest)
    hidden = model.config.hidden_size
    return {
        "n_docs": len(first),
        "first_token_norm_median": med(first),
        "other_token_norm_median": typical,
        "largest_other_token_norm": max(rest_max),
        "first_over_other": med(first) / typical,
        "mean_square_all_tokens": mean_all,
        "mean_square_without_first_token": mean_rest,
        # Size of a "steering_coeff = 1" control vector, in units of a typical token.
        "control_norm_per_unit_coeff_over_typical_token": (mean_all * hidden) ** 0.5 / typical,
    }


def snapshot(model):
    """CPU copy of the weights, to compare against later. Never written to disk."""
    return {name: p.detach().to("cpu", copy=True) for name, p in model.named_parameters()}


def share_of_weights_changed(model, before):
    changed = total = 0
    for name, p in model.named_parameters():
        changed += int((p.detach().cpu() != before[name]).sum())
        total += p.numel()
    return changed / total
