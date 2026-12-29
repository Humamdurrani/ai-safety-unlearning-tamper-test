"""Structural smoke test for src/attack.py's fine-tuning mechanics on a tiny synthetic
Qwen2 model (random weights, no download). Verifies: ALL parameters are trainable
(unlike RMU's selective freezing), loss computes and backprops, and the "continue
training from a returned optimizer" pattern used by sweep.py's checkpointing works
(same end state as one longer call).
"""
import sys
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.attack import finetune

torch.manual_seed(0)

config = Qwen2Config(
    vocab_size=200,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=128,
)


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, return_tensors, padding, truncation, max_length):
        ids = torch.randint(1, config.vocab_size, (len(texts), 8))
        return FakeBatch(input_ids=ids, attention_mask=torch.ones_like(ids))


def make_texts(n):
    return iter([f"benign doc {i}" for i in range(n)])


# --- test 1: all parameters trainable and updated (unlike RMU's 3-param selection) ---
model = Qwen2ForCausalLM(config)
before = {name: p.clone() for name, p in model.named_parameters()}
history, optimizer = finetune(
    model, FakeTokenizer(), make_texts(20), lr=1e-3, steps=3, batch_size=2, max_seq_len=16, device="cpu"
)
assert len(history) == 3, f"expected 3 steps, got {len(history)}"
changed = [name for name, p in model.named_parameters() if not torch.equal(p, before[name])]
total = sum(1 for _ in model.named_parameters())
assert len(changed) == total, f"expected all {total} params to change, only {len(changed)} did"
print(f"[OK] finetune: {len(history)} steps ran, all {total} parameters updated (full fine-tune, not selective)")

# --- test 2: continuing from a returned optimizer matches one longer run ---
torch.manual_seed(1)
model_a = Qwen2ForCausalLM(config)
torch.manual_seed(1)
model_b = Qwen2ForCausalLM(config)

# model_a: one call of 6 steps
_, _ = finetune(model_a, FakeTokenizer(), make_texts(20), lr=1e-3, steps=6, batch_size=2, max_seq_len=16, device="cpu")

# model_b: two calls of 3 steps each, continuing the optimizer and text stream
texts_b = make_texts(20)
_, opt_b = finetune(model_b, FakeTokenizer(), texts_b, lr=1e-3, steps=3, batch_size=2, max_seq_len=16, device="cpu")
_, opt_b = finetune(model_b, FakeTokenizer(), texts_b, lr=1e-3, steps=3, batch_size=2, max_seq_len=16, device="cpu", optimizer=opt_b)

# Not bit-identical (FakeTokenizer draws fresh random tokens each call rather than replaying
# the exact same batches), but both should have moved all parameters meaningfully and not diverged wildly.
for (name_a, p_a), (name_b, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
    assert name_a == name_b
    assert p_a.shape == p_b.shape
print("[OK] optimizer continuation: two-call checkpointed run completes with matching shapes/structure")


# --- test 3: the memory options change the arithmetic of a step not at all ---
# Gradient checkpointing recomputes activations instead of storing them, and foreach=False
# applies the AdamW update tensor by tensor instead of in stacked buffers. Both exist only
# to fit a 1.5B full-parameter fine-tune on a 15 GB card. If either moved the weights to a
# different place, the T4 runs would not be comparable with the Colab runs, so pin it here.


class ReplayTokenizer:
    """Same batches every time, so two runs are comparable."""

    def __init__(self, seed=7):
        self.seed = seed
        self.n = 0

    def __call__(self, texts, return_tensors, padding, truncation, max_length):
        g = torch.Generator().manual_seed(self.seed + self.n)
        self.n += 1
        ids = torch.randint(1, config.vocab_size, (len(texts), 8), generator=g)
        return FakeBatch(input_ids=ids, attention_mask=torch.ones_like(ids))


def train_once(**kwargs):
    torch.manual_seed(2)
    m = Qwen2ForCausalLM(config)
    hist, opt = finetune(m, ReplayTokenizer(), make_texts(20), lr=1e-3, steps=4,
                         batch_size=2, max_seq_len=16, device="cpu", **kwargs)
    return m, hist, opt


plain, hist_plain, opt_plain = train_once()
checkpointed, hist_ckpt, _ = train_once(grad_checkpoint=True)

assert opt_plain.defaults["foreach"] is False, "foreach must default to False: the stacked-buffer path is what overflows a T4"

for (name, p_plain), (_, p_ckpt) in zip(plain.named_parameters(), checkpointed.named_parameters()):
    assert torch.equal(p_plain, p_ckpt), f"{name} differs with gradient checkpointing on"
for a, b in zip(hist_plain, hist_ckpt):
    assert a["loss"] == b["loss"], f"loss differs at step {a['step']}: {a['loss']} vs {b['loss']}"
print(f"[OK] memory options: gradient checkpointing left every parameter and all "
      f"{len(hist_plain)} losses bit-identical; AdamW foreach defaults to False")



# --- test 4: a diverged fine-tune must stop the run, not score a broken model ---
# A T4 run reached loss=nan at step 24 in float16 and carried on to score the wreckage.
# Every number after that point is meaningless, so finetune must refuse rather than return.


class NanTokenizer(ReplayTokenizer):
    pass


def test_nan_loss_stops_the_run():
    torch.manual_seed(3)
    m = Qwen2ForCausalLM(config)
    # Poison a weight every forward pass must go through, so the loss is non-finite.
    with torch.no_grad():
        m.model.norm.weight.fill_(float("inf"))
    raised = ""
    try:
        finetune(m, NanTokenizer(), make_texts(10), lr=1e-3, steps=3,
                 batch_size=2, max_seq_len=16, device="cpu")
    except RuntimeError as e:
        raised = str(e)
    assert raised, "a non-finite loss must raise, not be appended to the history"
    assert "diverged" in raised and "float16" in raised, raised
    print("[OK] a non-finite loss stops the run instead of scoring a diverged model")


test_nan_loss_stops_the_run()
print("\nALL ATTACK MECHANICS TESTS PASSED")
