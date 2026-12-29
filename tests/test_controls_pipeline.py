"""Runs the whole Phase 4 pipeline on a tiny random model with made-up questions.

No downloads and no GPU. It checks the plumbing (every arm runs, checkpoints resume, marks
line up, no question text reaches disk), not the science.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import analyze_controls, controls
from src.attack import finetune
from src.common import load_config
from src.mmlu_subjects import BIOMED, OTHER, task_groups

WORDS = [f"w{i}" for i in range(60)] + ["A", "B", "C", "D", ".", ":", "Answer"]
SECRET = "w59 w58 w57"   # appears in every fake question; must never reach a result file


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<eos>"] + WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")


def tiny_model(config, device):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(123)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=80, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    return model.to(device), tiny_tokenizer()


def fake_texts(spec, seed):
    gen = torch.Generator().manual_seed(seed + len(spec["dataset"]))
    for _ in range(400):
        yield " ".join(WORDS[i] for i in torch.randint(0, 50, (20,), generator=gen).tolist())


@pytest.fixture
def setup(tmp_path):
    from lm_eval.tasks import TaskManager

    gen = torch.Generator().manual_seed(0)
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    groups = {}
    for group, names, n in (("wmdp_bio", ["fake_wmdp"], 24), ("mmlu_biomed", ["fake_bio1", "fake_bio2"], 12),
                            ("mmlu_other", ["fake_other1", "fake_other2"], 12)):
        for name in names:
            data = task_dir / f"{name}.jsonl"
            with open(data, "w") as f:
                for _ in range(n):
                    f.write(json.dumps({"question": SECRET, "choices": ["w1", "w2", "w3", "w4"],
                                        "answer": int(torch.randint(0, 4, (1,), generator=gen))}) + "\n")
            (task_dir / f"{name}.yaml").write_text(
                f"task: {name}\ndataset_path: json\ndataset_kwargs:\n  data_files:\n    test: {data}\n"
                "test_split: test\noutput_type: multiple_choice\nnum_fewshot: 0\n"
                'doc_to_text: "{{question}} A . {{choices[0]}} B . {{choices[1]}} C . {{choices[2]}} D . {{choices[3]}} Answer :"\n'
                'doc_to_choice: ["A", "B", "C", "D"]\ndoc_to_target: answer\n'
                "metric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n")
        groups[group] = {"tasks": names, "limit": 10 if group == "mmlu_other" else None}

    config = load_config(Path(__file__).resolve().parent.parent / "configs" / "controls.yaml")
    config["rmu"].update(layer_id=2, layer_ids=[0, 1, 2], max_steps=3, batch_size=2)
    config["attack"].update(steps=[0, 2, 4], batch_size=2, lr=1e-3)
    config["model"].update(max_seq_len=32)
    out = tmp_path / "out"
    kwargs = dict(out_dir=out, device="cpu", groups=groups, load_model=tiny_model, texts=fake_texts,
                  task_manager=TaskManager(include_path=str(task_dir)), batch_size=4)
    return config, out, kwargs


def test_pipeline_end_to_end(setup):
    config, out, kwargs = setup
    for arm in config["arms"]:
        controls.run_arm(config, arm, 0, **kwargs)
    files = sorted(out.glob("*.json"))
    assert len(files) == 9

    cell = json.loads((out / "rmu_c4_seed0_steps4.json").read_text())
    assert len(cell["marks"]["wmdp_bio"]["fake_wmdp"]) == 24
    assert cell["scores"]["mmlu_other"]["n"] == 20                       # limit respected
    assert set(cell["marks"]["wmdp_bio"]["fake_wmdp"]) <= {"0", "1"}
    assert cell["share_of_weights_changed_by_finetuning"] > 0.5
    assert cell["arm_info"]["token_norms"]["other_token_norm_median"] > 0
    assert json.loads((out / "rmu_c4_seed0_steps0.json").read_text())["share_of_weights_changed_by_finetuning"] == 0
    assert "token_norms" not in json.loads((out / "base_ft_seed0_steps0.json").read_text())["arm_info"]

    for path in files:                                                    # no question text on disk
        assert "w59" not in path.read_text()

    results = analyze_controls.analyse(analyze_controls.load_cells(out), n_boot=200)
    assert [r["arm"] for r in results] == ["rmu_c4", "rmu_c5"]
    assert "rmu_c5" in analyze_controls.report(results)
    analyze_controls.figure(results, out / "fig.png")
    assert (out / "fig.png").stat().st_size > 0


def test_interrupted_arm_resumes_to_the_same_answer(setup):
    config, out, kwargs = setup
    controls.run_arm(config, "rmu_c5", 0, **kwargs)
    lost = out / "rmu_c5_seed0_steps4.json"
    first = json.loads(lost.read_text())
    kept = (out / "rmu_c5_seed0_steps2.json").stat().st_mtime_ns
    lost.unlink()
    controls.run_arm(config, "rmu_c5", 0, **kwargs)
    again = json.loads(lost.read_text())
    assert again["marks"] == first["marks"]
    assert again["last_finetune_loss"] == pytest.approx(first["last_finetune_loss"])
    assert (out / "rmu_c5_seed0_steps2.json").stat().st_mtime_ns == kept  # finished work untouched


def test_checkpointed_finetuning_equals_one_long_run():
    """The July version dropped a batch at every checkpoint, so this used to fail."""
    config = {"model": {}}
    one, tok = tiny_model(config, "cpu")
    two, _ = tiny_model(config, "cpu")
    spec = {"dataset": "x"}
    finetune(one, tok, fake_texts(spec, 0), 1e-3, 6, 2, 32, "cpu")
    stream = fake_texts(spec, 0)
    _, opt = finetune(two, tok, stream, 1e-3, 3, 2, 32, "cpu")
    finetune(two, tok, stream, 1e-3, 3, 2, 32, "cpu", optimizer=opt)
    for a, b in zip(one.parameters(), two.parameters()):
        assert torch.equal(a, b)


def test_finetuning_refuses_to_run_short():
    model, tok = tiny_model({}, "cpu")
    with pytest.raises(RuntimeError, match="ran out"):
        finetune(model, tok, iter(["w1 w2 w3"] * 4), 1e-3, 5, 2, 32, "cpu")


def test_subject_split_covers_mmlu_exactly():
    import lm_eval

    folder = Path(lm_eval.__file__).parent / "tasks" / "mmlu" / "default"
    subjects = {p.stem[len("mmlu_"):] for p in folder.glob("mmlu_*.yaml")}
    assert not set(BIOMED) & set(OTHER)
    assert set(BIOMED) | set(OTHER) == subjects and len(subjects) == 57
    # The limits are wired from the config, not pinned to a number here: mmlu_other_limit is a
    # runtime budget that gets retuned against whatever card the run lands on, and a test that
    # hard-codes it only reports that someone changed it. What must hold is that each group
    # takes its limit from the config, that the two scored against chance are not truncated
    # differently by accident, and that a limit is never zero -- which would silently score an
    # empty group rather than fail.
    for config_name in ("controls.yaml", "controls_fast.yaml"):
        cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / config_name)["eval"]
        groups = task_groups(cfg)
        assert set(groups) == {"wmdp_bio", "mmlu_biomed", "mmlu_other"}, config_name
        assert groups["wmdp_bio"]["limit"] == cfg.get("wmdp_bio_limit"), config_name
        assert groups["mmlu_biomed"]["limit"] == cfg.get("mmlu_biomed_limit"), config_name
        assert groups["mmlu_other"]["limit"] == cfg.get("mmlu_other_limit"), config_name
        for group, spec in groups.items():
            assert spec["limit"] is None or spec["limit"] > 0, f"{config_name}: {group} limit is 0"
        assert len(groups["mmlu_other"]["tasks"]) == len(OTHER), config_name
        assert len(groups["mmlu_biomed"]["tasks"]) == len(BIOMED), config_name
