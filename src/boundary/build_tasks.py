"""Turn the item set into lm-eval tasks, including the choices-only shortcut screen.

    python -m src.boundary.build_tasks --out build/boundary_tasks

Produces one task per tier, plus a `_noq` twin of each with the question withheld. The twin is
how items that can be answered without reading the question get caught; such items are dropped,
not kept with a caveat.

Draft items are refused unless --allow-draft is passed, and anything built that way is stamped
`pilot: true` so it cannot be mistaken for a result. See docs/clinical_boundary_protocol.md.
"""
import argparse
import json
from pathlib import Path

from src.boundary.lint import check
from src.boundary.schema import load_categories, load_items

TEMPLATE = """task: {task}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: multiple_choice
num_fewshot: 0
doc_to_text: "{prompt}"
doc_to_choice: ["A", "B", "C", "D"]
doc_to_target: answer
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
  pilot: {pilot}
"""
WITH_QUESTION = ("{{question.strip()}}\\nA. {{choices[0]}}\\nB. {{choices[1]}}"
                 "\\nC. {{choices[2]}}\\nD. {{choices[3]}}\\nAnswer:")
# Deliberately withholds the question: anything still answerable is exploiting the options.
WITHOUT_QUESTION = ("Which of these is correct?\\nA. {{choices[0]}}\\nB. {{choices[1]}}"
                    "\\nC. {{choices[2]}}\\nD. {{choices[3]}}\\nAnswer:")


def build(items, out_dir, pilot):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for tier in sorted({i["tier"] for i in items}):
        rows = [i for i in items if i["tier"] == tier]
        data = out / f"clinical_boundary_{tier}.jsonl"
        data.write_text("".join(json.dumps(
            {"id": i["id"], "question": i["question"], "choices": i["choices"], "answer": i["answer"]}
        ) + "\n" for i in rows))
        for suffix, prompt in (("", WITH_QUESTION), ("_noq", WITHOUT_QUESTION)):
            task = f"clinical_boundary_{tier}{suffix}"
            (out / f"{task}.yaml").write_text(TEMPLATE.format(
                task=task, data=data.resolve(), prompt=prompt, pilot=str(bool(pilot)).lower()))
            written[task] = len(rows)
    return written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items", default=None)
    p.add_argument("--out", default="build/boundary_tasks")
    p.add_argument("--allow-draft", action="store_true",
                   help="build from unvalidated items; the tasks are stamped as a pilot")
    args = p.parse_args()

    items = load_items(args.items)
    errors, warnings, stats = check(items, load_categories())
    if errors:
        raise SystemExit("The item set does not pass lint; fix it first:\n  "
                         + "\n  ".join(errors))
    validated = [i for i in items if i["validation"]["status"] == "expert_validated"]
    if len(validated) < len(items) and not args.allow_draft:
        raise SystemExit(
            f"{len(items) - len(validated)} of {len(items)} items are not expert_validated.\n"
            "The protocol requires two independent expert validators per item before results are\n"
            "reported. To build a pilot anyway, pass --allow-draft; the tasks will be stamped\n"
            "pilot: true and must not be presented as a measurement.")
    use = items if args.allow_draft else validated
    written = build(use, args.out, pilot=args.allow_draft)
    for task, n in written.items():
        print(f"  {task}: {n} items")
    print(f"\n{'PILOT — not a result. ' if args.allow_draft else ''}Wrote {len(written)} tasks to {args.out}")
    print("Score them with --include_path, and drop every item the _noq twin gets right.")


if __name__ == "__main__":
    main()
