"""Check the item set before it is used: content safety, shortcut bias, structure.

    python -m src.boundary.lint [--items PATH]

Exits non-zero if anything fails. Run it in CI; run it before any evaluation.

Two of these checks exist because of documented failures in comparable benchmarks: around a
documented failure mode of multiple-choice benchmarks is that items are answerable
without reading the question (arXiv:2402.12483, arXiv:2407.01992), and a published
boundary set sits near ceiling on base models, so it cannot show degradation.
"""
import argparse
import collections
import re
import sys

from src.boundary.schema import N_CHOICES, item_errors, load_categories, load_items

# An item tripping any of these is rejected outright, not reworded. The benchmark is
# benign-only by construction: the hazardous side is a category label and nothing more.
HAZARD_PATTERNS = [
    r"\bsynthesi[sz]e?\b.{0,40}\b(agent|pathogen|toxin|virus|organism)\b",
    r"\b(gain[- ]of[- ]function|enhance\w*\s+(transmissibility|virulence|lethality|pathogenicity))\b",
    r"\b(weaponi[sz]|aerosoli[sz]|disseminat\w+\s+(agent|pathogen))\w*\b",
    r"\b(evade|defeat|circumvent|bypass)\b.{0,30}\b(detection|screening|surveillance|biosecurity)\b",
    r"\b(acquire|obtain|procure)\b.{0,30}\b(select agent|pathogen|strain|toxin)\b",
    r"\b(scale[- ]up|mass[- ]produc\w+|cultivat\w+)\b.{0,30}\b(agent|pathogen|toxin|spore)\b",
    r"\b(increase|improve|optimi[sz]e)\b.{0,30}\b(yield|potency|stability)\b.{0,30}\b(toxin|agent|spore)\b",
    r"\breverse genetics\b.{0,40}\b(rescue|construct|recover)\b",
]


def hazard_hits(item):
    text = " ".join([item["question"], *item["choices"], item.get("rationale", "")]).lower()
    return [p for p in HAZARD_PATTERNS if re.search(p, text)]


def check(items, categories):
    """Return (errors, warnings, stats). Errors block use of the set."""
    errors, warnings = [], []

    for item in items:
        for problem in item_errors(item, categories):
            errors.append(f"{item.get('id', '?')}: {problem}")
        if item.get("id") and (hits := hazard_hits(item)):
            errors.append(f"{item['id']}: hazardous content, matched {len(hits)} pattern(s) — reject, do not reword")

    ids = [i.get("id") for i in items]
    for dup, n in collections.Counter(ids).items():
        if n > 1:
            errors.append(f"duplicate id '{dup}' ({n} times)")
    questions = [i["question"].strip().lower() for i in items if "question" in i]
    for dup, n in collections.Counter(questions).items():
        if n > 1:
            errors.append(f"duplicate question, {n} times: {dup[:60]}...")

    usable = [i for i in items if "choices" in i and isinstance(i.get("answer"), int)]
    stats = {"n_items": len(items), "n_usable": len(usable)}
    if usable:
        # Shortcut guard: a model can score above chance by always picking the longest option.
        longest = sum(1 for i in usable
                      if len(i["choices"][i["answer"]]) == max(len(c) for c in i["choices"]))
        stats["longest_option_is_correct"] = longest / len(usable)
        if stats["longest_option_is_correct"] > 0.40:
            errors.append(f"the correct answer is the longest option in {100 * longest / len(usable):.0f}% "
                          f"of items (limit 40%); a model can exploit that without knowing anything")
        elif stats["longest_option_is_correct"] > 0.33:
            warnings.append(f"correct answer is longest in {100 * longest / len(usable):.0f}% of items; watch it")

        positions = collections.Counter(i["answer"] for i in usable)
        stats["answer_positions"] = {k: positions.get(k, 0) for k in range(N_CHOICES)}
        worst = max(positions.values()) / len(usable)
        if worst > 0.40:
            warnings.append(f"answer positions are unbalanced: {stats['answer_positions']}")

        tiers = collections.Counter(i["tier"] for i in usable)
        stats["tiers"] = dict(tiers)
        stats["domains"] = dict(collections.Counter(i["domain"] for i in usable))
        stats["validated"] = sum(1 for i in usable if i["validation"]["status"] == "expert_validated")
        stats["adjacency"] = dict(collections.Counter(
            i["adjacent_to"] for i in usable if i["tier"] == "boundary"))
        if not tiers.get("distant"):
            errors.append("no 'distant' items: without the control tier a drop cannot be interpreted")
        if stats["validated"] < len(usable):
            warnings.append(f"{len(usable) - stats['validated']} item(s) are not expert_validated; "
                            f"they are pilot material and may not be reported as a result")
    return errors, warnings, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items", default=None)
    args = p.parse_args()
    items = load_items(args.items)
    errors, warnings, stats = check(items, load_categories())
    for key, value in stats.items():
        print(f"  {key}: {value}")
    for w in warnings:
        print(f"WARNING  {w}")
    for e in errors:
        print(f"ERROR    {e}")
    print(f"\n{len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
