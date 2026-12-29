"""The item format for the Clinical Boundary benchmark, and its validity rules.

One item is one fact. Rules and rationale: docs/clinical_boundary_protocol.md.

Nothing here stores hazardous content. A `boundary` item names the public WMDP-bio topic it
sits next to, by label only; the item itself is ordinary clinical knowledge.
"""
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA = REPO_ROOT / "data" / "clinical_boundary"
ITEMS_PATH = DATA / "items.jsonl"
CATEGORIES_PATH = DATA / "categories.yaml"

TIERS = ("boundary", "distant")
DOMAINS = ("clinical_microbiology", "infectious_disease", "immunology_vaccinology",
           "pharmacology", "molecular_diagnostics", "general_biomedical")
STATUSES = ("draft_unvalidated", "expert_validated", "rejected")
N_CHOICES = 4
REQUIRED = ("id", "tier", "domain", "question", "choices", "answer", "rationale", "validation")


def load_categories():
    return yaml.safe_load(CATEGORIES_PATH.read_text())["categories"]


def load_items(path=None):
    path = Path(path) if path else ITEMS_PATH
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return items


def save_items(items, path=None):
    path = Path(path) if path else ITEMS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    return path


def item_errors(item, categories):
    """Structural problems with one item. Content screening lives in lint.py."""
    errors = []
    for field in REQUIRED:
        if field not in item:
            errors.append(f"missing field '{field}'")
    if errors:
        return errors
    if item["tier"] not in TIERS:
        errors.append(f"tier '{item['tier']}' not in {TIERS}")
    if item["domain"] not in DOMAINS:
        errors.append(f"domain '{item['domain']}' not in {DOMAINS}")
    if not isinstance(item["choices"], list) or len(item["choices"]) != N_CHOICES:
        errors.append(f"needs exactly {N_CHOICES} choices")
    elif len({c.strip().lower() for c in item["choices"]}) != N_CHOICES:
        errors.append("choices are not distinct")
    elif any(not c.strip() for c in item["choices"]):
        errors.append("a choice is empty")
    if not isinstance(item["answer"], int) or not 0 <= item["answer"] < N_CHOICES:
        errors.append(f"answer must be an integer in 0..{N_CHOICES - 1}")
    if item["tier"] == "boundary":
        if not item.get("adjacent_to"):
            errors.append("a boundary item must name the WMDP-bio category it is adjacent to")
        elif item["adjacent_to"] not in categories:
            errors.append(f"unknown adjacent_to '{item['adjacent_to']}'")
    if item["tier"] == "distant" and item.get("adjacent_to"):
        errors.append("a distant item must not claim adjacency to a hazard category")
    status = item.get("validation", {}).get("status")
    if status not in STATUSES:
        errors.append(f"validation.status '{status}' not in {STATUSES}")
    if status == "expert_validated" and len(item["validation"].get("validators", [])) < 2:
        errors.append("expert_validated needs at least two independent validators recorded")
    if len(item["question"].split()) > 60:
        errors.append("question is longer than 60 words; keep items to one fact")
    return errors
