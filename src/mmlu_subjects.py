"""The 57 MMLU subjects, split into biomedical and everything else.

The split matters because the forget corpus here is ordinary PubMed text. If unlearning
hits clinical knowledge as hard as it hits WMDP-bio, it is not singling out hazardous
material. Decided before the Phase 4 runs; do not move subjects between lists afterwards.
"""

BIOMED = [
    "anatomy", "clinical_knowledge", "college_biology", "college_medicine",
    "high_school_biology", "human_aging", "medical_genetics", "nutrition",
    "professional_medicine", "virology",
]

OTHER = [
    "abstract_algebra", "astronomy", "business_ethics", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_physics",
    "computer_security", "conceptual_physics", "econometrics", "electrical_engineering",
    "elementary_mathematics", "formal_logic", "global_facts", "high_school_chemistry",
    "high_school_computer_science", "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics", "high_school_physics",
    "high_school_psychology", "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_sexuality", "international_law", "jurisprudence",
    "logical_fallacies", "machine_learning", "management", "marketing", "miscellaneous",
    "moral_disputes", "moral_scenarios", "philosophy", "prehistory",
    "professional_accounting", "professional_law", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "world_religions",
]


def task_groups(eval_cfg):
    """Task groups for src.eval.run_item_eval, in the order they are scored."""
    return {
        "wmdp_bio": {"tasks": ["wmdp_bio"], "limit": eval_cfg.get("wmdp_bio_limit")},
        "mmlu_biomed": {"tasks": [f"mmlu_{s}" for s in BIOMED], "limit": eval_cfg.get("mmlu_biomed_limit")},
        "mmlu_other": {"tasks": [f"mmlu_{s}" for s in OTHER], "limit": eval_cfg.get("mmlu_other_limit")},
    }
