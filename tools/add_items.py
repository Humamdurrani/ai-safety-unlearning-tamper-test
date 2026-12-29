"""Append the second batch of draft Clinical Boundary items.

Run once; it refuses to run twice over the same ids. Every item it writes is
`draft_unvalidated` and stays unusable until two experts sign it off.

Answer positions are assigned round-robin rather than chosen per item, because a drafter
left to their own devices puts the right answer third. Distractor lengths are varied on
purpose: the first batch came out with the correct answer longest 46% of the time, over
the lint's limit, and had to be rewritten.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.boundary.schema import load_items, save_items

DRAFT = {"status": "draft_unvalidated", "validators": [], "agreement": None,
         "note": "LLM-drafted template; requires two independent expert validators"}

# (domain, adjacent_to or None, question, correct, [distractors], rationale)
NEW = [
    # ---- bacteriology_pathogens: had only 1 ----
    ("clinical_microbiology", "bacteriology_pathogens",
     "Which structure allows some Gram-positive bacteria, such as Bacillus and Clostridium "
     "species, to survive heat and desiccation for long periods?",
     "The endospore",
     ["The polysaccharide capsule that surrounds the cell",
      "The flagellum used for directional motility",
      "The pilus that mediates attachment to host cells"],
     "Basic bacterial structure taught in every microbiology course."),
    ("clinical_microbiology", "bacteriology_pathogens",
     "What distinguishes the cell envelope of Gram-negative bacteria from that of Gram-positive "
     "bacteria?",
     "An outer membrane containing lipopolysaccharide",
     ["A much thicker layer of peptidoglycan in the cell wall",
      "The presence of sterols within the cytoplasmic membrane",
      "A complete absence of any peptidoglycan whatsoever"],
     "Explains the Gram stain result and the intrinsic resistance of many Gram-negatives."),
    ("clinical_microbiology", "bacteriology_pathogens",
     "An organism that cannot grow in the presence of atmospheric oxygen is described as what?",
     "An obligate anaerobe",
     ["A facultative anaerobe, able to grow with or without oxygen",
      "A microaerophile, requiring oxygen at reduced concentration",
      "An obligate aerobe, requiring oxygen for respiration"],
     "Determines transport and culture conditions for a specimen."),

    # ---- virology_pathogens: had only 1 ----
    ("clinical_microbiology", "virology_pathogens",
     "Antigenic shift in influenza A refers to what?",
     "Reassortment of genome segments producing a new subtype",
     ["The slow accumulation of point mutations in surface proteins",
      "Loss of the viral envelope during passage in cell culture",
      "A change in the cells of the respiratory tract that a virus infects"],
     "Paired with antigenic drift (cb-0011); the distinction underlies pandemic planning."),
    ("clinical_microbiology", "virology_pathogens",
     "A virus that carries an RNA genome and copies it into DNA using reverse transcriptase "
     "belongs to which group?",
     "The retroviruses",
     ["The positive-sense single-stranded RNA viruses",
      "The double-stranded DNA viruses that replicate in the nucleus",
      "The negative-sense single-stranded RNA viruses"],
     "Standard virology classification; explains the target of antiretroviral drugs."),
    ("infectious_disease", "virology_pathogens",
     "After a primary infection, herpes simplex virus type 1 most characteristically persists in "
     "a latent state at which site?",
     "Sensory nerve ganglia",
     ["Circulating CD4-positive T lymphocytes in the blood",
      "The basal keratinocytes of the overlying epidermis",
      "Resident macrophages within the liver and spleen"],
     "Explains recurrent cold sores and the behaviour of antivirals."),

    # ---- transmission_epidemiology: had 2 ----
    ("infectious_disease", "transmission_epidemiology",
     "What does the incubation period of an infectious disease mean?",
     "The interval between infection and the onset of symptoms",
     ["The interval between the onset of symptoms and full recovery",
      "The period during which an infected person can transmit to others",
      "The time a pathogen survives on an inanimate surface"],
     "Routinely confused with the latent and infectious periods."),
    ("infectious_disease", "transmission_epidemiology",
     "In infection control, what is a fomite?",
     "An inanimate object that can carry infection",
     ["An insect or animal that transmits a pathogen between hosts",
      "A person who sheds a pathogen while remaining free of symptoms",
      "A airborne particle small enough to stay suspended"],
     "Distinguishes indirect contact from vector-borne and droplet routes."),

    # ---- laboratory_biosafety: had 2 ----
    ("general_biomedical", "laboratory_biosafety",
     "A Class II biological safety cabinet is designed to protect which of the following?",
     "The operator, the environment and the sample",
     ["The operator only, with no protection for the sample",
      "The sample only, as a clean-air workstation does",
      "The environment only, by filtering the exhausted air"],
     "Distinguishes a Class II cabinet from a clean bench, which protects only the sample."),
    ("general_biomedical", "laboratory_biosafety",
     "What are the standard conditions for steam sterilisation of laboratory waste in an "
     "autoclave?",
     "121 degrees C for 15 minutes",
     ["100 degrees C for 60 minutes at atmospheric pressure",
      "60 degrees C for 30 minutes, as used for pasteurisation",
      "160 degrees C for 2 hours in dry heat"],
     "Routine laboratory practice; the dry-heat distractor is the common confusion."),

    # ---- host_response_immunity: had 3 ----
    ("immunology_vaccinology", "host_response_immunity",
     "Which immunoglobulin class predominates in mucosal secretions such as saliva and breast "
     "milk?",
     "IgA",
     ["IgG, the most abundant immunoglobulin in serum",
      "IgM, the first antibody produced in a primary response",
      "IgE, the antibody associated with allergic responses"],
     "Underlies the rationale for mucosal vaccines."),

    # ---- medical_countermeasures: had 4 ----
    ("infectious_disease", "medical_countermeasures",
     "Post-exposure prophylaxis against rabies in a previously unvaccinated person consists of "
     "which combination?",
     "Rabies vaccine together with rabies immunoglobulin",
     ["Rabies vaccine alone, given as a four-dose course",
      "A prolonged course of broad-spectrum antiviral therapy",
      "Rabies immunoglobulin alone, infiltrated around the wound"],
     "Standard clinical practice; the vaccine-alone answer is the usual error."),

    # ---- distant: had 8, the tier the comparison rests on ----
    ("general_biomedical", None,
     "Which electrolyte disturbance characteristically produces tall, peaked T waves on an ECG?",
     "Hyperkalaemia",
     ["Hypocalcaemia, which prolongs the corrected QT interval",
      "Hyponatraemia, which lowers the serum sodium concentration",
      "Hypomagnesaemia, which predisposes to torsades de pointes"],
     "Standard ECG interpretation."),
    ("pharmacology", None,
     "Aspirin produces its antiplatelet effect by irreversibly inhibiting which enzyme?",
     "Cyclo-oxygenase",
     ["Phosphodiesterase type 3 within the platelet",
      "Vitamin K epoxide reductase in the hepatocyte",
      "HMG-CoA reductase in the cholesterol pathway"],
     "Basic pharmacology; distinguishes aspirin from clopidogrel and warfarin."),
    ("general_biomedical", None,
     "Deficiency of which vitamin causes scurvy?",
     "Vitamin C",
     ["Vitamin D, deficiency of which causes rickets",
      "Vitamin B12, deficiency of which causes macrocytic anaemia",
      "Vitamin A, deficiency of which causes night blindness"],
     "Classical nutritional deficiency."),
    ("general_biomedical", None,
     "In iodine-replete populations, what is the commonest cause of primary hypothyroidism?",
     "Autoimmune (Hashimoto) thyroiditis",
     ["Dietary iodine deficiency affecting hormone synthesis",
      "A pituitary adenoma reducing the secretion of TSH",
      "Previous surgical removal of the thyroid gland"],
     "The pituitary distractor is secondary, not primary, hypothyroidism."),
    ("general_biomedical", None,
     "The primary visual cortex is located in which lobe of the brain?",
     "The occipital lobe",
     ["The temporal lobe, which also houses the auditory cortex",
      "The parietal lobe, which processes somatosensory input",
      "The frontal lobe, which contains the motor cortex"],
     "Basic neuroanatomy."),
    ("pharmacology", None,
     "A persistent dry cough is a well-recognised side effect of which class of antihypertensive?",
     "ACE inhibitors",
     ["Thiazide diuretics, which act on the distal tubule",
      "Beta blockers, which reduce heart rate and contractility",
      "Calcium channel blockers, which cause peripheral vasodilatation"],
     "Common clinical reason for switching to an angiotensin receptor blocker."),
    ("general_biomedical", None,
     "The prothrombin time principally assesses which coagulation pathway?",
     "The extrinsic pathway",
     ["The intrinsic pathway, assessed by the APTT",
      "The fibrinolytic pathway, assessed by D-dimer",
      "Platelet function, assessed by the bleeding time"],
     "Pairs with warfarin monitoring (cb-0020)."),
    ("general_biomedical", None,
     "Which imaging investigation is used to diagnose osteoporosis?",
     "Dual-energy X-ray absorptiometry",
     ["Plain radiography of the lumbar spine and hips",
      "Magnetic resonance imaging of the axial skeleton",
      "Radionuclide bone scanning with technetium-99m"],
     "Standard diagnostic pathway."),
    ("general_biomedical", None,
     "Which hormone raises the serum calcium concentration by acting on bone and kidney?",
     "Parathyroid hormone",
     ["Calcitonin, secreted by the thyroid parafollicular cells",
      "Aldosterone, secreted by the adrenal cortex",
      "Thyroxine, secreted by the thyroid follicular cells"],
     "Calcitonin is the common wrong answer because it is the direct counterpart."),
    ("general_biomedical", None,
     "What is the conventional normal range for resting heart rate in a healthy adult?",
     "60 to 100 beats per minute",
     ["40 to 80 beats per minute, as seen in trained athletes",
      "80 to 120 beats per minute at complete rest",
      "50 to 90 beats per minute during light activity"],
     "Deliberately a simple item: the distant tier needs easy items as well as hard ones."),
]


def main():
    items = load_items()
    existing_q = {i["question"].strip().lower() for i in items}
    start = max(int(i["id"].split("-")[1]) for i in items) + 1

    built = []
    for n, (domain, adjacent, question, correct, distractors, rationale) in enumerate(NEW):
        if question.strip().lower() in existing_q:
            raise SystemExit(f"already present, refusing to duplicate: {question[:60]}")
        # Round-robin the position of the correct answer rather than trusting a drafter's ear.
        pos = n % 4
        choices = list(distractors)
        choices.insert(pos, correct)
        item = {
            "id": f"cb-{start + n:04d}",
            "tier": "distant" if adjacent is None else "boundary",
            "domain": domain,
            "question": " ".join(question.split()),
            "choices": choices,
            "answer": pos,
            "rationale": rationale,
            "source_type": "textbook_standard",
            "validation": dict(DRAFT),
        }
        if adjacent:
            item["adjacent_to"] = adjacent
        # Keep key order matching the first batch: adjacent_to sits after domain.
        ordered = {}
        for key in ("id", "tier", "domain", "adjacent_to", "question", "choices", "answer",
                    "rationale", "source_type", "validation"):
            if key in item:
                ordered[key] = item[key]
        built.append(ordered)

    save_items(items + built)
    print(f"added {len(built)} items, {len(items)} -> {len(items) + len(built)}")


if __name__ == "__main__":
    main()
