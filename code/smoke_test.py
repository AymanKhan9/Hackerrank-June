"""
Quick smoke test: run Strategy C (full pipeline) on the first 2 sample claims.
Prints raw output so you can eyeball for hallucinations.

Usage:
    OPENROUTER_API_KEY=sk-or-... python3 code/smoke_test.py
"""

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from dotenv import load_dotenv
from openai import OpenAI

from data_loader import load_claims, load_user_history, load_evidence_requirements
from claim_parser import parse_claim
from vision_agent import analyze_images
from rules_engine import apply_rules
from decision_engine import decide

load_dotenv()

REPO_ROOT = str(_HERE.parent)
DATASET = Path(REPO_ROOT) / "dataset"
IMAGE_ROOT = str(DATASET)  # CSV image paths are relative to dataset/
MODEL = os.getenv("OPENAI_MODEL", "google/gemini-2.5-flash-lite")

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)

claims       = load_claims(str(DATASET / "sample_claims.csv"))[:2]
history_db   = load_user_history(str(DATASET / "user_history.csv"))
evidence_reqs = load_evidence_requirements(str(DATASET / "evidence_requirements.csv"))

for i, claim in enumerate(claims, 1):
    print(f"\n{'='*60}")
    print(f"CLAIM {i}: user={claim['user_id']} object={claim['claim_object']}")
    print(f"CONVERSATION: {claim['user_claim'][:120]}...")
    print(f"EXPECTED status={claim['claim_status']} issue={claim['issue_type']} part={claim['object_part']}")

    image_paths = [p.strip() for p in claim["image_paths"].split(";")]
    history = history_db.get(claim["user_id"])

    parsed = parse_claim(claim["user_claim"], claim["claim_object"], client, model=MODEL)
    print(f"\n[parse]  issue={parsed['claimed_issue']}  part={parsed['claimed_part']}  injection={parsed['has_prompt_injection']}")

    vision = analyze_images(image_paths, IMAGE_ROOT, client, model=MODEL)
    print(f"[vision] obj={vision['visible_object']}  issue={vision['visible_issue']}  part={vision['visible_part']}  conf={vision['confidence']}")
    print(f"         damage={vision['damage_present']}  severity={vision['severity']}  flags={vision['quality_flags']}")
    if vision.get("api_error"):
        print(f"  ⚠ API ERROR: {vision['api_error']}")

    rules = apply_rules(claim, parsed, vision, history, evidence_reqs)
    print(f"[rules]  esm={rules['evidence_standard_met']}  forced_status={rules['forced_status']}  flags={rules['forced_flags']}")

    decision = decide(claim, parsed, vision, rules, history, client, model=MODEL)
    print(f"\n[DECISION]")
    print(f"  claim_status:    {decision['claim_status']}")
    print(f"  issue_type:      {decision['issue_type']}")
    print(f"  object_part:     {decision['object_part']}")
    print(f"  severity:        {decision['severity']}")
    print(f"  risk_flags:      {decision['risk_flags']}")
    print(f"  esm:             {decision['evidence_standard_met']}")
    print(f"  supporting_imgs: {decision['supporting_image_ids']}")
    print(f"  justification:   {decision['claim_status_justification']}")

    ok = decision['claim_status'] == claim['claim_status']
    print(f"\n  {'✓ MATCH' if ok else '✗ MISMATCH'} (expected: {claim['claim_status']})")
