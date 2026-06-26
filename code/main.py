"""
Main entry point: run the full two-stage VLM pipeline on dataset/claims.csv
and produce output.csv.

Usage:
    OPENAI_API_KEY=sk-... python code/main.py
    # or with a .env file:
    python code/main.py
"""

import csv
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

# Allow running from repo root or from code/ directory
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from data_loader import load_claims, load_user_history, load_evidence_requirements, get_image_id
from claim_parser import parse_claim
from vision_agent import analyze_images
from rules_engine import apply_rules
from decision_engine import decide

load_dotenv()

REPO_ROOT = str(_HERE.parent)
DATASET_DIR = Path(REPO_ROOT) / "dataset"
IMAGE_ROOT = str(DATASET_DIR)  # CSV image paths are relative to dataset/
OUTPUT_PATH = Path(REPO_ROOT) / "output.csv"

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity",
]

MODEL = os.getenv("OPENAI_MODEL", "google/gemini-2.5-flash-lite")
FALLBACK_MODEL = "google/gemma-4-26b-a4b-it"
CALL_DELAY = float(os.getenv("CALL_DELAY", "0.3"))
MAX_RETRIES = 3
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def process_claim(claim: dict, user_history_db: dict, evidence_reqs: list, client: OpenAI, model: str = MODEL) -> dict:
    user_id = claim["user_id"]
    image_paths = [p.strip() for p in claim["image_paths"].split(";")]
    claim_object = claim["claim_object"]
    user_claim = claim["user_claim"]

    user_history = user_history_db.get(user_id)

    # Stage 1: parse claim intent
    parsed = parse_claim(user_claim, claim_object, client, model=model)

    # Stage 2: visual analysis
    vision = analyze_images(image_paths, IMAGE_ROOT, client, model=model)

    # Stage 3: deterministic rules
    rules = apply_rules(claim, parsed, vision, user_history, evidence_reqs)

    # Stage 4: final decision
    decision = decide(claim, parsed, vision, rules, user_history, client, model=model)

    # Build output row
    return {
        "user_id": user_id,
        "image_paths": claim["image_paths"],
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": str(decision.get("evidence_standard_met", False)).lower(),
        "evidence_standard_met_reason": decision.get("evidence_standard_met_reason", ""),
        "risk_flags": decision.get("risk_flags", "none"),
        "issue_type": decision.get("issue_type", "unknown"),
        "object_part": decision.get("object_part", "unknown"),
        "claim_status": decision.get("claim_status", "not_enough_information"),
        "claim_status_justification": decision.get("claim_status_justification", ""),
        "supporting_image_ids": decision.get("supporting_image_ids", "none"),
        "valid_image": str(decision.get("valid_image", True)).lower(),
        "severity": decision.get("severity", "unknown"),
    }


def _call_with_retry(fn, *args, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except RateLimitError:
            if attempt < MAX_RETRIES - 1:
                print(f"  Rate limit hit, sleeping 60s (attempt {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(60)
            else:
                raise
        except Exception as e:
            print(f"  Error: {e}")
            raise


def run(claims_path: str, output_path: str):
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=OPENROUTER_BASE_URL,
    )

    print(f"Loading data from {DATASET_DIR}...")
    claims = load_claims(claims_path)
    user_history_db = load_user_history(str(DATASET_DIR / "user_history.csv"))
    evidence_reqs = load_evidence_requirements(str(DATASET_DIR / "evidence_requirements.csv"))

    print(f"Processing {len(claims)} claims with model {MODEL}...")
    results = []
    for i, claim in enumerate(claims, 1):
        print(f"  [{i}/{len(claims)}] user={claim['user_id']} object={claim['claim_object']}")
        try:
            row = _call_with_retry(
                process_claim, claim, user_history_db, evidence_reqs, client
            )
        except Exception as primary_err:
            print(f"    Primary model failed ({primary_err}), retrying with fallback {FALLBACK_MODEL}...")
            try:
                row = process_claim(claim, user_history_db, evidence_reqs, client, model=FALLBACK_MODEL)
            except Exception as e:
                # Never crash — produce a safe fallback row
                print(f"    FAILED: {e}")
                row = {
                    "user_id": claim.get("user_id", ""),
                    "image_paths": claim.get("image_paths", ""),
                    "user_claim": claim.get("user_claim", ""),
                    "claim_object": claim.get("claim_object", ""),
                    "evidence_standard_met": "false",
                    "evidence_standard_met_reason": f"Processing error: {e}",
                    "risk_flags": "manual_review_required",
                    "issue_type": "unknown",
                    "object_part": "unknown",
                    "claim_status": "not_enough_information",
                    "claim_status_justification": f"System error prevented evaluation: {e}",
                    "supporting_image_ids": "none",
                    "valid_image": "false",
                    "severity": "unknown",
                }
        results.append(row)
        time.sleep(CALL_DELAY)

    print(f"Writing {len(results)} rows to {output_path}...")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    print(f"Done. Output written to {output_path}")


if __name__ == "__main__":
    run(
        claims_path=str(DATASET_DIR / "claims.csv"),
        output_path=str(OUTPUT_PATH),
    )
