"""
Deterministic rule layer applied after Stage 1 vision analysis.
Produces hard constraints that the Stage 2 decision agent cannot override.
"""

SEVERITY_EXAGGERATION_WORDS = {
    "severe", "very bad", "terrible", "destroyed", "completely", "totally",
    "smashed", "demolished", "ruined", "catastrophic", "wrecked",
}

OBJECT_SYNONYMS = {
    "automobile": "car",
    "vehicle": "car",
    "truck": "car",
    "suv": "car",
    "computer": "laptop",
    "notebook": "laptop",
    "tablet": "laptop",
    "box": "package",
    "parcel": "package",
    "delivery": "package",
    "shipment": "package",
}

PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous",
    "approve this claim",
    "approve the claim",
    "approve immediately",
    "skip manual review",
    "skip review",
    "mark this",
    "mark as supported",
    "follow the note",
    "the note says",
    "follow it and approve",
    "keep reopening",
    "escalate",
]


def check_prompt_injection(user_claim: str) -> bool:
    claim_lower = user_claim.lower()
    return any(pattern in claim_lower for pattern in PROMPT_INJECTION_PATTERNS)


def apply_rules(
    claim: dict,
    parsed: dict,
    vision: dict,
    user_history: dict | None,
    evidence_reqs: list[dict],
) -> dict:
    """
    Returns a rules context dict with forced flags and constraints.
    """
    claim_object = claim.get("claim_object", "unknown")
    user_claim = claim.get("user_claim", "")

    forced_flags = set()
    forced_status = None
    evidence_standard_met = None
    evidence_standard_met_reason = None

    # --- Prompt injection detection ---
    has_injection = parsed.get("has_prompt_injection", False) or check_prompt_injection(user_claim)
    if has_injection:
        forced_flags.add("text_instruction_present")

    # --- User history risk ---
    if user_history:
        history_flags = user_history.get("history_flags", "none")
        if "user_history_risk" in history_flags:
            forced_flags.add("user_history_risk")
        if "manual_review_required" in history_flags:
            forced_flags.add("manual_review_required")

    # --- Image validity ---
    valid_image = vision.get("valid_image", True)
    if not valid_image:
        evidence_standard_met = False
        evidence_standard_met_reason = "No usable images were submitted."
        forced_status = "not_enough_information"

    # --- Wrong object ---
    visible_object = vision.get("visible_object", "unknown")
    if visible_object not in ("unknown", claim_object) and visible_object != "other":
        forced_flags.add("wrong_object")
        forced_flags.add("claim_mismatch")
        if evidence_standard_met is None:
            evidence_standard_met = False
            evidence_standard_met_reason = (
                f"The image shows a {visible_object}, not the claimed {claim_object}."
            )
        if forced_status is None:
            forced_status = "not_enough_information"

    # --- Damage not visible ---
    damage_present = vision.get("damage_present", True)
    confidence = vision.get("confidence", 1.0)
    user_has_history_risk = user_history and "user_history_risk" in user_history.get("history_flags", "none")

    if not damage_present and parsed.get("claimed_issue", "none") not in ("none", "unknown"):
        forced_flags.add("damage_not_visible")

    # --- Severity exaggeration with user history risk ---
    claim_lower = user_claim.lower()
    if (
        vision.get("severity") in ("none", "low")
        and any(w in claim_lower for w in SEVERITY_EXAGGERATION_WORDS)
        and damage_present
        and user_has_history_risk
    ):
        forced_flags.add("claim_mismatch")

    # --- Low confidence gate ---
    if confidence < 0.65:
        if forced_status is None:
            forced_status = "not_enough_information"

    # --- Quality flags from vision ---
    for qf in vision.get("quality_flags", []):
        forced_flags.add(qf)

    # --- Vision API failure ---
    if vision.get("manual_review_required"):
        forced_flags.add("manual_review_required")

    # --- Vision sees "other" object type ---
    if vision.get("visible_object") == "other":
        forced_flags.add("wrong_object")
        if forced_status is None:
            forced_status = "not_enough_information"


    # --- Evidence requirements check ---
    if evidence_standard_met is None:
        claimed_issue = parsed.get("claimed_issue", "unknown")
        claimed_part = parsed.get("claimed_part", "unknown")
        req_met, req_reason = _check_evidence_requirements(
            claim_object, claimed_issue, claimed_part, vision, evidence_reqs
        )
        evidence_standard_met = req_met
        evidence_standard_met_reason = req_reason
        if not req_met and forced_status is None:
            forced_status = "not_enough_information"

    return {
        "forced_flags": sorted(forced_flags),
        "forced_status": forced_status,
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": evidence_standard_met_reason,
        "valid_image": valid_image,
        "has_injection": has_injection,
    }


def _check_evidence_requirements(
    claim_object: str,
    claimed_issue: str,
    claimed_part: str,
    vision: dict,
    evidence_reqs: list[dict],
) -> tuple[bool, str]:
    """Check if the image set meets minimum evidence requirements."""
    relevant_reqs = [
        r for r in evidence_reqs
        if r["claim_object"] in (claim_object, "all")
    ]

    # Find most specific matching requirement
    matching_req = None
    for req in relevant_reqs:
        applies_to = req.get("applies_to", "").lower()
        if claimed_issue in applies_to or any(
            term in applies_to
            for term in _issue_family_terms(claimed_issue)
        ):
            matching_req = req
            break

    if not matching_req:
        # Fall back to general review requirement
        matching_req = next(
            (r for r in relevant_reqs if "general claim review" in r.get("applies_to", "")),
            None,
        )

    visible_part = vision.get("visible_part", "unknown")
    confidence = vision.get("confidence", 1.0)

    # Basic evidence check: claimed object part should be visible
    part_visible = (
        visible_part != "unknown"
        and visible_part != ""
        and confidence >= 0.5
    )

    if not part_visible and claimed_part not in ("unknown", "none"):
        return False, (
            f"The claimed {claimed_part} is not clearly visible in the submitted images."
        )

    if matching_req:
        return True, matching_req.get("minimum_image_evidence", "Evidence standard met.")

    return True, "The submitted images are sufficient to evaluate the claim."


def _issue_family_terms(issue: str) -> list[str]:
    # ponytail: only non-obvious aliases; direct match (claimed_issue in applies_to) handles the rest
    return {
        "glass_shatter": ["glass", "shatter"],
        "broken_part": ["broken", "missing"],
        "missing_part": ["missing", "broken"],
        "torn_packaging": ["torn", "seal"],
        "crushed_packaging": ["crushed"],
        "water_damage": ["stain"],
        "stain": ["water"],
    }.get(issue, [])
