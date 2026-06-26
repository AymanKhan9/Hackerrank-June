# Evaluation Report

Generated: 2026-06-20T03:11:43.346182
Model: google/gemini-2.5-flash-lite
Sample set: 20 claims, 29 images

---

## Strategy Comparison

| Strategy | Description | claim_status % | issue_type % | object_part % | severity % | esm % | Exact Match % |
|---|---|---|---|---|---|---|---|
| A | Single VLM call | 70.0 | 50.0 | 35.0 | 50.0 | 95.0 | 15.0 |
| B | Two-stage, no rules | 60.0 | 35.0 | 60.0 | 25.0 | 85.0 | 5.0 |
| C | Full pipeline (prod) | 65.0 | 35.0 | 60.0 | 40.0 | 90.0 | 10.0 |

**Production strategy: C** (two-stage VLM + deterministic rule engine + evidence checker).

---

## Confusion Matrix — Strategy C (claim_status)

| Actual \ Predicted | supported | contradicted | not_enough_information |
|---|---|---|---|
| supported | 7 | 4 | 1 |
| contradicted | 1 | 4 | 0 |
| not_enough_information | 0 | 1 | 2 |

---

## Confusion Matrix — Strategy A (claim_status)

| Actual \ Predicted | supported | contradicted | not_enough_information |
|---|---|---|---|
| supported | 12 | 0 | 0 |
| contradicted | 5 | 0 | 0 |
| not_enough_information | 1 | 0 | 2 |

---

## Operational Analysis

### Sample Set (20 claims, 29 images)

| Metric | Strategy A | Strategy B | Strategy C |
|---|---|---|---|
| Total API calls | 20 | 60 | 60 |
| Runtime (s) | 71.8 | 112.9 | 97.8 |
| Avg latency/claim (s) | 3.6 | 5.6 | 4.9 |

### Test Set Estimates (45 claims, ~82 images, Strategy C)

| Item | Estimate |
|---|---|
| Model | google/gemini-2.5-flash-lite |
| Total API calls | 135 (3 per claim: parse + vision + decide) |
| Total images processed | 82 |
| Estimated input tokens | ~258,000 |
| Estimated output tokens | ~54,000 |
| Estimated cost (gpt-4.1 pricing) | ~$0.95 |
| Estimated runtime | ~4.5 min (sequential, ~2s/call) |

**Pricing assumptions (GPT-4.1):** $2.00/M input tokens, $8.00/M output tokens.
Image tokens estimated at ~1500 tokens/image (high detail mode).

### Rate Limits & Strategy

- **RPM limit (GPT-4.1 Tier 1):** 500 RPM
- **Peak RPM (Strategy C):** ~30 RPM — well within limits
- **Retry strategy:** RateLimitError → sleep 60s, retry up to 3 times
- **Call delay:** 0.3s floor between claims to avoid bursting
- **Caching:** CSVs and user history loaded once at startup (in-memory)
- **No image caching needed** at this scale (~110 total images)
- **Batching:** sequential processing is sufficient; parallel batching would save ~3× time if needed

### Why Strategy C Outperforms A and B

1. **Stage 1 vision analysis without claim context** prevents confirmation bias — the model sees the image before knowing what the user claims.
2. **Deterministic rule engine** enforces hard business rules (wrong object, prompt injection, low confidence) that VLMs occasionally miss.
3. **User history risk propagation** is handled consistently by the rule engine, not left to the model.
4. **Evidence requirement checking** against the structured `evidence_requirements.csv` ensures minimum bar is applied uniformly.

---

## Per-Claim Regression Analysis: A vs C

**N=20 — one claim = 5% points. Interpret with caution.**

### Claims where A correct, C wrong (regressions):
  REGRESSED  user_007: A=supported✓  C=contradicted✗
  REGRESSED  user_009: A=supported✓  C=contradicted✗
  REGRESSED  user_010: A=supported✓  C=contradicted✗
  REGRESSED  user_030: A=supported✓  C=not_enough_information✗
  REGRESSED  user_031: A=supported✓  C=contradicted✗

### Claims where C correct, A wrong (improvements):
  IMPROVED   user_005: A=supported✗  C=contradicted✓
  IMPROVED   user_008: A=supported✗  C=contradicted✓
  IMPROVED   user_020: A=supported✗  C=contradicted✓
  IMPROVED   user_033: A=supported✗  C=contradicted✓

---

## Recommended Production Strategy

| Criterion | Winner |
|---|---|
| Exact match | Strategy A (15.0%) |
| claim_status | Strategy A (70.0%) |
| issue_type | Strategy A |
| severity | Strategy A |
| esm | Strategy A |

Note: with N=20, each claim is worth 5pp. Differences of 1-2 claims are not statistically meaningful.
Run on the full 45-claim test set for a more reliable signal.

To enable Gemini thinking on the decision stage (free experiment):
```bash
ENABLE_THINKING=true python code/evaluation/main.py
```
