# DATA-MODEL.md

Conceptual model. Physical tables are in [SCHEMA.md](SCHEMA.md). Source of truth: `idv/schema.py` and `idv/store.py`.

## Entities
```
Session (challenge)  ──issues nonce──▶  Case ──has many──▶ Check (evidence record)
                                          │                    │
                                          │                    └─ cited by ─▶ ExplanationLine
                                          ├──has many──▶ Decision (reviewer verdict, becomes a label)
                                          ├──has many──▶ AuditEvent
                                          └──has many──▶ Embedding (face / voice, for duplicate search)
```

| Entity | Meaning | Where it lives |
|---|---|---|
| **Challenge** | Server-issued nonce: 6 digits, head direction, HMAC-signed, 30 s expiry. Not persisted; the signed token carries it. | `idv/session.py` |
| **Case** | One verification attempt for one claimed person. Holds risk, band, modalities used, rules fired, explanation, timings. | `cases` table (body = full JSON) |
| **Check** | One evidence record from one detector or consistency test. **The only source for the dashboard and explanations.** | inside `Case.checks` |
| **ExplanationLine** | A sentence plus the check IDs it cites. Dropped if uncited or citing a missing check. | inside `Case.explanation` |
| **Decision** | Reviewer verdict (approve/reject/escalate) with a mandatory reason code. Intended as a training label. | `decisions` table |
| **AuditEvent** | Who did what, when; includes model versions used to score a case. | `audit` table |
| **Embedding** | L2-normalised face/voice vector tagged with the claimed identity, for cross-application duplicate search. | `embeddings` table |
| **Fuser** | Learned weights, fixed prior intercept, isotonic knots. A file, not a DB row. | `eval/fuser.json` |

## Check semantics
- `kind`: `artifact` (is this file synthetic? has `p_synthetic`), `consistency` (do pieces agree? has `passed`, `expected`, `observed`), `rule`.
- `llr_contribution`: log-likelihood ratio toward "synthetic" (positive = riskier). `quality` in [0,1] scales it in fusion.
- `modality` may be compound (`voice+session`, `face+document`). The `session` part is ignored when counting usable modalities.
- Canonical check IDs live in three places that must stay in sync: `rules.CHECK_TO_RULE`, `explain.TEMPLATES`, `eval/make_synthetic_cases.py`.
- Document checks from the card image (`idv/workers/idcard.py`): `DOC.QR.SIGNATURE` (UIDAI signature; failure -> R1),
  `DOC.QR.PHOTO_MATCH` (signed QR photo vs selfie; R4), `DOC.QR.FIELDS` (claimed vs signed name; R6), `DOC.ID.NUMBER`
  (number rules per card type; a sure failure fires R9 = review 40: a crude fake or an OCR misread), `DOC.FIELD.NAME_VS_CLAIM` (R6), `DOC.VALIDITY` (licence expiry; R7). They are in
  `CHECK_TO_RULE` and `TEMPLATES` but not yet in the fuser's training slots, so they act through the rules: a failure raises
  the risk floor, a pass does not lower the score. Add them to `make_synthetic_cases.py` and retrain the fuser to change that.
- `passed = None` means "could not tell" (e.g. OCR confidence below 0.5, or an Aadhaar QR too small to read): never evidence.

## Case lifecycle
1. Challenge issued (optional) → evidence submitted.
2. Workers emit `Check`s; absent or failed models emit nothing.
3. `rules.evaluate_rules` → floors; `fusion.fuse` → risk, band (or abstain); `explain.build_explanation`.
4. `store.save_case` writes the case and an audit event; embeddings are stored after scoring.
5. A reviewer records a `Decision` (audit event written).

## Invariants
- Rules can only raise risk. Missing modality contributes LLR 0. R8 (artifact check with p>=0.9, quality>=0.7) floors risk at 40, i.e. review, and never rejects on its own.
- Abstain (`risk = null`, band `insufficient_evidence`) when fewer than 2 modalities have quality ≥ 0.5 and no rule fired.
- A reason code is required for every decision (`store.add_decision` raises otherwise).
- Duplicate search only flags a match linked to a *different* identity than the current case.
- Raw media is not stored in the DB. Only checks, embeddings and artifact references are.
