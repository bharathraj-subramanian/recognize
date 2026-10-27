# SCHEMA.md

Physical schema. DB: SQLite at `data/idv.db` (override with `IDV_DB`; `:memory:` for tests). Created by `store.connect()` with `CREATE TABLE IF NOT EXISTS`. See [DATA-MODEL.md](DATA-MODEL.md) for meaning.

## Tables
```sql
CREATE TABLE cases(
  case_id    TEXT PRIMARY KEY,   -- "c_" + 8 hex chars
  risk       INTEGER,            -- NULL when the system abstained
  band       TEXT,               -- approve | review | reject_recommended | insufficient_evidence
  created_at REAL,               -- unix seconds
  body       TEXT                -- full Case as JSON (pydantic model_dump_json)
);
CREATE TABLE decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  case_id TEXT, verdict TEXT,    -- approve | reject | escalate
  reason_code TEXT,              -- mandatory, non-empty
  note TEXT, reviewer TEXT, at REAL
);
CREATE TABLE audit(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at REAL, actor TEXT, action TEXT,   -- e.g. case_scored, decision:reject
  case_id TEXT, detail TEXT           -- JSON or reason code
);
CREATE TABLE embeddings(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  case_id TEXT, kind TEXT,       -- face | voice
  identity TEXT,                 -- store.identity_key: "NUMBER|NAME", upper-case, spaces collapsed
  vec BLOB                       -- float32, L2-normalised
);
```
No foreign keys or indexes are declared yet. Add `INDEX embeddings(kind)` and `decisions(case_id)` if volume grows; duplicate search is a full scan with numpy.

## Case JSON (`Case.body`)
| Field | Type | Notes |
|---|---|---|
| `case_id` | str | |
| `status` | str | `completed` |
| `risk` | int \| null | 0–100 |
| `band` | enum | see above |
| `modalities_used` | list[str] | modalities with a check of quality ≥ 0.5 and \|LLR\| ≥ 0.05 ("session" excluded) |
| `checks` | list[Check] | |
| `rules_fired` | list[str] | `R1`–`R8` |
| `explanation` | list[{text, cites[]}] | every line cites existing check IDs |
| `timings_ms` | dict[str,int] | per stage plus `total` |
| `claimed` | dict | e.g. `{name, doc_number}` |
| `created_at` | float | |

### Check
`check_id, modality, kind, p_synthetic?, quality (default 1), llr_contribution (default 0), passed?, expected?, observed?, artifact_url?, spans[{start_s,end_s,score}], model_version, detail{}`

Full machine-readable schema: `Case.model_json_schema()` (pydantic v2).

## Fuser file (`eval/fuser.json`)
```json
{"slots": ["FACE.IMG.GENERATED", "..."], "weights": [/* 2*len(slots): positive parts then negative parts */],
 "bias": -0.4, "cal_x": [/* isotonic knots */], "cal_y": [/* ... */]}
```
Prediction: `sigmoid(bias + features @ weights)` → `np.interp(p, cal_x, cal_y)`. If the file is absent, an untrained unit-weight default is used. Changing `slots` invalidates existing files; retrain with `python -m eval.train_fuser`.

## Evidence JSON vs the PDF
The PDF (section 6.3) shows `p_synthetic`, `quality`, `llr_contribution`, `artifact_url`, `spans`, `model_version`, `expected/observed/passed`. All are present. `artifact_url` is declared but no worker produces artifacts yet.
