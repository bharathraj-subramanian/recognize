# MIGRATIONS.md

## Current state: there is no migration system
The schema is applied idempotently on every `store.connect()` via `CREATE TABLE IF NOT EXISTS` (`idv/store.py`). That creates missing tables but **cannot alter existing ones**. There is no version table.

## Rules until a real migration tool exists
1. **Additive only.** New nullable columns or new tables. Because `IF NOT EXISTS` will not add a column to an existing DB, either add it with an explicit `ALTER TABLE` guarded by `PRAGMA table_info`, or delete `data/idv.db` (it is dev data and is gitignored).
2. **Case JSON is the flexible part.** `cases.body` holds the whole `Case`. Adding an optional field to `idv/schema.py` with a default needs no DB change; old rows still load.
3. **Renaming a check ID or fuser slot** breaks old cases' explanations and invalidates `eval/fuser.json`. Update `rules.CHECK_TO_RULE`, `explain.TEMPLATES`, `eval/make_synthetic_cases.py`, then retrain the fuser and reseed.
4. Never change the meaning of `llr_contribution` (positive = riskier) without retraining and bumping `model_version` on the affected checks.

## When to introduce versioning
Before the first deployment with data worth keeping. Suggested: a `schema_version` table and ordered numbered SQL files in `migrations/` (`001_init.sql` = current schema), applied by a small runner in `store.connect()`.

## Planned move: SQLite → Postgres (+ pgvector, MinIO)
The PDF's production stack. Steps when needed:
1. Adopt Alembic (or numbered SQL) with `001_init` matching [SCHEMA.md](SCHEMA.md).
2. `cases.body` → `JSONB`; add generated/indexed columns for `risk`, `band`, `created_at`.
3. `embeddings.vec` → `vector(512)` (pgvector) with an ANN index; replace `store.find_duplicates` full scan.
4. Add FKs: `decisions.case_id`, `audit.case_id`, `embeddings.case_id` → `cases.case_id`.
5. Move media/artifacts to object storage and populate `Check.artifact_url` with signed URLs.
6. Apply the policies in [RLS-POLICIES.md](RLS-POLICIES.md).
Data copy: export each table to rows; `body` is already JSON; vectors are raw float32 → decode with `np.frombuffer`.

## Fuser/model versioning
Not a DB migration but equally breaking: each `Check.model_version` is recorded in the audit log on scoring. Record the `fuser.json` hash alongside it when the fuser changes.
