# RLS-POLICIES.md

## Current state: no row-level security, and no authentication
SQLite has no RLS, and the Streamlit app has no login. Anyone who can open the app can read every case and record decisions as any reviewer name typed into the form. **This is acceptable only for local prototyping with simulated data. Do not load real biometric or identity data into this build.**

## Why this matters here
Cases contain face/voice embeddings and identity data. These are biometric personal data (PDPA, DPDP Act 2023, GDPR-style regimes): consent, purpose limitation, retention limits and access control apply (PDF risk 13).

## Target roles (for the Postgres move)
| Role | Cases | Evidence artifacts | Decisions | Audit | Embeddings / dedup | Metrics |
|---|---|---|---|---|---|---|
| `applicant` (capture client) | create own via session only; read **no** scores | upload only | – | – | – | – |
| `reviewer` | read assigned/queue cases | read via signed URL | insert own | read own | read similarity results only | read |
| `lead` | read all | read | insert; may overturn | read all | read | read |
| `admin` / `dpo` | read all | read; delete (retention) | – | read all | delete (erasure) | read |
| `service` (workers) | insert/update | write | – | insert | read/write | – |

Key rules from the PDF to enforce at the data layer:
- **Never return raw scores or check details to the applicant** (it helps adversarial optimisation; PDF risk 7).
- Decisions are **append-only**; reviewers cannot edit or delete past decisions or audit rows.
- Raw media TTL (e.g. 30 days) and deletion after decision; keep embeddings/artifacts only.

## Sketch (Postgres)
```sql
ALTER TABLE cases ENABLE ROW LEVEL SECURITY;
CREATE POLICY reviewer_read ON cases FOR SELECT
  USING (current_setting('app.role') IN ('reviewer','lead','admin'));
CREATE POLICY service_write ON cases FOR INSERT
  WITH CHECK (current_setting('app.role') = 'service');

ALTER TABLE decisions ENABLE ROW LEVEL SECURITY;
CREATE POLICY reviewer_insert ON decisions FOR INSERT
  WITH CHECK (current_setting('app.role') IN ('reviewer','lead')
              AND reviewer = current_setting('app.user'));
-- no UPDATE/DELETE policy on decisions or audit => append-only

ALTER TABLE embeddings ENABLE ROW LEVEL SECURITY;
CREATE POLICY emb_service ON embeddings USING (current_setting('app.role') = 'service');
```
Set `app.role` / `app.user` per connection from the authenticated identity (not from form input).

## Interim hardening in this codebase (not done yet)
- Authentication in front of Streamlit; derive `reviewer` from the login, not a text box.
- Make `decisions`/`audit` append-only via triggers that raise on UPDATE/DELETE.
- Encrypt `data/idv.db` at rest; set `IDV_SECRET` (the HMAC key in `idv/session.py` defaults to a dev-only string).
- Retention job to purge embeddings/media per policy.
