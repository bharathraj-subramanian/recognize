"""Labelled evaluation on real files: false accepts and false rejects of the final decision, and each check on its own.

    python -m eval.field_eval <manifest.csv>  [--out eval/reports]

The manifest (see eval/field_cases.example.csv) lists one case per row: an anonymised id, the label (genuine or fraud),
the attack scenario, file paths relative to the manifest, the claimed identity, and "fresh" in the challenge column to
issue a new challenge for that case (a replayed recording then has to say digits it cannot know). Cases run through the
dashboard's own upload path into a throwaway database, in manifest order, so duplicate checks see earlier cases.

Decisions: approve = accepted; review or insufficient evidence = sent to a person; reject recommended = rejected.
  false accept = a fraud case approved;  false reject = a genuine case rejected.
A case sent to a person is neither: it is counted separately, because a reviewer still has to decide it.
Real people's files stay where the manifest is; the reports hold ids, labels and outcomes only."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FILES = ("selfie", "document", "video", "audio")
OUTCOME = {"approve": "accepted", "review": "referred", "insufficient_evidence": "referred", "reject_recommended": "rejected"}


# detector -> scenario prefix of the fraud cases it is meant to catch; its AUC compares those with every other case's score
DETECTS = {"FACE.IMG.GENERATED": "ai_", "FACE.VIDEO.TEMPORAL": "ai_", "VOICE.SPOOF.CLS": "synthetic_voice"}


def verdict(c) -> bool | None:
    """True = passed, False = points to fraud, None = no verdict. Detectors carry no 'passed': their sign of evidence counts."""
    if c.kind != "artifact":
        return c.passed
    return None if c.detail.get("inconclusive") or c.llr_contribution == 0 else c.llr_contribution < 0


def detector_auc(results: list[dict]) -> dict:
    """Does each detector rank this set's fakes above the rest? None when one side is missing."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for det, prefix in DETECTS.items():
        pts = [(r["scenario"].startswith(prefix), r["detectors"][det]["p"]) for r in results if det in r.get("detectors", {})]
        ys = [y for y, _ in pts]
        if any(ys) and not all(ys):
            out[det] = {"auc": round(float(roc_auc_score(ys, [p for _, p in pts])), 3), "fakes": sum(ys), "others": len(ys) - sum(ys),
                        "fake_p": [round(p, 2) for y, p in pts if y], "other_p": [round(p, 2) for y, p in pts if not y]}
    return out


def summarize(results: list[dict]) -> dict:
    """Rates from per-case results ({label, scenario, band, checks: {check_id: passed}}). Pure: tested without models."""
    by = defaultdict(Counter)
    for r in results:
        by[r["label"]][OUTCOME[r["band"]]] += 1
    n_f, n_g = sum(by["fraud"].values()), sum(by["genuine"].values())
    rate = lambda k, n: k / n if n else None
    scen = defaultdict(Counter)
    for r in results:
        scen[(r["label"], r["scenario"])][OUTCOME[r["band"]]] += 1
    # each check on its own: on fraud cases how often it failed (caught), on genuine cases how often it failed (false alarm)
    per_check = defaultdict(lambda: {"fraud_failed": 0, "fraud_seen": 0, "genuine_failed": 0, "genuine_seen": 0, "inconclusive": 0})
    for r in results:
        for cid, passed in r["checks"].items():
            pc = per_check[cid]
            if passed is None:
                pc["inconclusive"] += 1
                continue
            pc[f"{r['label']}_seen"] += 1
            pc[f"{r['label']}_failed"] += passed is False
    return {
        "n": {"fraud": n_f, "genuine": n_g},
        "false_accept_rate": rate(by["fraud"]["accepted"], n_f),
        "false_reject_rate": rate(by["genuine"]["rejected"], n_g),
        "fraud_rejected_rate": rate(by["fraud"]["rejected"], n_f),
        "fraud_referred_rate": rate(by["fraud"]["referred"], n_f),
        "genuine_accepted_rate": rate(by["genuine"]["accepted"], n_g),
        "genuine_referred_rate": rate(by["genuine"]["referred"], n_g),
        "scenarios": {f"{lab}/{sc}": dict(c) for (lab, sc), c in sorted(scen.items())},
        "checks": dict(sorted(per_check.items())),
        "detector_auc": detector_auc(results),
    }


def report_text(s: dict, results: list[dict]) -> str:
    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"
    out = [f"Field evaluation on real files: {s['n']['genuine']} genuine and {s['n']['fraud']} fraud cases (small: read as counts, not rates).",
           f"FALSE ACCEPT (fraud approved): {pct(s['false_accept_rate'])}   fraud rejected {pct(s['fraud_rejected_rate'])}, "
           f"sent to a person {pct(s['fraud_referred_rate'])}",
           f"FALSE REJECT (genuine rejected): {pct(s['false_reject_rate'])}   genuine approved {pct(s['genuine_accepted_rate'])}, "
           f"sent to a person {pct(s['genuine_referred_rate'])}", "", "By scenario (accepted / referred / rejected):"]
    for k, c in s["scenarios"].items():
        out.append(f"  {k:34s} {c.get('accepted', 0)} / {c.get('referred', 0)} / {c.get('rejected', 0)}")
    out += ["", "Each check on its own (failed on fraud cases = caught; failed on genuine = false alarm; inconclusive = no verdict):"]
    for cid, c in s["checks"].items():
        out.append(f"  {cid:26s} caught {c['fraud_failed']}/{c['fraud_seen']}   false alarms {c['genuine_failed']}/{c['genuine_seen']}"
                   f"   inconclusive {c['inconclusive']}")
    out += ["", "Does each detector rank this set's fakes above everything else (AUC 1.0 = always, 0.5 = chance)?"]
    for det, d in s["detector_auc"].items():
        out.append(f"  {det:26s} AUC {d['auc']:.2f} on {d['fakes']} fakes vs {d['others']} others; "
                   f"fakes p {min(d['fake_p']):.2f}-{max(d['fake_p']):.2f}, others p {min(d['other_p']):.2f}-{max(d['other_p']):.2f}")
    out += ["", "Cases:"]
    for r in results:
        out.append(f"  {r['id']:46s} {r['label']:8s} {r['scenario']:22s} -> {r['band']:22s} risk {r['risk']}  "
                   f"rules {','.join(r['rules']) or '-'}  {r['ms'] / 1000:.1f} s")
    return "\n".join(out) + "\n"


def main() -> None:
    from idv import session, store
    from idv.uploads import Upload, UploadError, run_uploaded_case

    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    a = ap.parse_args()
    base = a.manifest.parent
    rows = list(csv.DictReader(a.manifest.open(encoding="utf-8")))
    results = []
    with tempfile.TemporaryDirectory(prefix="idv_field_") as td:
        dbs: dict[str, object] = {}
        for i, row in enumerate(rows):
            # each case gets its own database, so one test case's face cannot fire the duplicate rule on another;
            # rows that name the same group share one (to test a face reused under a second identity on purpose)
            group = row.get("group") or f"_case{i}"
            if group not in dbs:   # not setdefault: that would open (and leak) a connection on every row
                dbs[group] = store.connect(Path(td) / f"{len(dbs)}.db")
            con = dbs[group]
            up = {k: Upload(Path(row[k]).name, (base / row[k]).read_bytes()) for k in FILES if row.get(k)}
            ch = session.issue_challenge() if row.get("challenge") == "fresh" else None
            t = time.perf_counter()
            try:
                case = run_uploaded_case(**up, mrz_text=row.get("mrz", "").replace("|", "\n"), name=row.get("name", ""),
                                         doc_number=row.get("doc_number", ""), challenge=ch, con=con)
            except UploadError as e:
                print(f"{row['id']}: upload rejected ({e})")
                continue
            ms = int((time.perf_counter() - t) * 1000)
            results.append({"id": row["id"], "label": row["label"], "scenario": row["scenario"], "band": case.band,
                            "risk": case.risk, "rules": case.rules_fired, "ms": ms,
                            "checks": {c.check_id: verdict(c) for c in case.checks},
                            "detectors": {c.check_id: {"p": round(c.p_synthetic, 3), "q": round(c.quality, 2),
                                                       "inconclusive": bool(c.detail.get("inconclusive"))}
                                          for c in case.checks if c.p_synthetic is not None},
                            "errors": sorted(case.worker_errors)})   # no explanation text: it can quote a masked ID number
            print(f"{row['id']:46s} {row['label']:8s} -> {case.band:22s} risk {case.risk}  {case.rules_fired}  {ms / 1000:.1f} s")
        for con in dbs.values():
            con.close()
    s = summarize(results)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "field_metrics.txt").write_text(report_text(s, results), encoding="utf-8")
    (a.out / "field_results.json").write_text(json.dumps({"summary": s, "cases": results}, indent=1), encoding="utf-8")
    print(report_text(s, results))


if __name__ == "__main__":
    main()
