"""Record a USER-DIRECTED bulk approval for every still-pending sample of a review package.

This is NOT individual visual confirmation. The person named with --reviewer told Claude in chat that they had
checked the images and asked for all pending samples to be approved under their name. Every record written here
carries `bulk_user_attested = true` and `individual_visual_confirmation = false`, so later steps can report these
labels as a separate, lower-trust tier ("user-attested") instead of passing them off as per-image verified.
Candidate labels are approved UNCHANGED; AI suggestions are not applied. Run with the review server stopped.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotation_review_server import ReviewStore, _read_label_text  # noqa: E402

NOTE = (
    "Bulk-approved at the reviewer's direction (reviewer states all images were checked). "
    "Not individually confirmed in the review tool. Candidate labels unchanged; AI suggestions not applied."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--reviewer", required=True)
    args = ap.parse_args()
    store = ReviewStore(args.package)
    if store.decisions_path.is_file():
        backup = store.decisions_path.with_name(f"review_decisions.backup-{time.strftime('%Y%m%d-%H%M%S')}.json")
        shutil.copy2(store.decisions_path, backup)
        print("backup:", backup.name)
    existing = store._load_decisions()
    done = 0
    for review_id, row in store.samples.items():
        if existing.get(review_id, {}).get("status"):
            continue  # never overwrite a decision that already exists
        candidate = _read_label_text(store._package_path(row["label_copy"]))
        store.save_decision(review_id, "APPROVED", args.reviewer, NOTE, candidate)
        done += 1
    decisions = store._load_decisions()
    for review_id, decision in decisions.items():
        if decision.get("notes") == NOTE:
            decision["bulk_user_attested"] = True
            decision["individual_visual_confirmation"] = False
    store.decisions_path.write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    print(f"approved {done} pending samples as '{args.reviewer}' (bulk_user_attested). total decisions: {len(decisions)}")


if __name__ == "__main__":
    main()
