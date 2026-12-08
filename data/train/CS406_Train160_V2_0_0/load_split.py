"""Train160 split membership and admission checks. No image decoding."""
import json
from pathlib import Path


ASSIGNMENT = "CS406_Train160_train_v2_0"
ROLE = "train_final"
FINAL = "final_after_TRN"


def load_manifest(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc["assignment_id"] != ASSIGNMENT or doc["schema_version"] != "2.0":
        raise ValueError("Unexpected Train160 split assignment")
    index = {row["source_family_id"]: row for row in doc["families"]}
    if len(index) != len(doc["families"]):
        raise ValueError("Duplicate source family")
    return doc, index


def require_train_member(index, family_id, pair_id):
    family = index.get(family_id)
    if family is None or family["split"] != "train" or family["pair_id"] != pair_id:
        raise ValueError("Family/pair is not assigned to Train160")
    return family


def require_training_asset(doc, index, row):
    if row.get("assignment_id") != doc["assignment_id"]:
        raise ValueError("Asset belongs to another split assignment")
    family = require_train_member(index, row.get("source_family_id"), row.get("pair_id"))
    if row.get("role") != ROLE or row.get("asset_type") != FINAL:
        raise ValueError("Only selected final TRN assets can enter train")
    if doc["release_status"] != "released" or family["source_state"] != "accepted_for_release":
        raise ValueError("Train160 membership is planned; the release gate is closed")
    return family
