"""Integrity and lineage checks for the portable Train160 v2.0 package."""
import argparse
import copy
import hashlib
import json
import re
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path, PurePosixPath
import unicodedata

import numpy as np
from PIL import Image

from load_split import load_manifest, require_training_asset

VERSION = "2.0.0"
MANIFEST = "TRAIN160_PAIRED_MANIFEST.json"
ROUNDS = tuple(f"R{i:02}" for i in range(1, 11))
PAIR_IDS = tuple(f"P{i:03}" for i in range(1, 161))
KEYS = {(p, r) for p in PAIR_IDS for r in ROUNDS}
GROUPS = dict.fromkeys(("vi_tone", "decimal", "compare", "operator"), 40)
ORIGINS = dict(historical=240, stage3_trial=82, stage4_new=518, stage5a_new=760,
               stage5b_new=800, stage5c_new=800)


def need(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seal(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def relative_parts(name):
    need(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name),
         f"Invalid relative asset path: {name}")
    parts = PurePosixPath(name).parts
    need(all(p not in (".", "..") and not p.endswith(".") and
             p.split(".")[0].upper() not in {"CON", "PRN", "AUX", "NUL", *[f"{k}{i}" for k in ("COM", "LPT") for i in range(1, 10)]}
             for p in name.split("/")), f"Unsafe asset path: {name}")
    return parts


def asset_path(root, name):
    root = Path(root).resolve()
    path = root.joinpath(*relative_parts(name)).resolve()
    need(path.is_relative_to(root), f"Asset leaves the package: {name}")
    return path


def check_ref(root, ref):
    path = asset_path(root, ref["path"])
    need(path.is_file() and sha(path) == ref["sha256"], f"Asset SHA mismatch: {ref['path']}")
    return path


def verify_inventory(root):
    root = Path(root).resolve()
    inventory = read(root / "INVENTORY.json")
    files = inventory["files"]
    names = [x["path"] for x in files]
    need(len({n.casefold() for n in names}) == len(names), "Duplicate inventory name")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    need(actual == set(names) | {"INVENTORY.json"}, "Missing or unexpected files in inventory")
    for entry in files:
        need(check_ref(root, entry).stat().st_size == entry["bytes"], f"Asset size mismatch: {entry['path']}")
    return len(files), sum(x["bytes"] for x in files)


def split_audit(families):
    owners = {}
    counts = Counter(row["split"] for row in families)
    for row in families:
        tokens = {row["source_family_id"], *row.get("aliases", []), *row.get("related_family_ids", [])}
        if row.get("source_content_id"):
            tokens.add(row["source_content_id"])
        entries = {("lineage", t) for t in tokens}
        entries.update(("content_sha256", x) for x in row.get("content_asset_sha256", []))
        for key in entries:
            need(owners.setdefault(key, row["split"]) == row["split"], f"Cross-split source or asset: {key}")
    return {split: counts[split] for split in ("train", "val", "test")}


def read_image(root, ref, mode, size=(384, 384), *, verify_hash=True):
    path = check_ref(root, ref) if verify_hash else asset_path(root, ref["path"])
    with Image.open(path) as image:
        need(image.mode == mode and image.size == size, f"Image mode or shape: {ref['path']}")
        return np.asarray(image).copy()


def validate_clean(root, source, verify_hash):
    def img(ref, mode, size):
        return read_image(root, ref, mode, size, verify_hash=verify_hash)

    a, b, c, d = source["crop_xyxy"]
    need(0 <= a < c <= 1280 and 0 <= b < d <= 720 and c-a == d-b == 384, "Clean crop coordinates")
    full = []
    for v in source["variants"]:
        original = img(v["source_full"], "RGB", (1280, 720))
        crop = img(v["clean"], "RGB", (384, 384))
        need(np.array_equal(original[b:d, a:c], crop), "Crop differs from full clean")
        raw = check_ref(root, v["transcript_full"]).read_bytes()
        transcript = raw.decode("utf-8")
        need(transcript == unicodedata.normalize("NFC", transcript) and v["target"] in transcript,
             "Transcript/target Unicode mismatch")
        full.append(original)
    delta = (full[0] != full[1]).any(axis=2)
    masks = {label:img(source[f"{label}_full"],"L",(1280,720)) for label in ("R","M")}
    need(delta.any() and np.array_equal(masks["M"], delta.astype(np.uint8)*255) and (masks["R"][delta] == 255).all(),
         "Full R/M disagrees with clean")
    x, y, z, t = source["roi_xyxy_in_crop"]
    roi = np.zeros((384,384), dtype=np.uint8)
    need(0 <= x < z <= 384 and 0 <= y < t <= 384,"ROI outside crop")
    roi[y:t,x:z] = 255
    need(np.isin(masks["R"], (0,255)).all(), "Full R is not binary")
    for label in ("R","M"):
        crop_mask = img(source[label],"L",(384,384))
        need(np.array_equal(crop_mask, masks[label][b:d, a:c]), f"Crop {label} disagrees with full")
        if label == "R":
            need(np.array_equal(crop_mask, roi), "R bbox disagrees with mask")


def validate_manifest(root, document=None, *, full_clean=False):
    root = Path(root).resolve()
    doc = read(root / MANIFEST) if document is None else document
    need((doc["version"], doc["schema_version"], doc["purpose"]) == (VERSION, "2.0", "train"), "Wrong release schema")
    base, _ = load_manifest(check_ref(root, doc["input_split"]))
    release, families = load_manifest(check_ref(root, doc["split_manifest"]))
    need(release["parent_split_sha256"] == doc["input_split"]["sha256"] and
         release["assignment_id"] == doc["assignment_id"] == base["assignment_id"], "Split binding differs")
    split_counts = split_audit(release["families"])
    need(release == dict(base, release_status="released", parent_split_sha256=doc["input_split"]["sha256"],
                         families=[dict(r, source_state="accepted_for_release") if r["split"] == "train" else r
                                   for r in base["families"]]), "Release changed split membership or policy")
    source_doc = read(check_ref(root, doc["source_roster"]))
    sources = {r["pair_id"]: r for r in source_doc["pairs"]}
    need(len(source_doc["pairs"]) == 160 and set(sources) == set(PAIR_IDS), "Missing or duplicate source roster key")
    bank = read(check_ref(root, doc["recipe_bank"]))
    recipe_by_round = {r["round"]: r for r in bank["recipes"]}
    need(list(recipe_by_round) == list(ROUNDS) and len(bank["recipes"]) == 10, "Recipe rounds differ")

    @cache
    def indexed(path, sha256):
        file = check_ref(root, dict(path=path, sha256=sha256))
        records = [json.loads(line) for line in file.read_text("utf-8").splitlines() if line]
        data = {(r["pair_id"],r["round"],r["variant"]):r for r in records}
        need(len(records) == len(data), "Duplicate runtime variant key")
        return data

    @cache
    def run_doc(path, sha256):
        return read(check_ref(root,dict(path=path,sha256=sha256)))

    keys, patches = set(), set()
    origins = Counter()
    for row in doc["samples"]:
        pid, rn = row["pair_id"], row["round"]
        key = pid, rn
        need(key in KEYS and key not in keys, f"Duplicate or unexpected pair–round: {key}")
        keys.add(key)
        need(row["split"] == "train", "Historical val or other non-train row")
        family = require_training_asset(release,families,row)
        source = sources[pid]
        need(row["source_family_id"] == source["source_family_id"] and row["group"] == source["group"] == family["group"] and
             row["revision"] == family.get("design_revision",family.get("pair_revision")), "Family or design revision binding")
        for field in ("revision","label_revision","subtype","crop_xyxy","roi_xyxy_in_crop","R","M","render_id"):
            need(row[field] == source[field], f"Source render binding: {pid} {field}")
        recipe = recipe_by_round[rn]
        bank_sha = doc["recipe_bank"]["sha256"]
        if row["origin"] == "historical":
            need(pid <= "P040" and rn in ROUNDS[:3],"Historical asset outside approved scope")
            bank_sha = bank["parent_bank"]["sha256"]
        need(row["recipe_bank_sha256"] == bank_sha and row["recipe_id"] == recipe["recipe_id"] and
             row["recipe_sha256"] == recipe["recipe_sha256"] and row["actual_mib"] == recipe["mib"] and
             row["foreground_sha256"] == recipe["foreground_tensor"]["sha256"] and
             row["patch_rgb_sha256"] == recipe["patch_rgb"]["sha256"], "Recipe, round or MIB binding")
        run = run_doc(**row["source_run"])
        need(run["recipe_bank_sha256"] == bank_sha and rn in run["expected_rounds"] and
             not run["verification_only"] and run["pairing_mode"] == "shared_recipe" and
             run["model"]["checkpoint_sha256"] == bank["bindings"]["checkpoint"] and
             run["model"]["config_sha256"] == bank["bindings"]["config"] and run["inference"]["eval"] and
             run["inference"]["no_grad"], "Run config, checkpoint or mode binding")
        records = indexed(**row["source_manifest"])
        variants = row["variants"]
        need([v["variant"] for v in variants] == [0,1], "Expected exactly v0 then v1")
        runtime = []
        for v, canonical in zip(variants,source["variants"],strict=True):
            i = v["variant"]
            t = records.get((pid,rn,i))
            need(t is not None and not t["verification_only"] and t["source_type"] == "synthetic" and
                 t["run_id"] == run["run_id"] and t["pairing_mode"] == "shared_recipe", "Missing, replay or non-synthetic runtime record")
            for field in ("variant","target","source_full","clean","transcript_full"):
                need(v[field] == canonical[field], f"Canonical variant mapping: {key} v{i} {field}")
            need(t["source_family_id"] == row["source_family_id"] and t["target_text"] == v["target"] and
                 t["label_metadata_revision"] == row["label_revision"] and t["clean_crop_xyxy"] == row["crop_xyxy"] and
                 t["roi_xyxy_in_crop"] == row["roi_xyxy_in_crop"] and t["seed"] == v["seed"], "Variant runtime mapping")
            need(t["recipe_bank_sha256"] == bank_sha and t["recipe_sha256"] == row["recipe_sha256"] and
                 t["actual_mib"] == row["actual_mib"] and t["foreground_runtime"]["sha256"] == row["foreground_sha256"] and
                 t["patch_rgb_runtime"]["sha256"] == row["patch_rgb_sha256"] and
                 t["config_sha256"] == bank["bindings"]["config"] and t["checkpoint_sha256"] == bank["bindings"]["checkpoint"],
                 "Variant recipe/runtime mismatch")
            need(t["clean_sha256"] == v["clean"]["sha256"] and t["clean_source"]["sha256"] == v["source_full"]["sha256"] and
                 all(t["labels"][k]["sha256"] == row[k]["sha256"] for k in ("R","M")), "Clean or label runtime hash mismatch")
            ref = v["noisy"]
            need(ref["path"] == f"assets/{pid}/final/{rn}_v{i}.png" and ref["sha256"] == t["synthetic_sha256"] and
                 ref["sha256"] not in patches, "Final asset, variant or round binding")
            patches.add(ref["sha256"])
            runtime.append(t)
        for field in ("pattern","pattern_preprocessing","actual_mib","foreground_runtime","patch_rgb_runtime"):
            need(runtime[0][field] == runtime[1][field], f"Runtime pairing mismatch: {key} {field}")
        origins[row["origin"]] += 2

    need(keys == KEYS and len(patches) == 3200, "Missing pair–round or final variant")
    need(origins == ORIGINS and Counter(r["group"] for r in sources.values()) == GROUPS and
         Counter(r["subtype"] for r in sources.values() if r["group"] == "compare") == {"lt_le":20,"gt_ge":20}, "Release quotas")
    for field in ("clean","source_full"):
        need(len({v[field]["sha256"] for r in sources.values() for v in r["variants"]}) == 320, f"Duplicate {field}")
    need(split_counts["train"] == 160 and len({r["source_family_id"] for r in sources.values()}) == 160, "Family count")
    need(doc["counts"] == dict(source_families=160,clean_full=320,clean_crop=320,pair_rounds=1600,final_patches=3200,
                               by_origin=ORIGINS), "Declared release count")
    if full_clean:
        for source in sources.values():
            validate_clean(root,source,True)
            pid = source["pair_id"]
            meta = read(check_ref(root,source["metadata"]))
            need(source["render_id"] == seal(dict(metadata=source["metadata"]["sha256"],revision=source["revision"],
                 assets=[v["source_full"]["sha256"] for v in source["variants"]],crop=source["crop_xyxy"],
                 masks=[source[k]["sha256"] for k in ("R","M")])), f"Render ID disagrees: {pid}")
            if pid > "P040":
                need(seal(meta["lesson"]) == source["materialization"]["lesson_sha256"] and
                     meta["target_values"] == [v["target"] for v in source["variants"]] and
                     meta["source_family_id"] == source["source_family_id"], f"Render lineage disagrees: {pid}")
    return doc


def negative_tests(root, doc):
    def reject(name, mutate, message):
        fixture = copy.deepcopy(doc)
        mutate(fixture)
        try:
            validate_manifest(root,fixture)
        except ValueError as exc:
            need(message in str(exc), f"Wrong failure for {name}: {exc}")
            print(f"REJECT {name}: {exc}")
        else:
            raise ValueError(f"Invalid fixture was accepted: {name}")

    reject("missing_pair_round", lambda d:d["samples"].pop(), "Missing pair–round")
    reject("duplicate_pair_round", lambda d:d["samples"].append(d["samples"][0]), "Duplicate or unexpected pair–round")
    reject("other_round_variant", lambda d:d["samples"][0]["variants"][0].update(noisy=d["samples"][1]["variants"][0]["noisy"]),
           "Final asset, variant or round binding")
    reject("missing_variant",lambda d:d["samples"][0]["variants"].pop(),"Expected exactly v0 then v1")
    reject("swapped_variants",lambda d:d["samples"][0]["variants"].reverse(),"Expected exactly v0 then v1")
    reject("historical_val",lambda d:d["samples"][0].update(split="val",role="val"),"Historical val")
    for kind in ("camera_evidence","mib_intermediate","replay","unselected_trial","preview"):
        reject(kind,lambda d:d["samples"][0].update(asset_type=kind),"Only selected final TRN")
    base = dict(source_family_id="train-family",split="train",aliases=["alias"],content_asset_sha256=["same-sha"])
    for keyword, value in (("source_family_id","train-family"),("aliases",["alias"]),("content_asset_sha256",["same-sha"])):
        rival = dict(source_family_id="heldout-family",split="test")
        rival[keyword] = value
        try:
            split_audit([base,rival])
        except ValueError as exc:
            need("Cross-split" in str(exc),"Wrong held-out fixture failure")
            print(f"REJECT cross_split_{keyword}: {exc}")
        else:
            raise ValueError(f"Cross-split case accepted: {keyword}")
    with tempfile.TemporaryDirectory(prefix="cs406_train160_") as tmp:
        ref = dict(doc["samples"][0]["variants"][0]["noisy"],path="damaged.png")
        original = asset_path(root,doc["samples"][0]["variants"][0]["noisy"]["path"]).read_bytes()
        (Path(tmp)/ref["path"]).write_bytes(original[:-1]+bytes([original[-1]^1]))
        try:
            check_ref(Path(tmp),ref)
        except ValueError as exc:
            need("Asset SHA mismatch" in str(exc),"Wrong hash fixture failure")
            print(f"REJECT corrupted_asset_sha: {exc}")
        else:
            raise ValueError("Corrupted byte accepted")
    print("PASS: 15 negative checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--negative-tests",action="store_true")
    args = parser.parse_args()
    count, size = verify_inventory(args.root)
    print(f"PASS: inventory {count} files / {size} bytes")
    document = validate_manifest(args.root, full_clean=True)
    print("PASS: 160 families, 320 full/crop mappings and 1600 pair–rounds / 3200 final patch bindings")
    if args.negative_tests:
        negative_tests(args.root,document)
