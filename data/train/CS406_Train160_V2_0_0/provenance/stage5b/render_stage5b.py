"""Materialize and verify the approved Stage 5B clean content."""
import shutil
import sys
from collections import Counter
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT.parent
STAGE4=CHECKPOINT/"stage4_v1_0"
STAGE5A=CHECKPOINT/"stage5a_v1_0"
sys.path[:0]=[str(CHECKPOINT),str(STAGE4),str(STAGE5A)]
import stage2
import render_stage5a as clean5a
from run_stage4 import ARCHIVE,BANK_FILE,GEN,SPLIT_FILE,STAGE3,need,ref,sha,shared,write_prepared
from run_stage3 import baseline
from load_split import load_manifest, require_train_member

PAIR_IDS={f"P{i:03}" for i in range(81,121)}
EXPECTED=Counter(vi=10,dec=10,lt=3,gt=7,op=10)
DECIMAL_REVISIONS={
    "P082":["1.6","16"],"P083":["2.5","25"],"P088":["4.5","45"],
    "P104":["2.4","24"],"P111":["5.5","55"],"P116":["6.7","67"],
}
CODES={
    "P095":"def next_state(table, state, event):\n    return table.get((state, event))\n",
    "P098":"def advance(index, capacity):\n    return (index + 1) % capacity\n",
    "P110":"from unicodedata import normalize\ndef ocr_key(value):\n    return normalize('NFC', value)\n",
    "P111":"from math import floor, ceil\ndef cover_pixels(x, width):\n    return floor(x), ceil(x + width)\n",
    "P112":"def split_score(record):\n    return record['confidence']\n",
}
PRIOR=((STAGE4,"STAGE4_PAIRED_MANIFEST.json","STAGE4_FINGERPRINTS.json","linked_assets"),
       (STAGE5A,"STAGE5A_PAIRED_MANIFEST.json","STAGE5A_FINGERPRINTS.json","selected_assets"))


def inputs():
    base=baseline()
    split,families=load_manifest(SPLIT_FILE)
    split_hash=sha(SPLIT_FILE)
    bank_hash=sha(BANK_FILE)
    stage3_hash=sha(STAGE3/"STAGE3_FINGERPRINTS.json")
    stage3=shared.read(STAGE3/"STAGE3_FINGERPRINTS.json")
    need(bank_hash==stage3["recipe_bank_sha256"] and
         stage3["checkpoint"]["sha256"]==base["stage12_fingerprint_sha256"],"Stage 3 checkpoint or bank drift")
    bank=shared.check_bank(BANK_FILE,bank_hash,GEN["config"],GEN["checkpoint"],GEN["repo"])
    prior_rows=[]
    prior_locks=[]
    checked_assets={}
    for path,manifest_name,fingerprint,key in PRIOR:
        doc=shared.read(path/manifest_name)
        lock=shared.read(path/fingerprint)
        need(sha(path/manifest_name)==lock["manifest"]["sha256"] and sha(path/"loader.log")==lock["loader"]["sha256"],
             f"Previous manifest or loader log drift: {manifest_name}")
        need(doc["split_manifest"]==ref(SPLIT_FILE,split_hash) and
             doc["recipe_bank"]==ref(BANK_FILE,bank_hash) and doc["assignment_id"]==split["assignment_id"],
             f"Prior stage split or bank drift: {manifest_name}")
        need(len(doc["samples"])==400 and doc["counts"]["final_patches"]==800,"Prior stage count")
        prior_rows.extend(doc["samples"])
        prior_locks.append(dict(manifest=ref(path/manifest_name,sha(path/manifest_name)),
                                fingerprint=ref(path/fingerprint,sha(path/fingerprint)),
                                split_sha256=doc["split_manifest"]["sha256"]))
        for file,digest in lock[key].items():
            if file not in checked_assets:
                need(sha(file)==digest,f"Accepted earlier asset drift: {file}")
                checked_assets[file]=digest
            need(checked_assets[file]==digest,f"Inconsistent earlier manifest hash: {file}")
    stage5a=shared.read(STAGE5A/"STAGE5A_FINGERPRINTS.json")
    stage4=shared.read(STAGE4/"STAGE4_FINGERPRINTS.json")
    need(stage5a["stage4_fingerprint"]["sha256"]==prior_locks[0]["fingerprint"]["sha256"] and
         stage4["stage3_fingerprint"]["sha256"]==stage3_hash==stage5a["stage3_fingerprint"]["sha256"],"Upstream chain")
    need(sha(STAGE4/"run_stage4.py")==stage4["outputs"]["run_stage4.py"] and
         sha(STAGE5A/"render_stage5a.py")==stage5a["outputs"]["render_stage5a.py"],"Pinned verifier or renderer drift")
    roster_path=CHECKPOINT/split["design_manifest"]["path"]
    preview_path=CHECKPOINT/split["preview_manifest"]["path"]
    need(sha(roster_path)==split["design_manifest"]["sha256"] and sha(preview_path)==split["preview_manifest"]["sha256"],
         "Approved Stage 2 roster or preview drift")
    roster=[r for r in shared.read(roster_path)["rows"] if r["batch"]=="5B"]
    need(len(roster)==40 and {r["pair_id"] for r in roster}==PAIR_IDS and Counter(r["kind"] for r in roster)==EXPECTED,
         "5B roster scope or quotas")
    for r in roster:
        family=require_train_member(families,r["source_family_id"],r["pair_id"])
        need(family["batch"]=="5B" and family["group"]==r["group"] and
             family["subtype"]==r["subtype"] and family["design_revision"]==r["design_revision"],"Roster/split mismatch")
    decimal_rows={r["pair_id"]:r for r in roster if r["design_revision"]=="2.0-draft2"}
    need({pid:r["target_values"] for pid,r in decimal_rows.items()}==DECIMAL_REVISIONS and
         all(r["kind"]=="dec" for r in decimal_rows.values()),"Six approved decimal revisions")
    earlier_ids={r["pair_id"] for r in prior_rows}
    earlier_families={r["source_family_id"] for r in prior_rows}
    current_families={r["source_family_id"] for r in roster}
    need(earlier_ids=={f"P{i:03}" for i in range(1,81)} and len(earlier_families)==80 and
         len(current_families)==40 and earlier_families.isdisjoint(current_families),"Earlier source lineage")
    stage3_trials=shared.read(STAGE3/"STAGE3_PAIRED_MANIFEST.json")
    need(sha(STAGE3/"STAGE3_PAIRED_MANIFEST.json")==stage3["outputs"]["STAGE3_PAIRED_MANIFEST.json"] and
         not {r["pair_id"] for r in stage3_trials["samples"]}&PAIR_IDS,"Unexpected Stage 3 overlap with 5B")
    shared.write(ROOT/"PREFLIGHT.json",dict(scope="P081–P120 only",split_sha256=split_hash,
        recipe_bank_sha256=bank_hash,roster_sha256=sha(roster_path),preview_sha256=sha(preview_path),
        stage12_fingerprint_sha256=base["stage12_fingerprint_sha256"],stage3_fingerprint_sha256=stage3_hash,
        checked_prior_assets=len(checked_assets),prior_locks=prior_locks,approved_decimals=DECIMAL_REVISIONS,groups=dict(EXPECTED)))
    print(f"PASS: Stage 4 and 5A split hashes match, {len(checked_assets)} prior asset hashes checked, six decimal designs confirmed.",flush=True)
    return roster,shared.read(preview_path),split,bank,prior_rows


def lessons():
    result={}
    for line in (ROOT/"LESSONS_5B.txt").read_text("utf-8").splitlines():
        pid,figure,labels,header,*tail=line.split("|")
        headers=header.split(";")
        rows=[r.split(";") for r in tail[:-2]]
        need(pid not in result and all(len(r)==len(headers) for r in rows),f"Invalid lesson table: {pid}")
        result[pid]=(figure,dict(labels=labels.split(";"),table=dict(headers=headers,rows=rows),
                                 analysis=tail[-2],detail=tail[-1]))
    return result


def audit_decimals(rows, metadata):
    results={}
    for row in rows:
        pid=row["pair_id"]
        if pid not in DECIMAL_REVISIONS:
            continue
        v0,v1=row["target_values"]
        f0,f1=map(Decimal,(v0,v1))
        outcomes=[]
        for value in (f0,f1):
            if pid=="P082":
                outcome=f"{Decimal(80)/value:f} khoảng trên 80 mm"
            elif pid=="P083":
                outcome=f"{value.sqrt():.6f} mức xám RMS, kỳ vọng 0"
            elif pid=="P088":
                outcome=f"[{100-value}, {100+value}] kPa"
            elif pid=="P104":
                outcome=f"{value*Decimal('0.17'):f} m một chiều"
            elif pid=="P111":
                a=Decimal("10.25")
                right=(a+value).to_integral_value(rounding=ROUND_CEILING)
                left=a.to_integral_value(rounding=ROUND_FLOOR)
                outcome=f"mép phải {a+value} px; khung [{left}, {right}), rộng {right-left} px"
            else:
                outcome=f"{value+Decimal('0.3')} km"
            outcomes.append(outcome)
        doc=metadata[pid]
        transcript=doc["transcript_template"]
        shared_text=" ".join(transcript.split())
        need(row["target_slot"] in shared_text and transcript.count("{target}")==1 and
             doc["design_revision"]=="2.0-draft2","Approved decimal text slot or revision")
        expected_context={"P082":("80","mm"),"P083":("RMS","mức xám²"),"P088":("100","kPa"),
                          "P104":("340","ms"),"P111":("10.25","px"),"P116":("0.1","0.2","km")}
        need(all(term in shared_text for term in expected_context[pid]),f"Context proof {pid}")
        offset=transcript.index("{target}")+v0.index(".")
        actual=[(ROOT/"previews"/pid/"full"/f"transcript_v{v}.txt").read_bytes().decode("utf-8") for v in (0,1)]
        need(actual[0][offset]=="." and actual[0][:offset]+actual[0][offset+1:]==actual[1] and len(actual[0])-len(actual[1])==1,
             f"Decimal transcript is not a one-dot deletion {pid}")
        results[pid]=dict(target=[v0,v1],design_revision=row["design_revision"],one_dot_offset=offset,
                          results_by_variant=outcomes,crop_xyxy=doc["crop_xyxy"])
    need(results.keys()==DECIMAL_REVISIONS.keys(),"Six proof records")
    return results


def main():
    roster,preview,_,_,prior_rows=inputs()
    approved={r["pair_id"]:r for r in preview["pairs"] if r["pair_id"] in PAIR_IDS}
    additions=lessons()
    need(len(approved)==5 and set(additions)==PAIR_IDS-approved.keys(),"Clean materialization coverage")
    stage2.ROOT=clean5a.ROOT=ROOT
    stage2.renderer.Node=clean5a.BatchNode
    parent=shared.read(CHECKPOINT/"TRAIN160_FINGERPRINTS.json")["outputs"]
    items=[]
    prepared=[]
    evidence=[]
    metadata={}
    for row in roster:
        pid=row["pair_id"]
        if pid in approved:
            item=approved[pid]
            old=CHECKPOINT/"previews"/pid
            for file in sorted(old.rglob("*")):
                if file.is_file():
                    relative=file.relative_to(CHECKPOINT)
                    digest=parent[relative.as_posix()]
                    need(sha(file)==digest,f"Approved preview drift: {relative}")
                    target=ROOT/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(file,target)
                    need(sha(target)==digest,f"Preview copy drift: {relative}")
            origin="approved_stage2_preview"
        else:
            figure,lesson=additions[pid]
            stage2.FIGURE_STYLES[row["title"]]=figure
            if pid in CODES:
                stage2.SAMPLE_CODES[row["title"]]=CODES[pid]
            item,_=stage2.write_preview(row,lesson)
            origin="rendered_stage5b"
        meta=clean5a.check_raster(item,row)
        metadata[pid]=meta
        items.append(item)
        canonical=dict(item,family_id=row["source_family_id"],source_pair_revision=row["design_revision"],
            label_revision=row["design_revision"],source_kind=origin,split="train",title=row["title"],
            group=row["group"],subtype=row["subtype"])
        for key in ("clean_v0","clean_v1","source_v0","source_v1","R","M"):
            canonical[key]=str((ROOT/item[key]).resolve())
        for v in (0,1):
            canonical[f"target_v{v}"]=row["target_values"][v]
            canonical[f"transcript_v{v}"]=str((ROOT/item["transcripts"][v]).resolve())
            canonical[f"transcript_sha256_v{v}"]=sha(canonical[f"transcript_v{v}"])
        prepared.append(canonical)
        row.update(render_status="clean_validated",clean_source_kind=origin,materialization_revision="5B-1.0")
        evidence.append(dict(pair_id=pid,source_kind=origin,targets=row["target_values"],design_revision=row["design_revision"],
                             crop=item["crop_xyxy"],roi=item["roi_xyxy_in_crop"],font=row["font_file"],layout=row["layout"],
                             content_sha256=shared.seal(meta["lesson"]),**meta["metrics"]))
        print(pid,origin,row["target_values"],f'{meta["metrics"]["layout_coverage"]:.1%}',flush=True)
    decimal_checks=audit_decimals(roster,metadata)
    write_prepared(ROOT,items)
    write_prepared(ROOT/"prepared40",prepared)
    shared.validate_prepared(ROOT)
    shared.validate_prepared(ROOT/"prepared40")
    seen=set()
    for row in prior_rows:
        for v in row["variants"]:
            seen.update(v[k]["sha256"] for k in ("source_full","clean","transcript_full"))
    current={p[f"{name}_sha256_v{v}"] for p in prepared for name in ("source","clean","transcript") for v in (0,1)}
    need(len(current)==240 and seen.isdisjoint(current),"Duplicate source, crop, or transcript hash")
    all_templates={p["pair_id"]:p["source_metadata"]["transcript_template"] for p in shared.read(ARCHIVE/"DEV40_INDEX.json")["pairs"]}
    for i in range(41,81):
        pid=f"P{i:03}"
        all_templates[pid]=shared.read(STAGE5A/"previews"/pid/"full/metadata.json")["transcript_template"]
    old={key:stage2.shingles(value) for key,value in all_templates.items()}
    new={key:stage2.shingles(value["transcript_template"]) for key,value in metadata.items()}
    scores=[(a,b,round(stage2.similarity(text,btext),6))
            for a,text in new.items() for b,btext in (old|new).items() if b in old or b>a]
    need(len(scores)==3980 and all(s<1 for _,_,s in scores),"Transcript near-duplicate scan")
    shared.write(ROOT/"ROSTER_5B.json",dict(batch="5B",parent_roster_sha256=sha(CHECKPOINT/"ROSTER_120.json"),rows=roster))
    shared.write(ROOT/"CLEAN_CHECKS_5B.json",dict(pairs=40,clean_full=80,exact_R_M=40,decimal_dot_only=10,
        approved_decimal_revisions=decimal_checks,reused_preview_pairs=5,rendered_full_pairs=35,
        unique_content_hashes=len(current),near_scan=dict(comparisons=len(scores),top=sorted(scores,key=lambda x:x[2],reverse=True)[:10]),
        prepared_sha256=sha(ROOT/"prepared40/pairs.json"),checks=evidence))
    print("PASS: 40 clean pairs, 80 full RGB, exact R/M, 10 dot-only decimal transcripts and six approved revisions.",flush=True)


if __name__=="__main__":
    main()
