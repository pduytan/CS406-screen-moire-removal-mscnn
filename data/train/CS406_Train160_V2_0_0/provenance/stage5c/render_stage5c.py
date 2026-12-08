"""Materialize and verify the approved Stage 5C clean content."""
import shutil
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT.parent
STAGE4=CHECKPOINT/"stage4_v1_0"
STAGE5A=CHECKPOINT/"stage5a_v1_0"
STAGE5B=CHECKPOINT/"stage5b_v1_0"
sys.path[:0]=[str(CHECKPOINT),str(STAGE4),str(STAGE5A)]
import stage2
import render_stage5a as clean5a
from run_stage4 import ARCHIVE,BANK_FILE,GEN,SPLIT_FILE,STAGE3,need,ref,sha,shared,write_prepared
from run_stage3 import baseline
from load_split import load_manifest, require_train_member

PAIR_IDS={f"P{i:03}" for i in range(121,161)}
EXPECTED=Counter(vi=10,dec=10,lt=4,gt=6,op=10)
DECIMAL_REVISIONS={
    "P129":["3.5","35"],"P130":["1.5","15"],"P136":["6.5","65"],
    "P141":["4.8","48"],"P143":["1.2","12"],"P157":["8.9","89"],
}
CODES={
    "P136":"def wait_seconds(initial, attempt):\n    return initial * (2 ** (attempt - 1))\n",
    "P138":"def elapsed_seconds(page, now):\n    return now - page['last_seen']\n",
    "P149":"from unicodedata import normalize\ndef source_key(entry):\n    return normalize('NFC', entry['term'])\n",
    "P152":"def covers_span(left, right, x0, x1):\n    return left <= x0 and x1 <= right\n",
}
PRIOR=((STAGE4,"STAGE4_PAIRED_MANIFEST.json","STAGE4_FINGERPRINTS.json","linked_assets"),
       (STAGE5A,"STAGE5A_PAIRED_MANIFEST.json","STAGE5A_FINGERPRINTS.json","selected_assets"),
       (STAGE5B,"STAGE5B_PAIRED_MANIFEST.json","STAGE5B_FINGERPRINTS.json","selected_assets"))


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
    stage5b=shared.read(STAGE5B/"STAGE5B_FINGERPRINTS.json")
    need(stage5b["prior_locks"]==prior_locks[:2],"Stage 5B upstream locks")
    for lock in prior_locks:
        print(f'  split {lock["split_sha256"]}  {lock["manifest"]["path"]}',flush=True)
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
    roster=[r for r in shared.read(roster_path)["rows"] if r["batch"]=="5C"]
    need(len(roster)==40 and {r["pair_id"] for r in roster}==PAIR_IDS and Counter(r["kind"] for r in roster)==EXPECTED,
         "5C roster scope or quotas")
    for r in roster:
        family=require_train_member(families,r["source_family_id"],r["pair_id"])
        need(family["batch"]=="5C" and family["group"]==r["group"] and
             family["subtype"]==r["subtype"] and family["design_revision"]==r["design_revision"],"Roster/split mismatch")
    decimal_rows={r["pair_id"]:r for r in roster if r["design_revision"]=="2.0-draft2"}
    need({pid:r["target_values"] for pid,r in decimal_rows.items()}==DECIMAL_REVISIONS and
         all(r["kind"]=="dec" for r in decimal_rows.values()),"Six approved decimal revisions")
    earlier_ids={r["pair_id"] for r in prior_rows}
    earlier_families={r["source_family_id"] for r in prior_rows}
    current_families={r["source_family_id"] for r in roster}
    need(earlier_ids=={f"P{i:03}" for i in range(1,121)} and len(earlier_families)==120 and
         len(current_families)==40 and earlier_families.isdisjoint(current_families),"Earlier source lineage")
    stage3_trials=shared.read(STAGE3/"STAGE3_PAIRED_MANIFEST.json")
    need(sha(STAGE3/"STAGE3_PAIRED_MANIFEST.json")==stage3["outputs"]["STAGE3_PAIRED_MANIFEST.json"] and
         not {r["pair_id"] for r in stage3_trials["samples"]}&PAIR_IDS,"Unexpected Stage 3 overlap with 5C")
    shared.write(ROOT/"PREFLIGHT.json",dict(scope="P121–P160 only",split_sha256=split_hash,
        recipe_bank_sha256=bank_hash,roster_sha256=sha(roster_path),preview_sha256=sha(preview_path),
        stage12_fingerprint_sha256=base["stage12_fingerprint_sha256"],stage3_fingerprint_sha256=stage3_hash,
        checked_prior_assets=len(checked_assets),prior_locks=prior_locks,approved_decimals=DECIMAL_REVISIONS,groups=dict(EXPECTED)))
    print(f"PASS: Stage 4, 5A and 5B split hashes match, {len(checked_assets)} prior asset hashes checked, six decimal designs confirmed.",flush=True)
    return roster,shared.read(preview_path),split,bank,prior_rows


def lessons():
    result={}
    for line in (ROOT/"LESSONS_5C.txt").read_text("utf-8").splitlines():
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
            if pid=="P129":
                mass=value*Decimal("0.01")
                outcome=f"khối lượng {mass:f}, mật độ của lớp rộng 2 là {mass/2:f}"
            elif pid=="P130":
                intervals=Decimal(60)/value
                outcome=f"{intervals:f} khoảng, {intervals+1:f} nút trên 60 cm"
            elif pid=="P136":
                outcome=f"{value:f}, {2*value:f}, {4*value:f} giây"
            elif pid=="P141":
                outcome=f"{Decimal(12)/value:f} g/cm³"
            elif pid=="P143":
                outcome=f"{value*1000:f} µm, {value*200:f} px tại 5 µm/px"
            else:
                outcome=f"{value*45:f} nghìn đồng cho 45 phút"
            outcomes.append(outcome)
        doc=metadata[pid]
        transcript=doc["transcript_template"]
        shared_text=" ".join(transcript.split())
        need(row["target_slot"] in shared_text and transcript.count("{target}")==1 and
             doc["design_revision"]=="2.0-draft2","Approved decimal text slot or revision")
        expected_context={"P129":("0.01","độ rộng 2","khối lượng"),"P130":("60 cm","hình thang"),
                          "P136":("gấp đôi","s"),"P141":("12 g","g/cm³"),
                          "P143":("5 µm/px","mm"),"P157":("45 phút","nghìn đồng/phút")}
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
    need(len(approved)==6 and set(additions)==PAIR_IDS-approved.keys(),"Clean materialization coverage")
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
            origin="rendered_stage5c"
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
        row.update(render_status="clean_validated",clean_source_kind=origin,materialization_revision="5C-1.0")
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
    for batch,start,stop in ((STAGE5A,41,81),(STAGE5B,81,121)):
        for i in range(start,stop):
            pid=f"P{i:03}"
            all_templates[pid]=shared.read(batch/"previews"/pid/"full/metadata.json")["transcript_template"]
    old={key:stage2.shingles(value) for key,value in all_templates.items()}
    new={key:stage2.shingles(value["transcript_template"]) for key,value in metadata.items()}
    scores=[(a,b,round(stage2.similarity(text,btext),6))
            for a,text in new.items() for b,btext in (old|new).items() if b in old or b>a]
    need(len(scores)==5580 and all(s<1 for _,_,s in scores),"Transcript near-duplicate scan")
    shared.write(ROOT/"ROSTER_5C.json",dict(batch="5C",parent_roster_sha256=sha(CHECKPOINT/"ROSTER_120.json"),rows=roster))
    shared.write(ROOT/"CLEAN_CHECKS_5C.json",dict(pairs=40,clean_full=80,exact_R_M=40,decimal_dot_only=10,
        approved_decimal_revisions=decimal_checks,reused_preview_pairs=6,rendered_full_pairs=34,
        unique_content_hashes=len(current),near_scan=dict(comparisons=len(scores),top=sorted(scores,key=lambda x:x[2],reverse=True)[:10]),
        prepared_sha256=sha(ROOT/"prepared40/pairs.json"),checks=evidence))
    print("PASS: 40 clean pairs, 80 full RGB, exact R/M, 10 dot-only decimal transcripts and six approved revisions.",flush=True)


if __name__=="__main__":
    main()
