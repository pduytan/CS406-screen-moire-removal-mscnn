"""Build Stage 5A clean sources from the approved roster and preview bytes."""
import json
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT.parent
STAGE4=CHECKPOINT/"stage4_v1_0"
STAGE3=CHECKPOINT/"stage3_v1_0"
sys.path[:0]=[str(CHECKPOINT),str(STAGE4)]
import stage2
from run_stage4 import ARCHIVE, BANK_FILE, GEN, SPLIT_FILE, need, sha, shared, write_prepared
from run_stage3 import baseline
from load_split import load_manifest, require_train_member

PAIR_IDS={f"P{i:03}" for i in range(41,81)}
APPROVED_TRIALS={"P045","P077"}
EXPECTED=Counter(vi=10,dec=10,lt=3,gt=7,op=10)
CODES={
    "P055":"def running_ms(start, stop):\n    return stop - start\n",
    "P067":"from unicodedata import normalize\ndef make_key(word):\n    return normalize('NFC', word)\n",
    "P070":"from unicodedata import normalize\ndef join_line(a, b):\n    return normalize('NFC', a + ' ' + b)\n",
    "P071":"def word_error_rate(s, d, i, n):\n    return 100 * (s + d + i) / n\n",
    "P072":"def keep_candidate(distance, rule):\n    return rule(distance)\n",
}


class BatchNode(stage2.PreviewNode):
    def figure(self,kind,labels):
        if kind not in ("sequence","parabola_5a"):
            super().figure(kind,labels)
            return
        top,width=self.y,self.w
        if kind=="sequence":
            y=top+40
            self.d.line((26,y,width-27,y),fill=self.c["muted"],width=2)
            for i,label in enumerate(labels):
                x=53+i*(width-106)//(len(labels)-1)
                self.d.line((x,y-7,x,y+7),fill=self.c["accent"],width=2)
                advance=round(self.width(label,18))
                position=max(12,min(width-12-advance,x-advance//2))
                self.line(label,position,y+30,18)
                self.parts.append("\n")
            self.bounds.append([26,y-7,width-26,y+8])
            self.y=top+94
        else:
            cx=width//2
            x_axis=top+135
            dx=min(54,(width-100)//7)
            self.d.line((42,x_axis,width-33,x_axis),fill=self.c["muted"],width=2)
            self.d.line((cx,x_axis+8,cx,top+14),fill=self.c["muted"],width=2)
            points=[(cx+x*dx,x_axis-12*x*x) for x in range(-3,4)]
            self.d.line(points,fill=self.c["accent"],width=2)
            for x,y in points:
                self.d.ellipse((x-3,y-3,x+3,y+3),fill=self.c["accent"])
            self.line("q(x) = x²",46,top+31,19)
            self.parts.append("\n")
            self.line("x",width-28,x_axis-7,18)
            self.parts.append("\n")
            self.bounds.append([42,top+14,width-18,x_axis+10])
            self.y=top+155


def inputs():
    parent=baseline()
    earlier=shared.read(STAGE4/"STAGE4_FINGERPRINTS.json")
    stage3_path=STAGE3/"STAGE3_FINGERPRINTS.json"
    stage3=shared.read(stage3_path)
    need(earlier["status"]=="stage4_verified_awaiting_review","Stage 4 status")
    need(sha(stage3_path)==earlier["stage3_fingerprint"]["sha256"] and
         earlier["stages12_fingerprint_sha256"]==parent["stage12_fingerprint_sha256"],"Upstream lock chain")
    path=STAGE4/"STAGE4_PAIRED_MANIFEST.json"
    doc=shared.read(path)
    need(sha(path)==earlier["manifest"]["sha256"] and sha(STAGE4/"loader.log")==earlier["loader"]["sha256"],
         "Stage 4 manifest or loader log changed")
    split_digest=sha(SPLIT_FILE)
    need(split_digest==doc["split_manifest"]["sha256"] and Path(doc["split_manifest"]["path"])==SPLIT_FILE,
         "Stage 4 and current split hashes differ")
    bank_digest=sha(BANK_FILE)
    need(bank_digest==doc["recipe_bank"]["sha256"]==earlier["recipe_bank"]["sha256"]==stage3["recipe_bank_sha256"],
         "Locked bank differs between stages")
    bank=shared.check_bank(BANK_FILE,bank_digest,GEN["config"],GEN["checkpoint"],GEN["repo"])
    for rel in ("STAGE3_PAIRED_MANIFEST.json","PREFLIGHT.json"):
        need(sha(STAGE3/rel)==stage3["outputs"][rel],f"Stage 3 evidence changed: {rel}")
    split,families=load_manifest(SPLIT_FILE)
    roster_path=CHECKPOINT/split["design_manifest"]["path"]
    preview_path=CHECKPOINT/split["preview_manifest"]["path"]
    need(sha(roster_path)==split["design_manifest"]["sha256"] and sha(preview_path)==split["preview_manifest"]["sha256"],
         "Approved Stage 2 roster/mapping hashes differ")
    roster=[r for r in shared.read(roster_path)["rows"] if r["batch"]=="5A"]
    need(len(roster)==40 and {r["pair_id"] for r in roster}==PAIR_IDS and Counter(r["kind"] for r in roster)==EXPECTED,
         "Stage 5A roster scope/quotas")
    old_keys={(r["pair_id"],v["variant"],r["round"]) for r in doc["samples"] for v in r["variants"]}
    need(len(old_keys)==800 and len(doc["samples"])==400 and {p for p,_,_ in old_keys}=={f"P{i:03}" for i in range(1,41)},
         "Stage 4 cumulative check")
    old_families={r["source_family_id"] for r in doc["samples"]}
    new_families={r["source_family_id"] for r in roster}
    need(len(old_families)==len(new_families)==40 and old_families.isdisjoint(new_families),"Conflicting source families")
    for row in roster:
        family=require_train_member(families,row["source_family_id"],row["pair_id"])
        need(family["design_revision"]==row["design_revision"] and family["batch"]=="5A" and
             family["group"]==row["group"] and family["subtype"]==row["subtype"],"Roster/split disagree")
    for name,digest in earlier["linked_assets"].items():
        need(sha(name)==digest,f"Stage 4 accepted asset changed: {name}")
    status=dict(split_sha256=split_digest,stage4_split_sha256=doc["split_manifest"]["sha256"],
                roster_sha256=sha(roster_path),preview_sha256=sha(preview_path),bank_sha256=bank_digest,
                stage3_fingerprint_sha256=sha(stage3_path),stage4_fingerprint_sha256=sha(STAGE4/"STAGE4_FINGERPRINTS.json"),
                stage4_manifest_sha256=sha(path),stage4_readback_assets=len(earlier["linked_assets"]),
                groups=dict(EXPECTED),scope="P041–P080 only")
    shared.write(ROOT/"PREFLIGHT.json",status)
    print(f"Locks match. Prior assets checked: {status['stage4_readback_assets']}. Stage 5A 40 families / {dict(EXPECTED)}.",flush=True)
    return roster,shared.read(preview_path),bank,split


def lessons():
    result={}
    for line in (ROOT/"LESSONS_5A.txt").read_text("utf-8").splitlines():
        pid,figure,labels,header,*tail=line.split("|")
        headers=header.split(";")
        rows=[r.split(";") for r in tail[:-2]]
        need(pid not in result and all(len(r)==len(headers) for r in rows),f"Invalid lesson table {pid}")
        result[pid]=(figure,dict(labels=labels.split(";"),table=dict(headers=headers,rows=rows),
                                 analysis=tail[-2],detail=tail[-1]))
    return result


def check_raster(item,row):
    files=ROOT/("previews/"+row["pair_id"])
    full=files/"full"
    meta=shared.read(full/"metadata.json")
    need(item["source_family_id"]==row["source_family_id"] and item["pair_revision"]==row["design_revision"] and
         item["target_values"]==row["target_values"]==meta["target_values"],"Source revision and target")
    need(meta["source_family_id"]==row["source_family_id"] and meta["design_revision"]==row["design_revision"] and
         meta["target_font_sha256"]==sha(stage2.font_path(row["target_font_id"])) and
         meta["target_anchor"]["font_px"]==row["target_font_px"],"Font or metadata binding")
    for name,digest in meta["hashes"].items():
        need(sha(full/name)==digest,f"Metadata resource SHA differs: {name}")
    v0,v1=[shared.pixels(ROOT/item[f"source_v{v}"]) for v in (0,1)]
    need(v0.shape==v1.shape==(720,1280,3),"Clean full RGB dimensions")
    r,m=[shared.pixels(full/f"{k}.png","L") for k in ("R","M")]
    x,y,z,t=item["source_roi_xyxy_full"]
    rect=np.zeros((720,1280),dtype=np.uint8)
    rect[y:t,x:z]=255
    diff=np.any(v0!=v1,axis=2)
    need(np.array_equal(r,rect) and np.array_equal(m,diff.astype(np.uint8)*255) and
         bool(diff.any()) and bool(np.all(r[diff]==255)),"Full R/M contract")
    a,b,c,d=item["crop_xyxy"]
    for name,mask in (("R",r),("M",m)):
        need(np.array_equal(mask[b:d,a:c],shared.pixels(ROOT/item[name],"L")),"Crop mask not the exact full slice")
    expected=meta["transcript_template"]
    need(expected.count("{target}")==1,"Exactly one target slot")
    source_slice=[]
    for v,text in enumerate(row["target_values"]):
        raw=(ROOT/item["transcripts"][v]).read_bytes()
        s=raw.decode("utf-8")
        need(s==expected.replace("{target}",text) and s==unicodedata.normalize("NFC",s) and b"\r" not in raw,
             "Transcript NFC/LF or slot mismatch")
        need(bytes(text,"utf-8") in raw,"Target Unicode round-trip")
        common=shared.pixels(full/"common_canvas.png")
        alpha=shared.pixels(full/f"target_alpha_v{v}.png","L")
        need(np.array_equal((v0,v1)[v][alpha==0],common[alpha==0]),"Common raster changed beyond target glyphs")
        source_slice.append(s)
    if row["kind"]=="dec":
        offset=expected.index("{target}")+row["target_values"][0].index(".")
        left,right=source_slice
        need(left[offset]=="." and left[:offset]+left[offset+1:]==right,"Decimal text differs beyond one dot")
    return meta


def main():
    roster,source_doc,_,_=inputs()
    approved={r["pair_id"]:r for r in source_doc["pairs"] if r["pair_id"] in PAIR_IDS}
    added=lessons()
    need(set(added)==PAIR_IDS-approved.keys(),"Stage 5A lesson coverage")
    stage2.ROOT=ROOT
    stage2.renderer.Node=BatchNode
    items,materialized,evidence=[],[],[]
    existing=shared.read(CHECKPOINT/"TRAIN160_FINGERPRINTS.json")["outputs"]
    for row in roster:
        pid=row["pair_id"]
        if pid in approved:
            item=approved[pid]
            old=CHECKPOINT/"previews"/pid
            dest=ROOT/"previews"/pid
            for file in sorted(old.rglob("*")):
                if file.is_file():
                    rel=file.relative_to(CHECKPOINT).as_posix()
                    need(sha(file)==existing[rel],f"Approved preview drifted {rel}")
                    target=dest/file.relative_to(old)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(file,target)
                    need(sha(target)==existing[rel],f"Preview copy changed {rel}")
            mode="approved_stage2_preview"
        else:
            figure,lesson=added[pid]
            stage2.FIGURE_STYLES[row["title"]]=figure
            if pid in CODES:
                stage2.SAMPLE_CODES[row["title"]]=CODES[pid]
            item,_=stage2.write_preview(row,lesson)
            mode="rendered_stage5a"
        meta=check_raster(item,row)
        items.append(item)
        item=dict(item,family_id=row["source_family_id"],label_revision=row["design_revision"],
                  source_pair_revision=row["design_revision"],source_kind=mode,split="train",
                  title=row["title"],group=row["group"],subtype=row["subtype"])
        for key in ("clean_v0","clean_v1","source_v0","source_v1","R","M"):
            item[key]=str((ROOT/item[key]).resolve())
        for v in (0,1):
            item[f"target_v{v}"]=row["target_values"][v]
            item[f"transcript_v{v}"]=str((ROOT/item["transcripts"][v]).resolve())
            item[f"transcript_sha256_v{v}"]=sha(item[f"transcript_v{v}"])
        materialized.append(item)
        evidence.append(dict(pair_id=pid,source_kind=mode,font=row["font_file"],layout=row["layout"],
                             targets=row["target_values"],crop=item["crop_xyxy"],roi=item["roi_xyxy_in_crop"],
                             design_revision=row["design_revision"],content_sha256=shared.seal(meta["lesson"]),
                             transcript_scope="full",**meta["metrics"]))
        row["render_status"]="clean_validated"
        row["clean_source_kind"]=mode
        row["materialization_revision"]="5A-1.0"
        print(pid,mode,row["target_values"],f'{meta["metrics"]["layout_coverage"]:.1%}',flush=True)
    blocks=Counter(e["source_kind"] for e in evidence)
    write_prepared(ROOT/"prepared40",materialized)
    shared.validate_prepared(ROOT/"prepared40")
    write_prepared(ROOT,items)
    shared.validate_prepared(ROOT)
    old=shared.read(ARCHIVE/"DEV40_INDEX.json")["pairs"]
    used={v[key]["sha256"] for r in old for v in r["variants"] for key in ("clean_full","clean_crop","transcript_full")}
    old_content={r["pair_id"]:stage2.shingles(r["source_metadata"]["transcript_template"]) for r in old}
    new_content={}
    new_digests=set()
    for item in materialized:
        for head in ("source","clean","transcript"):
            for v in (0,1):
                digest=item[f"{head}_sha256_v{v}"]
                need(digest not in used and digest not in new_digests,"Duplicate clean, crop or transcript asset")
                new_digests.add(digest)
        meta=shared.read(ROOT/"previews"/item["pair_id"]/"full/metadata.json")
        new_content[item["pair_id"]]=stage2.shingles(meta["transcript_template"])
    pairs=[(a,b,round(stage2.similarity(a_text,b_text),6))
           for a,a_text in new_content.items() for b,b_text in (old_content|new_content).items()
           if b in old_content or b>a]
    need(len(pairs)==2380 and all(s<1 for _,_,s in pairs),"Transcript similarity evidence")
    shared.write(ROOT/"ROSTER_5A.json",dict(batch="5A",parent_roster_sha256=sha(CHECKPOINT/"ROSTER_120.json"),rows=roster))
    shared.write(ROOT/"CLEAN_CHECKS_5A.json",dict(pairs=40,clean_full=80,exact_R_M=40,decimal_dot_only=10,
        reuse_preview=blocks["approved_stage2_preview"],rendered_full_pairs=blocks["rendered_stage5a"],
        checks=evidence,unique_content_hashes=len(new_digests),
        near_scan=dict(comparisons=len(pairs),top=sorted(pairs,key=lambda x:x[2],reverse=True)[:10])))
    print("PASS: 40 prepared clean pairs with exact R/M and transcripts; 80 full RGB; all decimal slots dot-only",flush=True)


if __name__=="__main__":
    main()
