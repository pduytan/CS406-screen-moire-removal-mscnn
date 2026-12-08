"""Load the verified Train160 package from any local directory."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from validate_train160 import GROUPS, ORIGINS, need, read_image, validate_manifest


class PairedTrain160(Dataset):
    """Return two variants from one round, with their shared clean masks."""
    def __init__(self, dataset_root):
        self.root = Path(dataset_root).resolve()
        self.samples = validate_manifest(self.root)["samples"]
        self.by_key = {(r["pair_id"], r["round"]): i for i,r in enumerate(self.samples)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        images = {}
        for kind in ("clean","noisy"):
            arrays = [read_image(self.root,v[kind],"RGB").transpose(2,0,1) for v in row["variants"]]
            images[kind] = torch.from_numpy(np.stack(arrays)).to(torch.float32).div_(255)
        masks = {}
        for label in ("R","M"):
            arr = read_image(self.root,row[label],"L")
            need(np.isin(arr,(0,255)).all(),f"{label} is not binary")
            masks[label] = torch.from_numpy(arr[None]>0)
        exact = images["clean"][0].ne(images["clean"][1]).any(dim=0,keepdim=True)
        need(exact.any() and torch.equal(exact,masks["M"]) and torch.all(masks["R"][exact]),"R/M versus clean mismatch")
        return dict(**images,**masks,pair_id=row["pair_id"],family_id=row["source_family_id"],
                    round=row["round"],group=row["group"],subtype=row["subtype"],origin=row["origin"],
                    recipe_id=row["recipe_id"],recipe_sha256=row["recipe_sha256"],
                    target_v0=row["variants"][0]["target"],target_v1=row["variants"][1]["target"],
                    variant_order=torch.tensor([0,1]),crop_xyxy=torch.tensor(row["crop_xyxy"]))


class IndependentTrain160(Dataset):
    """Read one clean/noisy variant, using the same authorized sample index."""
    def __init__(self, paired):
        self.paired = paired

    def __len__(self):
        return 2*len(self.paired)

    def __getitem__(self, index):
        pair_index, variant = divmod(index,2)
        row = self.paired.samples[pair_index]
        item = row["variants"][variant]
        images = {k:torch.from_numpy(read_image(self.paired.root,item[k],"RGB").transpose(2,0,1))
                  .to(torch.float32).div_(255) for k in ("clean","noisy")}
        return dict(**images,pair_id=row["pair_id"],family_id=row["source_family_id"],round=row["round"],
                    variant=variant,target=item["target"])


def check_batch(batch):
    n = len(batch["pair_id"])
    for kind in ("clean","noisy"):
        image = batch[kind]
        need(tuple(image.shape)==(n,2,3,384,384) and image.dtype==torch.float32 and
             torch.isfinite(image).all() and 0<=image.min() and image.max()<=1,"Batch image contract")
    for label in ("R","M"):
        mask=batch[label]
        need(tuple(mask.shape)==(n,1,384,384) and mask.dtype==torch.bool,"Batch mask contract")
    need(torch.equal(batch["variant_order"],torch.tensor([[0,1]]).expand(n,2)),"Batch variant order")


def audit(root):
    torch.set_num_threads(4)
    paired = PairedTrain160(root)
    cases = next(iter((r,i) for i,r in enumerate(paired.samples) if r["origin"]=="historical"))
    selection = [cases[1]]
    for group, subtype in (("vi_tone",None),("decimal",None),("compare","lt_le"),("compare","gt_ge"),("operator",None)):
        i = next(i for i,r in enumerate(paired.samples) if r["stage"]=="5C" and r["group"]==group and
                 (subtype is None or r["subtype"]==subtype))
        selection.append(i)
    sample = next(iter(DataLoader(Subset(paired,selection),batch_size=len(selection))))
    check_batch(sample)
    need(set(sample["group"])==GROUPS.keys() and {"lt_le","gt_ge"}<=set(sample["subtype"]),"Representative batch coverage")
    print("Mixed batch:",list(zip(sample["pair_id"],sample["round"],sample["origin"],sample["group"],sample["subtype"])),flush=True)
    print("Image/mask shapes:",list(sample["noisy"].shape),list(sample["R"].shape),flush=True)
    n = batches = 0
    for batch in DataLoader(paired,batch_size=8,num_workers=0):
        check_batch(batch)
        n+=len(batch["pair_id"])
        batches+=1
    need(n==1600 and batches==200,"Exhaustive loader count")
    independent = IndependentTrain160(paired)
    for local, sample_index in enumerate(selection):
        for v in (0,1):
            item=independent[2*sample_index+v]
            need(item["variant"]==v and all(torch.equal(item[k],sample[k][local,v]) for k in ("clean","noisy")),
                 "Independent sample differs from paired variant")
    print(f"PASS: {n} pair–round reads, {batches} paired batches, {2*n} final TRN images. "
          f"Independent mapping verified on {2*len(selection)} variants.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    audit(args.root)
