"""Validate a portable Val40 dataset and read paired or independent samples."""
import argparse
import copy
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from app.dataset import PairDataset, validate as validate_native
from check_zip import checked_path, sha

IDS = {f'VAL-{i:03d}' for i in range(1,41)}
COUNTS = {'vi_tone':10,'decimal':10,'compare':10,'operator':10}
BATCHES = {'B01':20,'B02':20}


def require(test,message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text('utf-8'))


def jsonl(path):
    return [json.loads(line) for line in path.read_text('utf-8').splitlines() if line.strip()]


def ref(root, record):
    p=checked_path(root,record['path'])
    require(sha(p)==record['sha256'],f"Asset SHA mismatch: {record['path']}")
    return p


def check_inventory(root):
    items=read(root/'INVENTORY.json')['files']
    by_name={r['path']:r for r in items}
    require(len({n.casefold() for n in by_name})==len(by_name)==len(items),'Duplicate inventory path')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    require(actual==by_name.keys()|{'INVENTORY.json'},'Inventory membership differs')
    for row in items:
        require(ref(root,row).stat().st_size==row['bytes'],'Inventory byte length differs')
    return len(items),sum(r['bytes'] for r in items)


def audit_splits(index):
    owners={}
    for x in index:
        names={x['source_family_id'],*x.get('aliases',[]),*x.get('related_family_ids',[])}
        if x.get('source_content_id'):
            names.add(x['source_content_id'])
        keys={('family',k) for k in names}|{('asset',s) for s in x.get('content_asset_sha256',[])}
        for key in keys:
            require(owners.setdefault(key,x['split'])==x['split'],f'Cross-split overlap: {key}')


def check_rows(root, rows):
    registry=read(root/'evidence'/'VAL40_SPLIT_SUPPLEMENT_V1.json')
    families={r['pair_id']:r for r in registry['families']}
    train=read(root/'evidence'/'TRAIN160_COMPARISON_INDEX.json')
    require(train['source_split_sha256']==registry['parent_train_release_split_sha256'],'Wrong parent Train160 split')
    audit_splits([*train['families'],*registry['families']])
    require(len({r['source_family_id'] for r in rows})==len(rows),'Duplicate Val40 source family')
    require(len(rows)==40 and {r['pair_id'] for r in rows}==IDS,'Missing or duplicate Val40 pair')
    require(Counter(r['capture_batch'] for r in rows)==BATCHES,'Invalid batch counts')
    require(Counter(r['group'] for r in rows)==COUNTS and
            Counter(r['subtype'] for r in rows if r['group']=='compare')=={'lt_le':5,'gt_ge':5},'Invalid group counts')
    native={r['record_id']:r for r in jsonl(root/'native'/'manifest.jsonl')}
    seen_raw=set()
    seen_items=set()
    for row in rows:
        pid=row['pair_id']
        r=families[pid]
        require(row['split']==r['split']=='val' and row['role']=='real_validation','Role or split incorrect')
        require(all(row[k]==r[k] for k in ('source_family_id','source_content_id','capture_batch','group','subtype','crop_xyxy','roi_bbox','roi_xyxy_in_crop')),
                f'Registry mapping differs: {pid}')
        base=native[row['native_record_id']]
        require((row['native_pair_id'],row['native_render_id'],row['label_revision'],row['condition_id'])==
                (base['pair_id'],base['render_version'],base['label_version'],base['condition_id']) and
                row['render_revision']==r['revision'],'Native render revision mismatch')
        meta=read(checked_path(root,row['native_metadata']['path']))
        require(row['native_metadata']==dict(path='native/'+base['metadata_path'],sha256=base['metadata_sha256']) and
                meta['external_source']['external_pair_id']==pid and meta['external_source']['pair_revision']==row['render_revision'],
                'Native metadata binding')
        require([v['variant'] for v in row['variants']]==['v0','v1'],'Missing or swapped variant')
        require(row['M']['path']=='native/'+base['delta_mask_path'],'Native M binding')
        x,y,z,t=row['crop_xyxy']
        require(0<=x<z<=1280 and 0<=y<t<=720 and z-x==t-y==384,'Invalid crop bounds')
        rx,ry,rz,rt=row['roi_bbox']
        require(x<=rx<rz<=z and y<=ry<rt<=t,'Target ROI outside crop')
        for j,v in enumerate(row['variants']):
            bv=base['variants'][v['variant']]
            it,cap,al=(meta[k][j] for k in ('items','captures','alignments'))
            require(v['item_id']==it['id'] and v['capture_id']==cap['id']==bv['capture_id'] and
                    v['alignment_id']==al['id'] and row['session_id']==it['session'],'Native variant mapping')
            require(v['raw']['sha256']==bv['raw_hash']==cap['raw_hash'] and cap['raw_hash'] not in seen_raw and it['id'] not in seen_items,
                    'Duplicate or wrong raw or item binding')
            seen_raw.add(cap['raw_hash'])
            seen_items.add(it['id'])
            for role,key in (('raw','raw_path'),('oriented','oriented_path'),('camera','input_path'),('clean','target_path'),('V','valid_mask_path')):
                require(v[role]['path']=='native/'+bv[key],f'Native asset mapping differs: {role}')
            require(v['clean']['sha256']==r['assets'][f'source_full_v{j}']['sha256'] and
                    v['clean_crop']['sha256']==r['assets'][f'clean_v{j}']['sha256'] and
                    v['transcript']['sha256']==r['assets'][f'transcript_v{j}']['sha256'],'Clean/crop/transcript lineage')
            require(row['R']['path']=='native/'+bv['roi_path'] and v['target']==bv['target_text'] and
                    row['M']['sha256']==r['assets']['M_full']['sha256'] and row['R']['sha256']==r['assets']['R_full']['sha256'],
                    'Native mask or target binding')
            require(v['H']==al['meta']['H'] and np.asarray(v['H']).shape==(3,3) and np.isfinite(v['H']).all(),'Invalid alignment transform')
            require(v['qc']==al['qc'] and v['pixel_eligible'] is True and v['reading_eligible'] is True and
                    al['status']=='pixel' and cap['selected'] and cap['identity']=='verified','QC eligibility differs')
    return families


def check_masks(R,M,V,shape=(720,1280)):
    require(all(a.shape==shape and a.dtype==np.bool_ for a in (R,M,V)),'Invalid mask shape or dtype')
    require(M.any() and not (M&~R).any(),'M must be nonempty and inside R')
    require(R.any() and not (R&~V).any(),'Target ROI intersects invalid V')


def image_array(root, file_ref,mode,size):
    with Image.open(ref(root,file_ref)) as im:
        require(im.mode==mode and im.size==size,f'Invalid raster: {file_ref["path"]}')
        return np.asarray(im).copy()


class Val40Dataset:
    """Read native real-camera pairs with Val40 roles and an optional fixed crop."""
    def __init__(self,root,mode='paired',frame='crop'):
        self.root=Path(root).resolve()
        require(mode in ('paired','independent') and frame in ('crop','full'),'Unknown mode or frame')
        self.mode=mode
        self.frame=frame
        self.rows=jsonl(self.root/'manifest.jsonl')
        check_rows(self.root,self.rows)
        self.native=PairDataset(self.root/'native','paired')
        self.native_keys={r['record_id']:i for i,r in enumerate(self.native.rows)}

    def __len__(self):
        return len(self.rows)*(2 if self.mode=='independent' else 1)

    def __getitem__(self,index):
        if index<0:
            index+=len(self)
        if not 0<=index<len(self):
            raise IndexError(index)
        pair_index,v=divmod(index,2) if self.mode=='independent' else (index,None)
        row=self.rows[pair_index]
        example=self.native[self.native_keys[row['native_record_id']]]
        if self.frame=='crop':
            x,y,z,t=row['crop_xyxy']
            sl=np.s_[y:t,x:z]
        else:
            sl=np.s_[:,:]
        mask=example['M'][sl]
        def convert(j):
            n=f'v{j}'
            vdata=example[n]
            return dict(camera=vdata['x'][sl],clean=vdata['y'][sl],R=vdata['roi'][sl],V=vdata['valid'][sl],
                        target=vdata['target_text'],variant=n,H=row['variants'][j]['H'],
                        qc=row['variants'][j]['qc'])
        if v is not None:
            return dict(**convert(v),M=mask,metadata=row)
        return dict(v0=convert(0),v1=convert(1),M=mask,metadata=row)


def negative_tests(root,rows):
    def rejects(name,check,wanted):
        try:
            check()
        except ValueError as exc:
            require(wanted in str(exc),f'Unexpected negative result for {name}: {exc}')
            print(f'REJECT {name}: {exc}')
        else:
            raise AssertionError(f'Accepted invalid case: {name}')
    def mutate(name,wanted,apply):
        fixture=copy.deepcopy(rows)
        apply(fixture)
        rejects(name,lambda:check_rows(root,fixture),wanted)
    mutate('missing_variant','Missing or swapped variant',lambda data:data[0]['variants'].pop())
    mutate('swapped_variants','Missing or swapped variant',lambda data:data[0]['variants'].reverse())
    mutate('repeated_family','Duplicate Val40 source family',lambda data:data.append(data[0]))
    mutate('wrong_revision','Native render revision mismatch',lambda data:data[0].update(render_revision=100))
    f1=dict(source_family_id='family-A',split='train',aliases=['alias-A'],content_asset_sha256=['shared-sha'])
    for key,value in (('source_family_id','family-A'),('aliases',['alias-A']),('content_asset_sha256',['shared-sha'])):
        f2=dict(source_family_id='family-B',split='val')
        f2[key]=value
        rejects(f'cross_split_{key}',lambda:audit_splits([f1,f2]),'Cross-split overlap')
    with tempfile.TemporaryDirectory(prefix='val40_fixture_') as tmp:
        path=Path(tmp)
        (path/'damaged.png').write_bytes(b'damaged fixture')
        rejects('damaged_asset',lambda:ref(path,dict(path='damaged.png',sha256='0'*64)),'Asset SHA mismatch')
    R=np.zeros((720,1280),bool)
    R[195:211,300:344]=True
    M=R.copy()
    V=np.ones_like(R)
    rejects('wrong_V_shape',lambda:check_masks(R,M,V[:-1]),'Invalid mask shape')
    V[203,305]=False
    rejects('target_invalid_in_V',lambda:check_masks(R,M,V),'Target ROI intersects invalid V')
    return 10


def audit(root):
    files,nbytes=check_inventory(root)
    metadata=read(root/'PACKAGE_VAL40.json')
    directions=read(root/'native'/'package.json')
    require(metadata['native_sample_set_hash']==directions['sample_set_hash'],'Wrong native sample set')
    print(f'PASS inventory {files} files / {nbytes} bytes',flush=True)
    rows=jsonl(root/'manifest.jsonl')
    check_rows(root,rows)
    pair=Val40Dataset(root,'paired','full')
    independent=Val40Dataset(root,'independent','crop')
    for j,row in enumerate(rows):
        k=pair[j]
        x,y,z,t=row['crop_xyxy']
        sl=np.s_[y:t,x:z]
        same_diff=(k['v0']['clean']!=k['v1']['clean']).any(axis=2)
        require(np.array_equal(k['M'],same_diff),'M does not match clean pair difference')
        r_expected=np.zeros((720,1280),bool)
        a,b,c,d=row['roi_bbox']
        r_expected[b:d,a:c]=True
        for v,label in enumerate(('v0','v1')):
            f=k[label]
            cv=independent[j*2+v]
            refs=row['variants'][v]
            for key in ('camera','clean'):
                require(f[key].shape==(720,1280,3) and f[key].dtype==np.float32 and np.isfinite(f[key]).all() and
                        0<=f[key].min()<=f[key].max()<=1,'Bad RGB/shape/value range')
                require(cv[key].shape==(384,384,3) and np.array_equal(f[key][sl],cv[key]),'Crop or independent tensor differs')
            restored=image_array(root,refs['clean_crop'],'RGB',(384,384)).astype(np.float32)/255
            require(np.array_equal(restored,cv['clean']),'Stored clean crop differs')
            require(np.array_equal(f['R'],r_expected),'R bbox does not match raster')
            check_masks(f['R'],k['M'],f['V'])
            check_masks(cv['R'],cv['M'],cv['V'],(384,384))
            require(cv['target']==refs['target'] and cv['variant']==label and
                    cv['target'] in ref(root,refs['transcript']).read_text('utf-8'),'Variant target/transcript differs')
    require(len(pair)==40 and len(independent)==80,'Wrong loader count')
    print('PASS loader 40 paired / 80 independent from released directory; RGB, v0/v1, clean crop, R/M/V and targets',flush=True)
    print(f'PASS {negative_tests(root,rows)} negative cases',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    audit(args.root.resolve())
