"""Validate a portable Test100 dataset and read paired or independent samples."""
import argparse
import copy
import hashlib
import json
import unicodedata
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from check_zip import checked_path, sha

IDS = {f'TEST-{i:03d}' for i in range(1,101)}
COUNTS = {'vi_tone':25,'decimal':25,'compare':25,'operator':25}
BATCHES = {f'B{i:02d}':25 for i in range(1,5)}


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
    evidence = root / 'evidence'
    registry = read(evidence / 'TEST100_SPLIT_SUPPLEMENT_V1_0_0_RELEASE.json')
    index = read(evidence / 'SOURCE_COMPARISON_INDEX.json')
    require(registry['state']=='TEST100_COMPLETE' and registry['source_releases']==index['fingerprints'],
            'Release registry or source fingerprints differ')
    require(len(index['train'])==160 and len(index['val'])==40,'Incomplete comparison index')
    families = {r['pair_id']:r for r in registry['families']}
    require(len(registry['families'])==len(families)==100 and set(families)==IDS, 'Incomplete test registry')
    require(len(rows)==100 and {r['pair_id'] for r in rows}==IDS, 'Missing or duplicate Test100 pair')
    require(len({r['source_family_id'] for r in rows})==len(rows), 'Duplicate Test100 source family')
    require(Counter(r['capture_batch'] for r in rows)==BATCHES,'Invalid batch counts')
    require(Counter(r['group'] for r in rows)==COUNTS and
            Counter(r['subtype'] for r in rows if r['group']=='compare')=={'lt_le':12,'gt_ge':13},'Invalid group counts')
    audit_splits([*index['train'],*index['val'],*[
        dict(r,content_asset_sha256=[r['assets'][n] for n in ('v0.png','v1.png','transcript_v0.txt','transcript_v1.txt')])
        for r in families.values()]])
    native = {r['record_id']:r for r in jsonl(root/'native'/'manifest.jsonl')}
    native_files = read(root/'native'/'files.json')
    require(len(native)==100 and len({r['native_record_id'] for r in rows})==100,'Native record count')
    checks = {}
    for batch in BATCHES:
        checklist = read(evidence / f'CHECKLIST_{batch}.json')
        require(checklist['batch']==batch and len(checklist['items'])==50,'Invalid checklist batch')
        for item in checklist['items']:
            require(item['item'] not in checks,'Repeated checklist item')
            checks[item['item']] = (batch,item)
    seen_raw = set()
    seen_items = set()
    def native_path(refdata, rel):
        return refdata==dict(path='native/'+rel,sha256=native_files[rel])
    for row in rows:
        pid = row['pair_id']
        r = families[pid]
        require(row['split']==r['split']=='test' and row['role']=='real_test','Role or split incorrect')
        require(row['capture_batch']==r['capture_batch'],'Wrong batch for test pair')
        require(all(row[k]==r[k] for k in ('source_family_id','source_content_id','aliases','related_family_ids',
                'group','subtype','crop_xyxy','roi_bbox','roi_xyxy_in_crop')) ,f'Registry mapping differs: {pid}')
        base = native[row['native_record_id']]
        require((row['native_pair_id'],row['native_render_id'],row['label_revision'],row['condition_id'])==
                (base['pair_id'],base['render_version'],base['label_version'],base['condition_id']) and
                (row['native_pair_id'],row['native_render_id'])==(r['native_pair'],r['native_render']) and
                row['render_revision']==r['render_revision']==row['label_revision'] and
                row['content_revision']==r['content_revision'],'Native render revision mismatch')
        meta = read(ref(root,row['native_metadata']))
        ext = meta['external_source']
        require(row['native_metadata']==dict(path='native/'+base['metadata_path'],sha256=base['metadata_sha256']) and
                ext['external_pair_id']==pid and ext['pair_revision']==row['render_revision'] and
                base['split']==base['phase']=='pilot' and base['source_type']=='real_capture','Native metadata binding')
        require([v['variant'] for v in row['variants']]==['v0','v1'],'Missing or swapped variant')
        require(native_path(row['M'],base['delta_mask_path']),'Native M binding')
        x,y,z,t = row['crop_xyxy']
        require(0<=x<z<=1280 and 0<=y<t<=720 and z-x==t-y==384,'Invalid crop bounds')
        a,b,c,d = row['roi_bbox']
        require(x<=a<c<=z and y<=b<d<=t and [a-x,b-y,c-x,d-y]==row['roi_xyxy_in_crop'],'Target ROI outside crop')
        for j,v in enumerate(row['variants']):
            variant = v['variant']
            bv = base['variants'][variant]
            it,cap,al = (meta[k][j] for k in ('items','captures','alignments'))
            batch,check = checks[it['id']]
            require(batch==row['capture_batch'] and row['session_id']==it['session']==check['session'] and
                    it['condition']==row['condition_id']==check['condition'],'Wrong batch or session binding')
            require((check['pair_id'],check['variant'],check['filename'],check['native_pair'],check['native_render'],
                     check['content_revision'],check['render_revision'])==
                    (pid,variant,cap['filename'],row['native_pair_id'],row['native_render_id'],
                     row['content_revision'],row['render_revision']),'Checklist identity differs')
            require(v['plate']['path']==f'evidence/plates/{pid}_{variant}.png' and
                    v['plate']['sha256']==check['plate_sha256'] and it['plate']==check['plate_path'],'Plate binding differs')
            require(v['item_id']==it['id']==cap['item']==al['item'] and
                    v['capture_id']==cap['id']==bv['capture_id']==al['capture'] and
                    v['alignment_id']==al['id']==cap['alignment'],'Native variant mapping')
            require(v['raw']['sha256']==bv['raw_hash']==cap['raw_hash'] and
                    cap['raw_hash'] not in seen_raw and it['id'] not in seen_items,'Duplicate or wrong raw or item binding')
            seen_raw.add(cap['raw_hash'])
            seen_items.add(it['id'])
            for role,key in (('raw','raw_path'),('oriented','oriented_path'),('camera','input_path'),
                             ('clean','target_path'),('V','valid_mask_path')):
                require(native_path(v[role],bv[key]),f'Native asset mapping differs: {role}')
            require(v['clean']['sha256']==r['assets'][f'{variant}.png']==it['clean_hash']==check['clean_sha256'] and
                    v['clean_crop']['sha256']==r['crop_assets'][f'{variant}.png'] and
                    v['transcript']['sha256']==r['assets'][f'transcript_{variant}.txt'],'Clean/crop/transcript lineage')
            require(native_path(row['R'],bv['roi_path']) and
                    v['target']==bv['target_text']==check['displayed_target']==r['target_values'][j] and
                    row['M']['sha256']==r['assets']['M.png'] and row['R']['sha256']==r['assets']['R.png'] and
                    row['M_crop']['sha256']==r['crop_assets']['M.png'] and row['R_crop']['sha256']==r['crop_assets']['R.png'],
                    'Native mask or target binding')
            require(v['H']==al['meta']['H'] and np.asarray(v['H']).shape==(3,3) and np.isfinite(v['H']).all() and
                    v['transform']==al['meta'] and v['frames']==cap['frames'],'Invalid alignment transform')
            require(v['qc']==al['qc'] and v['reading_eligible'] is True and v['pixel_eligible'] is True and
                    al['status']=='pixel' and cap['selected'] and cap['identity']=='verified','QC eligibility differs')
    require(seen_items==set(checks),'Incomplete checklist coverage')
    return families


def check_masks(R,M,V,shape=(720,1280)):
    require(all(a.shape==shape and a.dtype==np.bool_ for a in (R,M,V)),'Invalid mask shape or dtype')
    require(M.any() and not (M&~R).any(),'M must be nonempty and inside R')
    require(R.any() and not (R&~V).any(),'Target ROI intersects invalid V')


def image_array(root, file_ref,mode,size):
    with Image.open(ref(root,file_ref)) as im:
        require(im.mode==mode and im.size==size,f'Invalid raster: {file_ref["path"]}')
        return np.asarray(im).copy()


def binary(root, file_ref, size):
    pixels = image_array(root,file_ref,'L',size)
    require(np.isin(pixels,(0,255)).all(),'Non-binary mask')
    return pixels>0


class Test100Dataset:
    """Read native real-camera pairs with Test100 roles and an optional fixed crop."""
    def __init__(self,root,mode='paired',frame='crop'):
        self.root=Path(root).resolve()
        require(mode in ('paired','independent') and frame in ('crop','full'),'Unknown mode or frame')
        self.mode=mode
        self.frame=frame
        self.rows=jsonl(self.root/'manifest.jsonl')
        check_rows(self.root,self.rows)

    def __len__(self):
        return len(self.rows)*(2 if self.mode=='independent' else 1)

    def __getitem__(self,index):
        if index<0:
            index+=len(self)
        if not 0<=index<len(self):
            raise IndexError(index)
        pair_index,v=divmod(index,2) if self.mode=='independent' else (index,None)
        row=self.rows[pair_index]
        if self.frame=='crop':
            x,y,z,t=row['crop_xyxy']
            sl=np.s_[y:t,x:z]
        else:
            sl=np.s_[:,:]
        size=(1280,720)
        roi = binary(self.root,row['R'],size)[sl]
        mask = binary(self.root,row['M'],size)[sl]
        def convert(j):
            data = row['variants'][j]
            camera = image_array(self.root,data['camera'],'RGB',size)[sl].astype(np.float32)/255
            clean = image_array(self.root,data['clean'],'RGB',size)[sl].astype(np.float32)/255
            return dict(camera=camera,clean=clean,R=roi,V=binary(self.root,data['V'],size)[sl],
                        target=data['target'],variant=data['variant'],H=data['H'],qc=data['qc'],
                        reading_eligible=data['reading_eligible'],pixel_eligible=data['pixel_eligible'])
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
    mutate('repeated_pair','Missing or duplicate Test100 pair',lambda data:data[1].update(pair_id=data[0]['pair_id']))
    mutate('repeated_family','Duplicate Test100 source family',
           lambda data:data[1].update(source_family_id=data[0]['source_family_id']))
    def swap_batches(data):
        other=next(r for r in data if r['capture_batch']!=data[0]['capture_batch'])
        other['capture_batch'],data[0]['capture_batch']=data[0]['capture_batch'],other['capture_batch']
    mutate('wrong_batch','Wrong batch for test pair',swap_batches)
    mutate('wrong_role','Role or split incorrect',lambda data:data[0].update(role='real_validation'))
    mutate('wrong_revision','Native render revision mismatch',lambda data:data[0].update(render_revision=100))
    f1=dict(source_family_id='family-A',split='train',aliases=['alias-A'],content_asset_sha256=['shared-sha'])
    for key,value in (('source_family_id','family-A'),('aliases',['alias-A']),('content_asset_sha256',['shared-sha'])):
        for split in ('train','val'):
            source=dict(f1,split=split)
            test=dict(source_family_id='family-B',split='test')
            test[key]=value
            rejects(f'cross_split_{split}_{key}',lambda:audit_splits([source,test]),'Cross-split overlap')
    with tempfile.TemporaryDirectory(prefix='test100_fixture_') as tmp:
        path=Path(tmp)
        (path/'damaged.png').write_bytes(b'damaged fixture')
        rejects('damaged_asset',lambda:ref(path,dict(path='damaged.png',sha256='0'*64)),'Asset SHA mismatch')
        rejects('path_escape',lambda:ref(path,dict(path='../outside.png',sha256='0'*64)),'Unsafe path')
    R=np.zeros((720,1280),bool)
    R[195:211,300:344]=True
    M=R.copy()
    V=np.ones_like(R)
    rejects('wrong_V_shape',lambda:check_masks(R,M,V[:-1]),'Invalid mask shape')
    V[203,305]=False
    rejects('target_invalid_in_V',lambda:check_masks(R,M,V),'Target ROI intersects invalid V')
    return 17


def check_sources(root, rows):
    """Compare the packaged Test100 renders and transcripts to the reverified reference index."""
    index = read(root/'evidence'/'SOURCE_COMPARISON_INDEX.json')
    package = read(root/'PACKAGE_TEST100.json')
    require(index['fingerprints']==package['source_releases'],'Reference source audit fingerprint differs')
    lookup = {}
    def unique(kind, key, owner):
        previous = lookup.get((kind,key))
        require(previous is None,f'Duplicate {kind}: {previous} vs {owner}')
        lookup[kind,key]=owner
    def normalized(text):
        return ' '.join(unicodedata.normalize('NFC',text).casefold().split())
    def text_hash(text):
        return hashlib.sha256(normalized(text).encode('utf-8')).hexdigest()
    for key in ('train','val'):
        for row in index[key]:
            owner = (key,row['pair_id'])
            for alias in {row['source_family_id'],row['source_content_id'],*row['aliases'],*row['related_family_ids']} - {None}:
                lookup.setdefault(('source',alias),owner)
            lookup.setdefault(('shared',text_hash(row['shared_transcript'].replace('{target}',''))),owner)
            for asset in row['assets'].values():
                lookup.setdefault(('file',asset['sha256']),owner)
                for kind in ('rgb','text'):
                    if kind+'_sha256' in asset:
                        lookup.setdefault((kind,asset[kind+'_sha256']),owner)
    for row in rows:
        owner = ('test',row['pair_id'])
        for alias in {row['source_family_id'],row['source_content_id'],*row['aliases'],*row['related_family_ids']}:
            unique('source',alias,owner)
        metadata = read(ref(root,row['native_metadata']))['external_source']['metadata']
        template = metadata['transcript_template']
        unique('shared',text_hash(template.replace('{target}','')),owner)
        for v in row['variants']:
            body=ref(root,v['transcript']).read_text('utf-8')
            require(body.rstrip('\n')==template.replace('{target}',v['target']).rstrip('\n'),'Native transcript does not match the declared target slot')
            unique('text',text_hash(body),(owner,v['variant']))
            unique('file',v['transcript']['sha256'],(owner,v['variant']))
            for role in ('clean','clean_crop'):
                with Image.open(ref(root,v[role])) as image:
                    pixels=hashlib.sha256(image.tobytes()).hexdigest()
                key=(owner,v['variant'],role)
                unique('rgb',pixels,key)
                unique('file',v[role]['sha256'],key)
    print('PASS source separation: 100 Test vs 160 Train and 40 Val; 400 clean RGB assets, 200 transcripts and common text checked',flush=True)


def audit(root):
    files,nbytes=check_inventory(root)
    metadata=read(root/'PACKAGE_TEST100.json')
    directions=read(root/'native'/'package.json')
    require(metadata['native_sample_set_hash']==directions['sample_set_hash'],'Wrong native sample set')
    print(f'PASS inventory {files} files / {nbytes} bytes',flush=True)
    rows=jsonl(root/'manifest.jsonl')
    check_rows(root,rows)
    check_sources(root,rows)
    pair=Test100Dataset(root,'paired','full')
    independent=Test100Dataset(root,'independent','crop')
    for j,row in enumerate(rows):
        k=pair[j]
        x,y,z,t=row['crop_xyxy']
        sl=np.s_[y:t,x:z]
        same_diff=(k['v0']['clean']!=k['v1']['clean']).any(axis=2)
        require(np.array_equal(k['M'],same_diff),'M does not match clean pair difference')
        r_expected=np.zeros((720,1280),bool)
        a,b,c,d=row['roi_bbox']
        r_expected[b:d,a:c]=True
        require(np.array_equal(binary(root,row['R_crop'],(384,384)),r_expected[sl]) and
                np.array_equal(binary(root,row['M_crop'],(384,384)),k['M'][sl]),'Packaged crop R/M differs')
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
    require(len(pair)==100 and len(independent)==200,'Wrong loader count')
    print('PASS loader 100 paired / 200 independent from released directory; RGB, v0/v1, clean crop, R/M/V and targets',flush=True)
    print(f'PASS {negative_tests(root,rows)} negative cases',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    audit(args.root.resolve())

