"""Portable dataset validator / loader. No web server, GPU or torch required."""
import json
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
from .store import digest,fullpath
from .render import semantics
from .quality import inverse_mapping, source_projection

PURPOSES=('main_research','pilot_paired','fixture_test')
SCHEMA={
    '$schema':'https://json-schema.org/draft/2020-12/schema', 'type':'object',
    'required':['schema_version','dataset_version','record_id','group_id','pair_id','phase','split','source_type','condition_id','render_version','variants','delta_mask_path','metadata_path'],
    'properties':{'schema_version':{'const':'1.0'},'variants':{'type':'object','required':['v0','v1'],
        'additionalProperties':{'type':'object','required':['input_path','target_path','roi_path','valid_mask_path','target_text','capture_id','raw_hash'],
         'properties':{k:{'type':'string'} for k in ['input_path','target_path','roi_path','valid_mask_path','target_text','capture_id','raw_hash']}}}}
}


def safe(root, rel):
    root=fullpath(root)
    pp=PurePosixPath(rel)
    if pp.is_absolute() or '..' in pp.parts or '\\' in rel or ':' in rel:raise ValueError('Path không an toàn: '+rel)
    p=(root/rel).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError('Path ra ngoài root')
    return p


def validate(root):
    import jsonschema
    root=fullpath(root);errors=[]
    try:
        package=json.loads((root/'package.json').read_text('utf-8'))
        inventory=json.loads((root/'files.json').read_text('utf-8'))
        rows=[json.loads(line) for line in (root/'manifest.jsonl').read_text('utf-8').splitlines() if line.strip()]
        for rel,sha in inventory.items():
            if digest(safe(root,rel).read_bytes())!=sha:errors.append('Hash sai: '+rel)
        if digest(rows)!=package['sample_set_hash']:errors.append('sample_set_hash không khớp')
        if not rows:errors.append('Manifest paired rỗng')
        if package['purpose'] not in PURPOSES:errors.append('purpose không hợp lệ cho paired loader')
        groups={};families={};record_ids=set();reference_cache={}
        for row in rows:
            prefix=row.get('record_id','unknown')+': '
            try:
                jsonschema.validate(row,SCHEMA)
                if row['record_id'] in record_ids:raise ValueError('record_id trùng')
                record_ids.add(row['record_id'])
                old=groups.setdefault(row['group_id'],row['split'])
                if old!=row['split']:raise ValueError('Group leakage')
                purpose=package['purpose']
                if purpose=='main_research' and (row['phase']!='main' or row['split'] not in ('train','val','test') or row['source_type']!='real_capture'):raise ValueError('Nguồn/phase/split không hợp lệ cho main research')
                if purpose=='pilot_paired' and (row['phase']!='pilot' or row['split']!='pilot' or row['source_type']!='real_capture'):raise ValueError('Nguồn/phase/split không hợp lệ cho pilot')
                if purpose=='fixture_test' and (row['phase']!='fixture' or row['source_type']!='synthetic_fixture'):raise ValueError('Nguồn/phase không phải fixture')
                meta_path=safe(root,row['metadata_path'])
                if 'metadata_sha256' in row and digest(meta_path.read_bytes())!=row['metadata_sha256']:
                    raise ValueError('Hash metadata snapshot không khớp')
                meta=json.loads(meta_path.read_text('utf-8'))
                if (meta['render']['info'].get('external_reference') or meta.get('external_source')
                        or meta['render']['info']['scene'].get('template_id')=='external_clean_reference'):
                    from .references import verify_exported_source
                    if purpose!='pilot_paired':raise ValueError('Nguồn external chỉ thuộc pilot_paired')
                    if 'external_source' not in meta:raise ValueError('Thiếu snapshot nguồn external')
                    verify_exported_source(meta['render'],meta['external_source'],lambda rel:safe(root,rel).read_bytes(),reference_cache)
                family=meta['group'].get('family',row['group_id'])
                if families.setdefault(family,row['split'])!=row['split']:
                    raise ValueError('Source family leakage')
                for key,value in semantics(meta['render']['info']).items():
                    if key in row and row[key]!=value:raise ValueError('Context metadata không khớp: '+key)
                if meta['render']['id']!=row['render_version'] or meta['pair']['current']!=row['render_version']:raise ValueError('Revision không khớp snapshot')
                if meta['render']['status']!='locked' or meta['render']['label_version']!=row.get('label_version'):raise ValueError('Nhãn chưa khóa hoặc sai revision')
                if meta['group']['id']!=row['group_id'] or meta['pair']['group_id']!=row['group_id'] or meta['group']['split']!=row['split']:raise ValueError('Group/split không khớp snapshot')
                captures=meta['captures'];als=meta['alignments']
                if captures[0]['id']==captures[1]['id'] or captures[0]['raw_hash']==captures[1]['raw_hash']:raise ValueError('Hai biến thể dùng cùng capture')
                m=mask(root,row['delta_mask_path'],inventory)
                if not m.any():raise ValueError('M rỗng')
                size=m.shape
                for index,v in enumerate(['v0','v1']):
                    d=row['variants'][v]
                    for key in ['input_path','target_path','roi_path','valid_mask_path','raw_path','oriented_path']:
                        rel=d.get(key)
                        if rel and rel not in inventory:raise ValueError('Path thiếu trong inventory: '+rel)
                    x=Image.open(safe(root,d['input_path']));y=Image.open(safe(root,d['target_path']))
                    if x.mode!='RGB' or y.mode!='RGB' or x.size!=y.size or (y.height,y.width)!=size:raise ValueError('RGB/dimensions sai')
                    r=mask(root,d['roi_path'],inventory);valid=mask(root,d['valid_mask_path'],inventory)
                    if r.shape!=size or valid.shape!=size or (m&~r).any() or (r&~valid).any():raise ValueError('R/M/valid không cùng canvas hoặc target bị cắt')
                    if als[index]['status']!='pixel' or als[index]['render']!=row['render_version'] or captures[index]['identity']!='verified' or not captures[index]['selected']:raise ValueError('QC/identity/revision không đạt')
                    if captures[index]['source_type']!=row['source_type'] or d['capture_id']!=captures[index]['id']:raise ValueError('Provenance sai')
                    if d.get('raw_path') and digest(safe(root,d['raw_path']).read_bytes())!=d['raw_hash']:raise ValueError('Raw hash sai')
                    if 'metadata_sha256' in row:
                        item=meta['items'][index];cap=captures[index];a=als[index];rv=meta['render']
                        session=meta['sessions'][item['session']]
                        if (item['variant']!=index or item['pair']!=row['pair_id'] or item['render']!=rv['id']
                                or item['condition']!=row['condition_id'] or session['condition']!=item['condition']
                                or item['id'] not in session['items'] or cap['item']!=item['id'] or a['item']!=item['id']
                                or a['capture']!=cap['id'] or a['raw_hash']!=cap['raw_hash'] or d['raw_hash']!=cap['raw_hash']
                                or a.get('variant',index)!=index or a.get('condition',item['condition'])!=item['condition']
                                or cap.get('qr_binding',item['id'])!=item['id']):
                            raise ValueError('Snapshot sai capture/variant/revision/condition')
                        if (d['target_path']!=rv['clean'][index] or d['input_path']!=a['image'] or d['roi_path']!=rv['roi']
                                or d['valid_mask_path']!=a['valid'] or d['raw_path']!=cap['raw'] or d['oriented_path']!=cap['oriented']
                                or d['target_text']!=rv['info']['scene']['targets'][index]
                                or item['clean_hash']!=inventory[d['target_path']]):
                            raise ValueError('Snapshot sai asset nguồn/nhãn')
                        with Image.open(safe(root,d['oriented_path'])) as oriented:
                            inverse=inverse_mapping(a['meta'],item['geometry'],oriented.size)
                            projected=source_projection(rv['info']['roi_bbox'],inverse,item['geometry']['crop'],oriented.size)
                            if list(oriented.size)!=cap['size'] or projected['clipped']:
                                raise ValueError('ROI không đủ trong frame nguồn')
                if row['delta_mask_path'] not in inventory or row['metadata_path'] not in inventory:raise ValueError('Thiếu nhãn trong inventory')
            except Exception as exc:errors.append(prefix+str(exc))
        return dict(valid=not errors,errors=errors,records=len(rows),groups=len(groups),images=len(rows)*4,purpose=package['purpose'])
    except Exception as exc:return dict(valid=False,errors=[str(exc)],records=0)


def mask(root,path,inventory):
    if path not in inventory:raise ValueError('Mask thiếu trong inventory')
    image=Image.open(safe(root,path))
    arr=np.asarray(image)
    if image.mode!='L' or not set(np.unique(arr)).issubset({0,255}):raise ValueError('Mask phải L, 0/255')
    return arr>0


class PairDataset:
    def __init__(self,root,mode='paired'):
        self.root=fullpath(root)
        result=validate(self.root)
        if not result['valid']:raise ValueError('\n'.join(result['errors']))
        if mode not in ('paired','independent'):raise ValueError('mode paired/independent')
        self.mode=mode
        self.rows=[json.loads(l) for l in (self.root/'manifest.jsonl').read_text('utf-8').splitlines() if l.strip()]
        for row in self.rows:
            meta=json.loads(safe(self.root,row['metadata_path']).read_text('utf-8'))
            for key,value in semantics(meta['render']['info']).items():row.setdefault(key,value)
            row.setdefault('layout_metrics',meta['render']['info'].get('layout_metrics'))
            row.setdefault('capture_qc',[a.get('qc') for a in meta['alignments']])
            row.setdefault('capture_frames',[c.get('frames') for c in meta['captures']])

    def __len__(self):return len(self.rows)*(2 if self.mode=='independent' else 1)

    def __getitem__(self,index):
        row=self.rows[index//2 if self.mode=='independent' else index]
        def one(v):
            d=row['variants'][v]
            return dict(x=np.asarray(Image.open(safe(self.root,d['input_path'])),dtype=np.float32)/255,
                        y=np.asarray(Image.open(safe(self.root,d['target_path'])),dtype=np.float32)/255,
                        roi=np.asarray(Image.open(safe(self.root,d['roi_path'])))>0,
                        valid=np.asarray(Image.open(safe(self.root,d['valid_mask_path'])))>0,target_text=d['target_text'])
        if self.mode=='independent':return dict(**one(['v0','v1'][index%2]),metadata=row)
        return dict(v0=one('v0'),v1=one('v1'),M=np.asarray(Image.open(safe(self.root,row['delta_mask_path'])))>0,metadata=row)
