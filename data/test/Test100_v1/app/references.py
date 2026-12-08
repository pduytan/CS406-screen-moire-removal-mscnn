"""Application-owned clean-reference contract, atomic registration and review evidence.

Uploaded source code is inert provenance. No raster is rendered or re-encoded.
"""
import base64
import copy
import io
import json
import math
import re
import stat
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

import jsonschema
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image

from . import quality
from .render import BASE
from .store import digest, now, uid

MAX_UPLOAD = 160 * 1024 * 1024
MAX_EXPANDED = 512 * 1024 * 1024
MAX_FILE = 50 * 1024 * 1024
MAX_FILES = 10000
SCHEMA = json.loads((BASE / 'configs/clean_reference.schema.json').read_text('utf8'))['$defs']
TARGETS = {t['id']: t for t in json.loads((BASE / 'configs/targets.json').read_text('utf8'))}
KIND = 'external_clean_reference'


def require(condition, field, message):
    if not condition:
        raise ValueError(f'{field}: {message}')


def path_name(name):
    require(isinstance(name,str) and bool(name), 'path', 'Đường dẫn phải là chuỗi không rỗng')
    path = PurePosixPath(name)
    require(isinstance(name, str) and len(name) <= 240 and name.isascii()
            and re.fullmatch(r'[A-Za-z0-9_. /-]+', name) and not path.is_absolute()
            and str(path) == name and all(p not in ('.', '..') and not p.endswith(('.', ' '))
            and p.split('.')[0].upper() not in {'CON', 'PRN', 'AUX', 'NUL', *('COM'+str(i) for i in range(10)), *('LPT'+str(i) for i in range(10))}
            for p in path.parts), name, 'Đường dẫn gói không hợp lệ')
    return name


def text(raw, name):
    try:
        value = raw.decode('utf8')
    except UnicodeDecodeError as exc:
        raise ValueError(f'{name}: cần UTF-8') from exc
    require(not value.startswith('\ufeff') and '\r' not in value
            and unicodedata.normalize('NFC', value) == value, name, 'Cần UTF-8 không BOM, NFC, xuống dòng LF')
    return value


def json_read(raw, name):
    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, name, 'JSON có key trùng '+key)
            result[key] = value
        return result
    try:
        value=json.loads(text(raw, name), object_pairs_hook=unique,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError(name+': số không hữu hạn')))
        def normalized(v):
            if isinstance(v,str):
                require(unicodedata.normalize('NFC',v)==v and '\r' not in v,name,'Giá trị JSON cần NFC và LF')
            elif isinstance(v,float):
                require(math.isfinite(v),name,'Số không hữu hạn')
            elif isinstance(v,dict):
                for key,item in v.items():normalized(key);normalized(item)
            elif isinstance(v,list):
                for item in v:normalized(item)
        normalized(value)
        return value
    except json.JSONDecodeError as exc:
        raise ValueError(f'{name}: JSON lỗi tại dòng {exc.lineno}') from exc


def schema_check(value, kind, name):
    errors = list(jsonschema.Draft202012Validator(SCHEMA[kind]).iter_errors(value))
    if errors:
        e = errors[0]
        raise ValueError(name+'/'+('/'.join(map(str, e.path)))+': '+e.message)


def bbox(box, field):
    require(isinstance(box, list) and len(box) == 4 and all(type(n) is int for n in box)
            and 0 <= box[0] < box[2] <= 1280 and 0 <= box[1] < box[3] <= 720,
            field, 'Bbox cần integer [x0,y0,x1,y1), nằm trong clean 1280×720')


def disjoint(a, b):
    return a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3]


class Bundle:
    def __init__(self, raw):
        require(len(raw) <= MAX_UPLOAD, 'ZIP', 'Tối đa 160 MiB')
        self.raw = raw
        self.files = {}
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                members = archive.infolist()
                require(len(members) <= MAX_FILES, 'ZIP', 'Tối đa 10000 entries')
                require(sum(i.file_size for i in members) <= MAX_EXPANDED, 'ZIP', 'Giải nén tối đa 512 MiB')
                names = set()
                for item in members:
                    name = item.filename.rstrip('/') if item.is_dir() else item.filename
                    path_name(name)
                    require(name.casefold() not in names, name, 'Tên trùng hoặc va chạm hoa/thường')
                    names.add(name.casefold())
                    mode = item.external_attr >> 16
                    require(not stat.S_ISLNK(mode) and not (mode and stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)), name, 'Không nhận liên kết hoặc tệp đặc biệt')
                    require(not item.flag_bits & 1 and item.file_size <= MAX_FILE, name, 'Tệp mã hóa hoặc vượt 50 MiB')
                    if not item.is_dir():
                        self.files[name] = archive.read(item)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as exc:
            raise ValueError('ZIP: không đọc được hoặc CRC sai') from exc
        self.header = json_read(self.read('bundle.json'), 'bundle.json')
        schema_check(self.header, 'bundle', 'bundle.json')
        self.inventory = json_read(self.read('files.json'), 'files.json')
        require(isinstance(self.inventory, dict) and set(self.inventory) == set(self.files)-{'bundle.json', 'files.json'}, 'files.json', 'Inventory thiếu hoặc dư tệp')
        for name, sha in self.inventory.items():
            require(isinstance(sha, str) and re.fullmatch('[0-9a-f]{64}', sha)
                    and digest(self.read(name)) == sha, name, 'SHA-256 không khớp inventory')
        for name, field in [('pairs.jsonl', 'manifest_sha256'), ('files.json', 'inventory_sha256')]:
            require(digest(self.read(name)) == self.header[field], 'bundle.json/'+field, 'Hash không khớp '+name)
        for name, data in self.files.items():
            if Path(name).suffix.lower() in ('.json', '.jsonl', '.txt', '.md', '.py', '.yaml'):
                text(data, name)
        manifest = text(self.read('pairs.jsonl'), 'pairs.jsonl')
        require(manifest.endswith('\n') and all(manifest.splitlines()), 'pairs.jsonl', 'Mỗi dòng là một object, kết thúc LF, không dòng rỗng')
        self.rows = [json_read(line.encode('utf8'), f'pairs.jsonl:{i+1}') for i, line in enumerate(manifest.splitlines())]
        require(len(self.rows) == self.header['pair_count'], 'pair_count', 'Không khớp số dòng pairs.jsonl')
        self.fonts = {}
        for font in self.header['fonts']:
            require(font['font_id'] not in self.fonts, 'fonts', 'Font ID trùng')
            require(digest(self.read(font['file'])) == font['sha256'], font['file'], 'Hash font sai')
            require(bool(text(self.read(font['license_path']), font['license_path']).strip()), font['license_path'], 'Thiếu license')
            try:
                with TTFont(io.BytesIO(self.read(font['file']))) as ft:
                    cmap = ft.getBestCmap()
            except Exception as exc:
                raise ValueError(font['file']+': không đọc được font') from exc
            self.fonts[font['font_id']] = dict(font, cmap=cmap)
        ids = set()
        roles = set()
        self.metrics = []
        for row in self.rows:
            schema_check(row, 'pair', str(row.get('pair_id', '?')))
            pid = row['pair_id']
            require(pid not in ids, pid, 'pair_id trùng')
            ids.add(pid)
            self.metrics.append(self.check_pair(row, roles))
        # Independent of ZIP compression/order; exact member byte hashes identify the inspected content.
        self.fingerprint = digest({n: digest(v) for n, v in sorted(self.files.items())})

    def read(self, name):
        path_name(name)
        require(name in self.files, name, 'Không có tệp được tham chiếu')
        return self.files[name]

    def image(self, name, mode, size=(1280, 720)):
        try:
            raw=self.read(name)
            require(raw[:8]==b'\x89PNG\r\n\x1a\n' and raw[12:16]==b'IHDR' and len(raw)>25
                    and raw[24]==8 and raw[25]==(2 if mode=='RGB' else 0),name,'Cần PNG uint8 đúng color type RGB/L')
            with Image.open(io.BytesIO(raw)) as im:
                require(im.format == 'PNG' and im.mode == mode and im.size == size
                        and not im.getexif() and im.n_frames == 1 and 'transparency' not in im.info
                        and 'icc_profile' not in im.info, name, f'Cần PNG {mode} {size}, không alpha/ICC/EXIF/animation')
                im.load()
                return im.copy()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError(name+': PNG không hợp lệ') from exc

    def check_pair(self, q, roles):
        pid = q['pair_id']
        require(q['source_family_id'].startswith(self.header['bundle_id']+':')
                and ':' in q['source_content_id'], pid+'/source_family_id', 'Cần ID nguồn có namespace')
        reg = TARGETS.get(q['target_ref'])
        require(reg is not None, pid+'/target_ref', 'Target không có trong registry web')
        require(q['edit_type'] == reg['edit_type'] and q['context_type'] in reg['contexts'], pid+'/edit_type', 'Target/context không khớp registry')
        values = [q['variants'][v]['target_text'] for v in ('v0', 'v1')]
        require(len(set(values)) == 2 and set(values) == set(reg['values']), pid+'/variants', 'Target không khớp registry')
        require(q['transcript_template'].count('{target}') == 1, pid+'/transcript_template', 'Cần đúng một anchor {target}')
        require(q['target_font']['font_id'] in self.fonts, pid+'/target_font', 'Font chưa khai báo')
        anchor = q['target_anchor']
        require(0 <= anchor['x'] < 1280 and 0 <= anchor['baseline_y'] <= 720, pid+'/target_anchor', 'Anchor ngoài canvas')
        arrays = []
        for v in ('v0', 'v1'):
            variant = q['variants'][v]
            for key in ('clean_path', 'transcript_path'):
                require(variant[key] not in roles, pid+'/'+key, 'Tài sản đã được gắn variant khác')
                roles.add(variant[key])
            arrays.append(np.asarray(self.image(variant['clean_path'], 'RGB')))
            transcript = text(self.read(variant['transcript_path']), variant['transcript_path'])
            expected = q['transcript_template'].replace('{target}', variant['target_text'], 1).rstrip('\n')+'\n'
            require(transcript == expected and not transcript.endswith('\n\n'), pid+'/'+v+'/transcript', 'Không khớp phép thay anchor và LF')
            bbox(variant['target_ink_bbox'], pid+'/'+v+'/target_ink_bbox')
            ink=variant['target_ink_bbox'];px=q['target_font']['font_px']
            require(abs(ink[0 if anchor['align']=='left' else 2]-anchor['x'])<=2*px
                    and abs(ink[3]-anchor['baseline_y'])<=px, pid+'/'+v, 'BBox không phù hợp anchor/baseline đã khai báo')
            cmap = self.fonts[q['target_font']['font_id']]['cmap']
            require(all(c.isspace() or ord(c) in cmap for c in transcript), pid+'/font', 'Font nguồn thiếu glyph transcript')
        boxes = [q['variants'][v]['target_ink_bbox'] for v in ('v0', 'v1')]
        allowed, roi = q['allowed_target_bbox'], q['roi_bbox']
        bbox(allowed, pid+'/allowed_target_bbox'); bbox(roi, pid+'/roi_bbox')
        require(allowed == [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)], pid+'/allowed_target_bbox', 'Không bằng hợp target ink')
        require(roi == [allowed[0]-10, allowed[1]-10, allowed[2]+10, allowed[3]+10]
                and min(roi[:2]) >= 20 and roi[2] <= 1260 and roi[3] <= 700, pid+'/roi_bbox', 'Lề R cần 10 px, cách mép canvas 20 px')
        r = np.asarray(self.image(q['roi_path'], 'L'))
        m = np.asarray(self.image(q['delta_mask_path'], 'L'))
        expected_r = np.zeros((720, 1280), np.uint8)
        expected_r[roi[1]:roi[3], roi[0]:roi[2]] = 255
        diff = np.any(arrays[0] != arrays[1], axis=2)
        require(np.array_equal(r, expected_r), pid+'/R', 'R không đúng hình chữ nhật roi_bbox')
        require(diff.any() and np.array_equal(m, diff.astype(np.uint8)*255), pid+'/M', 'M phải đúng sai khác RGB, không rỗng, không giãn')
        outside = diff.copy(); outside[allowed[1]:allowed[3], allowed[0]:allowed[2]] = False
        require(not outside.any() and not diff[r == 0].any(), pid+'/M', 'Sai khác ngoài vùng target cho phép')
        for run in q['common_runs']:
            bbox(run['bbox'], pid+'/common_runs/bbox')
            require(disjoint(run['bbox'], roi) and run['font_id'] in self.fonts
                    and 0 <= run['x'] <= 1280 and 0 <= run['baseline_y'] <= 720, pid+'/common_runs', 'Run chạm R hoặc thiếu font/anchor hợp lệ')
            require(all(c.isspace() or ord(c) in self.fonts[run['font_id']]['cmap'] for c in run['text']), pid+'/common_runs/font', 'Font thiếu glyph run')
        selected = list(quality.regions(dict(width=1280, height=720, roi_bbox=roi, common_runs=q['common_runs'])))
        require({n for n, _ in selected} == {'target', 'center_control', 'edge_control'}, pid+'/common_runs', 'Thiếu hai crop đối chứng hợp lệ sau padding')
        for _, box in selected:
            bbox(box, pid+'/QC crop')
        for block in q['content_blocks']:
            bbox(block['bbox'], pid+'/content_blocks')
        src = q['source']
        if src['source_path'] is not None:
            self.read(src['source_path'])
        for asset in src['illustration_assets']:
            self.read(asset['path'])
        require(all(':' in family for family in src['related_family_ids']),pid+'/related_family_ids','Họ liên quan cần namespace')
        # Optional final-raster evidence, never require a specific builder or re-rasterize a font.
        sample = q['extensions'].get('cs406.sample')
        if sample:
            require(isinstance(sample, dict), pid+'/extensions', 'cs406.sample cần object')
            if 'target_alpha_paths' in sample or 'common_canvas_path' in sample:
                require(isinstance(sample.get('target_alpha_paths'), list) and len(sample['target_alpha_paths']) == 2
                        and 'common_canvas_path' in sample and isinstance(sample.get('target_color'), str), pid+'/extensions', 'Thiếu bằng chứng alpha/composite')
                common = self.image(sample['common_canvas_path'], 'RGB')
                for i, alpha_path in enumerate(sample['target_alpha_paths']):
                    alpha = self.image(alpha_path, 'L')
                    require(list(alpha.getbbox() or []) == boxes[i], pid+'/target_alpha', 'BBox alpha không khớp variant')
                    composed = Image.composite(Image.new('RGB', (1280, 720), sample['target_color']), common, alpha)
                    require(np.array_equal(np.asarray(composed), arrays[i]), pid+'/target_alpha', 'Variant PNG không khớp bằng chứng composite')
        return dict(pair_id=pid, delta_pixels=int(diff.sum()), roi_bbox=roi,
                    qc_regions=[dict(name=n, bbox=b) for n, b in selected])

    def pair_fingerprint(self, row):
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for v in value.values():
                    yield from strings(v)
            elif isinstance(value, list):
                for v in value:
                    yield from strings(v)
        refs = set(strings(row)) & self.files.keys()
        refs.update(f[k] for f in self.header['fonts'] for k in ('file', 'license_path'))
        return digest(dict(pair=row, fonts=self.header['fonts'], renderer=self.header['renderer'], assets={n: digest(self.files[n]) for n in sorted(refs)}))

    def summary(self):
        return dict(valid=True, errors=[], warnings=['Nhãn và ngữ nghĩa cần người dùng rà; ID họ khai báo chưa chứng minh độc lập.'],
                    bundle=self.header, fingerprint=self.fingerprint, declared_families=len({q['source_family_id'] for q in self.rows}),
                    pairs=[dict(pair_id=q['pair_id'], pair_revision=q['pair_revision'], targets=[q['variants'][v]['target_text'] for v in ('v0','v1')],
                                target_ref=q['target_ref'], font=q['target_font'], source=q['source']) for q in self.rows], checks=self.metrics)


def source_review_error(rv, source):
    ref = rv['info'].get('external_reference')
    if not ref:
        return None
    evidence = source.get('review') or {}
    if source.get('kind') != KIND or source.get('id') != ref['source_id'] or source.get('fingerprint') != ref['fingerprint'] or source.get('render') != rv['id']:
        return 'Nguồn external không khớp render/fingerprint'
    if not (evidence.get('fingerprint') == ref['fingerprint'] and evidence.get('render') == rv['id']
            and evidence.get('scope') == 'source+both_variants+transcript+R+M+family'
            and all(evidence.get(k) for k in ('actor', 'reason', 'time'))):
        return 'Thiếu review nguồn external đúng revision'
    return None


class References:
    def __init__(self, service):
        self.service = service
        self.s = service.s
        self.cache = {}

    def own(self, project, id, kind):
        doc = self.s.get(id, kind)
        require(doc['project'] == project, id, 'Bản ghi khác dự án')
        return doc

    def available(self, project):
        p = self.s.get(project, 'project')
        require(p['phase'] == 'pilot', 'project.phase', 'Gói sạch này chỉ nhập vào pilot; tạo dự án pilot thử mới')
        require(not p['split_locked'] and not self.service.phase_info(project)['blockers'], 'project', 'Đã khóa split/có lịch sử thu hoặc xuất; dùng dự án pilot thử mới')
        return p

    def inspect(self, project, raw):
        with self.s.lock:
            self.s.get(project, 'project')
            bundle = Bundle(raw)
            old = next((r for r in self.s.all('reference_import', project) if r['bundle_id'] == bundle.header['bundle_id'] and r['bundle_revision'] == bundle.header['bundle_revision'] and r['fingerprint'] == bundle.fingerprint), None)
            if not old:
                self.available(project)
            stage = dict(id=uid('RI'), project=project, fingerprint=bundle.fingerprint, summary=bundle.summary(),
                         zip_path=self.s.asset(project, 'reference_bundles', raw, '.zip'), zip_sha256=digest(raw), created=now(), status='inspected')
            self.s.put('reference_inspection', stage)
            return dict(token=stage['id'], **stage['summary'])

    def preview(self, project, token, index):
        with self.s.lock:
            stage = self.own(project, token, 'reference_inspection')
            bundle = Bundle(self.s.path(stage['zip_path']).read_bytes())
            require(0 <= index < len(bundle.rows), 'index', 'Cặp xem trước không tồn tại')
            row = bundle.rows[index]
            encoded = lambda name: 'data:image/png;base64,'+base64.b64encode(bundle.read(name)).decode('ascii')
            return dict(pair=row, clean=[encoded(row['variants'][v]['clean_path']) for v in ('v0', 'v1')],
                        transcript=[text(bundle.read(row['variants'][v]['transcript_path']), v) for v in ('v0', 'v1')],
                        R=encoded(row['roi_path']), M=encoded(row['delta_mask_path']))

    def commit(self, project, token):
        with self.s.lock:
            stage = self.own(project, token, 'reference_inspection')
            raw = self.s.path(stage['zip_path']).read_bytes()
            require(digest(raw) == stage['zip_sha256'], token, 'ZIP staging đã đổi')
            bundle = Bundle(raw)
            require(bundle.fingerprint == stage['fingerprint'], token, 'Kết quả kiểm đã stale')
            header = bundle.header
            previous = [r for r in self.s.all('reference_import', project) if r['bundle_id'] == header['bundle_id']]
            same = next((r for r in previous if r['bundle_revision'] == header['bundle_revision']), None)
            if same:
                require(same['fingerprint'] == bundle.fingerprint, 'bundle_revision', 'Cùng ID/revision nhưng nội dung khác; cần revision mới')
                return dict(same, reused_receipt=True, new_pairs=0)
            self.available(project)
            require(not previous or header['bundle_revision'] > max(r['bundle_revision'] for r in previous), 'bundle_revision', 'Revision bundle phải tăng')
            sources = [s for s in self.s.all('reference_source', project) if s['bundle_id'] == header['bundle_id']]
            planned = []
            for row in bundle.rows:
                fingerprint = bundle.pair_fingerprint(row)
                revisions = [s for s in sources if s['external_pair_id'] == row['pair_id']]
                old = next((s for s in revisions if s['pair_revision'] == row['pair_revision']), None)
                if old:
                    require(old['fingerprint'] == fingerprint, row['pair_id'], 'Cùng pair revision nhưng nội dung/nhãn đổi')
                elif revisions:
                    require(row['pair_revision'] > max(s['pair_revision'] for s in revisions), row['pair_id'], 'Pair revision phải tăng')
                    require(all(s['metadata']['source_family_id'] == row['source_family_id'] for s in revisions), row['pair_id'], 'Không được đổi family của cùng pair')
                planned.append((row, fingerprint, old, max(revisions, key=lambda s:s['pair_revision']) if revisions else None))
            # All checks above precede writes. Immutable content-addressed files can be safely
            # reused after a DB failure. No partially committed research records are exposed.
            assets = {name: self.s.asset(project, 'reference_assets', data, Path(name).suffix or '.bin') for name, data in bundle.files.items()}
            for name, rel in assets.items():
                require(digest(self.s.path(rel).read_bytes()) == digest(bundle.files[name]), name, 'Hash sau lưu sai')
            receipt = dict(id=uid('RB'), project=project, bundle_id=header['bundle_id'], bundle_revision=header['bundle_revision'],
                           fingerprint=bundle.fingerprint, header=header, zip_path=stage['zip_path'], zip_sha256=digest(raw),
                           assets=assets, created=now(), mapping=[], new_pairs=0, reused_pairs=0, revised_pairs=0)
            updates = []
            groups = self.s.all('group', project)
            for row, fingerprint, old, prior in planned:
                if old:
                    receipt['mapping'].append(dict(external_pair_id=row['pair_id'], pair_revision=row['pair_revision'], source_id=old['id'], pair_id=old['pair'], render_id=old['render'], group_id=old['group']))
                    receipt['reused_pairs'] += 1
                    continue
                group = next((g for g in groups if g['family'] == row['source_family_id']), None)
                if group is None:
                    group = dict(id=uid('G'), project=project, family=row['source_family_id'], phase='pilot', split='unassigned', reviewed=False)
                    groups.append(group); updates.append(('group', group, project))
                pair = copy.deepcopy(self.s.get(prior['pair'], 'pair')) if prior else dict(id=uid('P'), project=project, group_id=group['id'], edit_type=row['edit_type'], created=now())
                source_id, render_id = uid('RS'), uid('RV')
                pair.update(current=render_id, edit_type=row['edit_type'])
                info = native_info(bundle, row, source_id, fingerprint)
                clean = [assets[row['variants'][v]['clean_path']] for v in ('v0', 'v1')]
                roi, delta = assets[row['roi_path']], assets[row['delta_mask_path']]
                rv = dict(id=render_id, project=project, pair_id=pair['id'], label_version=row['pair_revision'], status='rendered', created=now(), info=info,
                          clean=clean, roi=roi, delta=delta, hashes={rel: digest(self.s.path(rel).read_bytes()) for rel in [*clean, roi, delta]})
                source = dict(id=source_id, kind=KIND, project=project, bundle_id=header['bundle_id'], pair_revision=row['pair_revision'], external_pair_id=row['pair_id'],
                              metadata=row, fingerprint=fingerprint, pair=pair['id'], render=render_id, group=pair['group_id'], receipt=receipt['id'], assets=assets,
                              zip_path=stage['zip_path'], zip_sha256=digest(raw), header=header, review=None, created=now())
                updates.extend([('pair', pair, project), ('render', rv, project), ('reference_source', source, project)])
                receipt['mapping'].append(dict(external_pair_id=row['pair_id'], pair_revision=row['pair_revision'], source_id=source_id, pair_id=pair['id'], render_id=render_id, group_id=pair['group_id']))
                receipt['revised_pairs' if prior else 'new_pairs'] += 1
            audit = dict(id=uid('AUD'), project=project, time=now(), action='import_clean_reference', detail=dict(receipt=receipt['id'], mapping=receipt['mapping']))
            self.s.put_many([*updates, ('reference_import', receipt, project), ('audit', audit, project)])
            return receipt

    def source(self, rv):
        ref = rv['info'].get('external_reference')
        return self.own(rv['project'], ref['source_id'], 'reference_source') if ref else None

    def conflicts(self, project):
        groups={g['id']:g for g in self.s.all('group',project)}
        def root(id):
            while groups[id].get('merged_into'):
                id=groups[id]['merged_into']
            return id
        family_groups={g['family']:root(g['id']) for g in groups.values()}
        result=[]
        for source in self.s.all('reference_source',project):
            row=source['metadata']
            for family in row['source']['related_family_ids']:
                if family in family_groups and family_groups[family]!=family_groups[row['source_family_id']]:
                    result.append(dict(source=source['id'],family=family,reason='Họ liên quan external cần rà/gom nhóm'))
        return result

    def check(self, rv, reviewed=True):
        source = self.source(rv)
        if source is None:
            return
        require(self.s.get(rv['project'], 'project')['phase'] == 'pilot', 'external source', 'Nguồn sạch external chỉ dùng pilot')
        require(source['fingerprint'] == rv['info']['external_reference']['fingerprint'] and source['render'] == rv['id'], 'external source', 'Fingerprint/render không khớp')
        if reviewed:
            error = source_review_error(rv, source)
            require(error is None, 'external source', error)
            read = lambda rel: self.s.path(rel).read_bytes()
            if self.s.fresh_validation:
                verify_exported_source(rv,source,read,{},self.s.file_digest)
                return
            bundle = self.checked_provenance(source)
            metadata = {k:v for k,v in source.items() if k!='assets'}
            self.service.cached_validation(('reference',rv['id']), [rv,metadata], rv['hashes'],
                lambda:verify_exported_source(rv,source,read,file_digest=self.s.file_digest,verified_bundle=bundle),
                cache=self.service.reference_cache)

    def checked_provenance(self, source):
        # Every source in an imported batch normally shares the same ZIP and asset map.
        key = (source['zip_path'],source['zip_sha256'])
        assets = source['assets']
        scoped = getattr(self.service.validation_local,'provenance',None)
        if scoped is not None and key in scoped and scoped[key][0] == assets:
            return scoped[key][1]

        def check():
            raw = self.s.path(key[0]).read_bytes()
            require(digest(raw)==key[1],'external ZIP','Hash sai')
            bundles = self.service.reference_bundles
            if key[1] not in bundles:
                bundles[key[1]] = Bundle(raw)
                while len(bundles)>2:
                    bundles.popitem(last=False)
            bundle = bundles[key[1]]
            verify_reference_assets(bundle,assets,self.s.file_digest)
            return bundle

        bundle = self.service.cached_validation(('bundle_provenance',*key), assets, [key[0],*assets.values()], check,
            cache=self.service.provenance_cache,copy=False)
        if scoped is not None:
            scoped[key] = (assets,bundle)
        return bundle


def native_info(bundle, row, source_id, fingerprint):
    context = row['context_type']
    scene = dict(width=1280, height=720, title=row['title'], lines=row['transcript_template'].splitlines(),
                 layout='slide' if context in ('math', 'prose_slide') else context, context_type=context,
                 source_content_id=row['source_content_id'], source_family_id=row['source_family_id'],
                 font=row['target_font']['font_id'], font_px=row['target_font']['font_px'],
                 targets=[row['variants'][v]['target_text'] for v in ('v0', 'v1')], edit_type=row['edit_type'],
                 target_ref=row['target_ref'], target_id=row['target_id'], layout_policy=row['layout_policy'],
                 layout_variant=row['layout_variant'], style_id=row['style_id'], template_id='external_clean_reference',
                 usage_role='external_reference', bank_version='not_applicable_external', plan_hash='not_applicable_external',
                 density='not_measured_external', target_subtype=TARGETS[row['target_ref']].get('subtype','unknown'))
    info = dict(width=1280, height=720, scene=scene, transcript=[text(bundle.read(row['variants'][v]['transcript_path']), v) for v in ('v0', 'v1')],
                roi_bbox=row['roi_bbox'], allowed_target_bbox=row['allowed_target_bbox'],
                ink_bboxes=[row['variants'][v]['target_ink_bbox'] for v in ('v0', 'v1')], common_runs=row['common_runs'],
                content_blocks=row['content_blocks'], renderer_version=bundle.header['renderer']['version'],
                renderer_provenance=bundle.header['renderer'], font_hash=bundle.fonts[row['target_font']['font_id']]['sha256'],
                delta_threshold=0, delta_dilation=0, mask_source='exact_clean_rgb_diff', stroke_size_px=None,
                external_reference=dict(kind=KIND, source_id=source_id, fingerprint=fingerprint, external_pair_id=row['pair_id'], pair_revision=row['pair_revision']))
    info.update({k: scene[k] for k in ('context_type','source_family_id','template_id','layout_policy','usage_role','style_id','bank_version','plan_hash','target_ref','target_id','target_subtype','layout_variant','density')})
    info.update(content_id=row['source_content_id'], content_revision=row['pair_revision'])
    return info


def verify_reference_assets(bundle, assets, file_digest):
    require(set(assets)==set(bundle.files),'external assets','Mapping nguồn thiếu hoặc dư tệp')
    for name,rel in assets.items():
        require(file_digest(rel)==digest(bundle.read(name)),name,'Tài sản provenance không khớp bundle')


def verify_exported_source(rv, source, read, cache=None, file_digest=None, *, verified_bundle=None):
    """Portable check against original ZIP, reviewed revision and exported native assets."""
    error = source_review_error(rv, source)
    require(error is None, 'external source review', error)
    bundle = verified_bundle
    if bundle is None:
        raw = read(source['zip_path'])
        require(digest(raw) == source['zip_sha256'], 'external ZIP', 'Hash sai')
        cache = cache if cache is not None else {}
        if source['zip_sha256'] not in cache:
            cache[source['zip_sha256']] = Bundle(raw)
        bundle = cache[source['zip_sha256']]
    row = next((r for r in bundle.rows if r['pair_id'] == source['external_pair_id'] and r['pair_revision'] == source['pair_revision']), None)
    require(row is not None and row == source['metadata'] and bundle.pair_fingerprint(row) == source['fingerprint'], 'external metadata', 'Không khớp nguồn gốc')
    review=rv.get('review') or {}
    require(rv['status']=='locked' and rv['label_version']==row['pair_revision']
            and review.get('render')==rv['id'] and review.get('scope')=='clean+transcript+roi+delta'
            and all(review.get(k) for k in ('reviewer','reason','time')),
            'external clean review','Thiếu review clean đúng revision')
    expected = native_info(bundle, row, source['id'], source['fingerprint'])
    require(rv['info'] == expected, 'external info', 'Metadata native đã đổi so với bundle')
    if verified_bundle is None:
        verify_reference_assets(bundle,source['assets'],file_digest or (lambda rel:digest(read(rel))))
    paths = [row['variants'][v]['clean_path'] for v in ('v0','v1')]+[row['roi_path'], row['delta_mask_path']]
    for name, rel in zip(paths, [*rv['clean'], rv['roi'], rv['delta']]):
        require((file_digest(rel) if file_digest else digest(read(rel))) == digest(bundle.read(name)), name, 'Byte nguồn export sai')
