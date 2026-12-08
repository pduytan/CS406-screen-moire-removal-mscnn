"""One common scene, fixed target slots, exact pixel delta and checked glyphs."""
import random
import unicodedata
import json
import jsonschema
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from .store import digest

BASE = Path(__file__).resolve().parents[1]
FONTS = {'sans': 'DejaVuSans.ttf', 'mono': 'NotoSansMono.ttf'}
KINDS = {'vi_tone': ('ma', 'má'), 'decimal': ('3.5', '35'), 'compare': ('<', '≤'), 'operator': ('-', '=')}
RENDERER = 'cs406-pillow-v1.0'
SCENE_SCHEMA=json.loads((BASE/'configs/scene.schema.json').read_text('utf-8'))


def font(key, size):
    if key not in FONTS:
        raise ValueError('Font không được hỗ trợ')
    return ImageFont.truetype(str(BASE / 'assets/fonts' / FONTS[key]), size)


def legacy_default_scene(index, seed, phase='pilot'):
    rng = random.Random(seed * 100003 + index)
    kind = list(KINDS)[index % 4]
    contexts = ['Theo dõi chất lượng tín hiệu', 'Kiểm tra điều kiện xử lý', 'Bảng kết quả quan sát', 'Ghi chú thực hành dữ liệu', 'Đo và đối chiếu mẫu ảnh', 'Phân tích vùng quan tâm']
    return dict(width=1280, height=720, font=['sans', 'mono'][(index // 4) % 2], font_px=[32, 40, 48][(index // 8) % 3],
                edit_type=kind, targets=list(KINDS[kind]), x=rng.randint(360, 750), y=rng.randint(300, 470),
                layout=['slide', 'table', 'code'][(index // 4) % 3], seed=seed,
                title=contexts[index % len(contexts)],
                lines=[f'Phiên bản nội dung {phase} • mẫu {index + 1:03d}', f'Giá trị tham chiếu: {rng.randrange(100, 999)} / {rng.randrange(100, 999)}', 'Quan sát nét chữ, dấu và cấu trúc ảnh.'],
                source_content_id=f'{phase}:{seed}:{index}', source_family_id=f'{phase}:{seed}:{index}')


def _render_legacy(scene):
    try:
        jsonschema.validate(scene,SCENE_SCHEMA)
    except jsonschema.ValidationError as exc:
        raise ValueError('Scene không đúng schema: '+exc.message) from exc
    s = dict(scene)
    s['title']=unicodedata.normalize('NFC',s['title'])
    s['lines']=[unicodedata.normalize('NFC',line) for line in s['lines']]
    w, h = int(s['width']), int(s['height'])
    px = int(s['font_px'])
    if not (640 <= w <= 3840 and 480 <= h <= 2160 and 18 <= px <= 100):
        raise ValueError('Canvas 640–3840 × 480–2160; font 18–100 px')
    if s['edit_type'] not in KINDS or len(s['targets']) != 2:
        raise ValueError('Cần một loại mục tiêu và đúng hai biến thể')
    targets = [unicodedata.normalize('NFC', str(t)) for t in s['targets']]
    if targets[0] == targets[1] or any(not t or len(t) > 24 for t in targets):
        raise ValueError('Hai mục tiêu phải khác nhau, dài 1–24 ký tự')
    s['targets'] = targets
    fp = BASE / 'assets/fonts' / FONTS[s['font']]
    with TTFont(fp) as tt:
        cmap = tt.getBestCmap()
    text = ''.join(targets) + s['title'] + ''.join(s['lines']) + 'CS406 DỮ LIỆU CẶP'
    missing = sorted(set(c for c in text if not c.isspace() and ord(c) not in cmap))
    if missing:
        raise ValueError('Font thiếu glyph: ' + ''.join(missing))
    f = font(s['font'], px)
    base = Image.new('RGB', (w, h), '#f8fafc')
    draw = ImageDraw.Draw(base)
    draw.rectangle((0, 0, w, 18), fill='#0f766e')
    draw.text((60, 54), 'CS406 / DỮ LIỆU CẶP', font=font('sans', 21), fill='#0f766e')
    if draw.textbbox((60,100),s['title'],font=font(s['font'],30))[2]>w-40:
        raise ValueError('Tiêu đề tràn canvas')
    draw.text((60, 100), s['title'], font=font(s['font'], 30), fill='#172c42')
    lines = [unicodedata.normalize('NFC', line) for line in s['lines']]
    for i, line in enumerate(lines):
        if 180+i*42+30>=h-20:
            raise ValueError('Nội dung nền tràn chiều cao canvas')
        if draw.textbbox((60, 180+i*42), line, font=font(s['font'], 23))[2] >= w - 40:
            raise ValueError('Nội dung nền tràn canvas')
        draw.text((60, 180+i*42), line, font=font(s['font'], 23), fill='#475569')
    if s['layout'] == 'table':
        for yy in range(290, h-70, 65):
            draw.line((60, yy, w-60, yy), fill='#cbd5e1')
        draw.line((w//2, 290, w//2, h-70), fill='#cbd5e1')
    elif s['layout'] == 'code':
        draw.rounded_rectangle((60, 285, w-60, h-60), radius=12, fill='#e8eef4')
    x, y = int(s['x']), int(s['y'])
    slots = []
    boxes = []
    images = []
    for target in targets:
        im = base.copy()
        d = ImageDraw.Draw(im)
        glyphs = list(target)
        if s['edit_type'] == 'decimal':
            if len(targets[0]) != len(targets[1])+1 or targets[0].replace('.', '', 1) != targets[1]:
                raise ValueError('Cặp decimal phải chỉ bỏ một dấu chấm, ví dụ 3.5 / 35')
            glyphs = list(targets[0]) if target == targets[0] else [c if c != '.' else '' for c in targets[0]]
        advance = int(max(f.getlength(c) for c in ''.join(targets)) + 8)
        variant_slots = []
        b = []
        # A Vietnamese grapheme is rendered as a complete NFC string, never separate marks.
        if s['edit_type'] != 'decimal':
            glyphs = [target]
        for i, glyph in enumerate(glyphs):
            xx = x + i*advance
            variant_slots.append({'text': glyph, 'x': xx, 'baseline_y': y})
            if glyph:
                bb = d.textbbox((xx, y), glyph, font=f, anchor='ls')
                b.append(bb)
                d.text((xx, y), glyph, font=f, anchor='ls', fill='#132b40')
        bbox = [min(z[0] for z in b), min(z[1] for z in b), max(z[2] for z in b), max(z[3] for z in b)]
        boxes.append(bbox)
        images.append(im)
        slots.append(variant_slots)
    margin = int(s.get('roi_margin', 10))
    if not 2 <= margin <= 64:
        raise ValueError('Lề ROI phải từ 2 đến 64 px')
    roi_box = [min(b[0] for b in boxes)-margin, min(b[1] for b in boxes)-margin,
               max(b[2] for b in boxes)+margin, max(b[3] for b in boxes)+margin]
    x0, y0, x1, y1 = roi_box
    if x0 < 20 or y0 < 20 or x1 > w-20 or y1 > h-20:
        raise ValueError('Glyph/ROI quá sát biên hoặc bị cắt')
    a, b = map(np.asarray, images)
    diff = np.max(np.abs(a.astype(np.int16)-b.astype(np.int16)), axis=2) > 0
    roi = np.zeros((h,w), np.uint8)
    roi[y0:y1,x0:x1] = 255
    if not diff.any() or diff[roi == 0].any():
        raise ValueError('Mask rỗng hoặc khác biệt ngoài ô mục tiêu')
    dilation = int(s.get('delta_dilation', 1))
    if not 0 <= dilation <= 8:
        raise ValueError('Lề M từ 0 đến 8 px')
    delta = diff.astype(np.uint8)*255
    if dilation:
        delta = cv2.dilate(delta, np.ones((2*dilation+1,)*2,np.uint8))
    if np.any((delta > 0) & (roi == 0)):
        raise ValueError('M không nằm trọn trong ROI; tăng lề ROI')
    info = dict(scene=s, slots=slots, glyph_bboxes=boxes, roi_bbox=roi_box, font_hash=digest(fp.read_bytes()),
                renderer_version=RENDERER, scene_hash=digest(s), width=w,height=h,
                transcript=['\n'.join([s['title'], *lines, t]) for t in targets])
    return images, Image.fromarray(roi), Image.fromarray(delta), info


def semantics(info):
    """Read-only fallback: never migrate/relabel stored legacy scenes implicitly."""
    scene = info['scene']
    snapshot=scene.get('content_snapshot',{})
    return {key: info.get(key, scene.get(key, fallback)) for key, fallback in {
        'context_type': 'isolated_legacy', 'template_id': 'legacy_'+scene['layout'],
        'layout_policy': 'legacy_glyph_locked', 'usage_role': 'legacy_unclassified',
        'target_id': 'target', 'source_family_id': scene['source_family_id'],
        'style_id':'legacy_unclassified','bank_version':'legacy_unclassified',
        'content_id':snapshot.get('id','legacy_unclassified'),
        'content_revision':snapshot.get('revision',0),'plan_hash':'legacy_unclassified',
        'target_ref':snapshot.get('draft',{}).get('target_ref','legacy_unclassified'),
        'target_subtype':'unknown','layout_variant':'standard','density':'unknown',
    }.items()}


def default_scene(index, seed, phase='pilot', context_type='all', layout_policy='token_box_natural'):
    from .context import bank_scene
    return bank_scene(index, seed, phase, context_type, layout_policy)


def render(scene):
    if 'context_type' not in scene and 'layout_policy' not in scene:
        images, r, m, info = _render_legacy(scene)
        info.update(semantics(info))
        return images, r, m, info
    from .context import render_context
    return render_context(scene)
