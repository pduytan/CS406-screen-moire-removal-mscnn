"""Read-only local crop geometry and structured capture review."""
import math
import numpy as np

QC_CHOICES={
    'moire':('unknown','low','medium','high'),
    'target_affected':('unknown','no','yes'),
    'readability':('unknown','clear','uncertain','unreadable'),
    'confidence':('unknown','low','medium','high'),
    'target_alignment':('unknown','good','misaligned'),
    'control_alignment':('unknown','good','misaligned'),
    'blur':('unknown','none','slight','strong'),
}
ISSUES=('motion','focus','clipping','color','resize','distortion','source','other')


def observations(value):
    value={} if value is None else value
    if not isinstance(value,dict) or set(value)-set(QC_CHOICES)-{'issues'}:
        raise ValueError('Trường quan sát QC không hợp lệ')
    result={key:value.get(key,'unknown') for key in QC_CHOICES}
    if any(result[key] not in options for key,options in QC_CHOICES.items()):
        raise ValueError('Mức quan sát QC không hợp lệ')
    issues=value.get('issues',[])
    if not isinstance(issues,list) or any(issue not in ISSUES for issue in issues):
        raise ValueError('Nguyên nhân QC không hợp lệ')
    return dict(result,issues=list(dict.fromkeys(issues)))


def inverse_mapping(meta, geometry, source_size):
    if (meta.get('direction')!='camera_exif_oriented_to_plate'
            or meta.get('source_frame','camera_oriented_px')!='camera_oriented_px'
            or meta.get('homography_target_frame','plate_px')!='plate_px'
            or meta.get('source_size')!=list(source_size) or meta.get('geometry')!=geometry):
        raise ValueError('H không khớp frame nguồn hoặc hình học plate')
    try:
        h=np.asarray(meta.get('H'),dtype=np.float64)
        if h.shape!=(3,3) or not np.isfinite(h).all() or np.linalg.cond(h)>1e10:
            raise ValueError('H thiếu hoặc suy biến')
        inverse=np.linalg.inv(h)
    except (TypeError,np.linalg.LinAlgError) as exc:
        raise ValueError('H thiếu hoặc suy biến') from exc
    return inverse


def source_projection(bbox, inverse, crop, source_size):
    """Clean bbox edges projected to the oriented source before interpolation."""
    x0,y0,x1,y1=bbox
    ox,oy=crop[:2]
    corners=np.array([[x0+ox,y0+oy,1],[x1+ox,y0+oy,1],[x1+ox,y1+oy,1],[x0+ox,y1+oy,1]])
    transformed=corners@inverse.T
    denom=transformed[:,2]
    if not np.isfinite(transformed).all() or np.any(np.abs(denom)<=1e-12*np.max(np.abs(denom))) or np.any(denom*denom[0]<=0):
        raise ValueError('Vùng chiếu qua đường vô cực hoặc không hữu hạn')
    quad=transformed[:,:2]/denom[:,None]
    lo=quad.min(axis=0);hi=quad.max(axis=0)
    if not np.isfinite(quad).all():
        raise ValueError('Tọa độ vùng chiếu không hữu hạn')
    w,h=source_size
    projected=[math.floor(lo[0]),math.floor(lo[1]),math.ceil(hi[0]),math.ceil(hi[1])]
    clipped=[min(w,max(0,projected[0])),min(h,max(0,projected[1])),
             min(w,max(0,projected[2])),min(h,max(0,projected[3]))]
    edges=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1)
    if not np.isfinite(edges).all():
        raise ValueError('Kích thước footprint không hữu hạn')
    return dict(frame='camera_oriented_px',unit='px',method='inverse H after clean to plate offset; mean opposite edges',
                source_bbox=clipped if clipped[0]<clipped[2] and clipped[1]<clipped[3] else None,
                unclipped_bbox=projected,clipped=projected!=clipped,quad=quad.tolist(),
                footprint_px=[float((edges[0]+edges[2])/2),float((edges[1]+edges[3])/2)])


def regions(info):
    """Select target plus invariant ink near center and rim when present."""
    target=info['roi_bbox']
    w,h=info['width'],info['height']
    yield 'target',target
    candidates=[]
    for run in info.get('common_runs',[]):
        x,y,z,t=run['bbox']
        if z<=x or t<=y:
            continue
        # Sample up to 140px of each common run nearest the frame center.
        cx=max(x,min(z-1,w//2))
        left=max(x,cx-70)
        box=[max(0,left-6),max(0,y-6),min(w,left+152,z+6),min(h,t+6)]
        if box[2]<=target[0] or box[0]>=target[2] or box[3]<=target[1] or box[1]>=target[3]:
            candidates.append(box)
    if not candidates:
        return
    center=min(candidates,key=lambda b:((b[0]+b[2]-w)/w)**2+((b[1]+b[3]-h)/h)**2)
    yield 'center_control',center
    others=[b for b in candidates if b!=center]
    if others:
        edge=min(others,key=lambda b:min(b[0]/w,b[1]/h,(w-b[2])/w,(h-b[3])/h))
        yield 'edge_control',edge


def local_geometry(info, variant, meta, geometry, size, valid):
    inverse=inverse_mapping(meta,geometry,size)
    result=[]
    for name,bbox in regions(info):
        x,y,z,t=bbox
        v=np.asarray(valid.crop(bbox))
        result.append(dict(name=name,clean_bbox=bbox,clean_size=[z-x,t-y],valid_fraction=float(np.mean(v==255)),
                           projection=source_projection(bbox,inverse,geometry['crop'],size)))
    ink=info.get('ink_bboxes')
    bbox=ink[variant] if ink else info.get('glyph_bboxes',[None,None])[variant]
    footprint=source_projection(bbox,inverse,geometry['crop'],size) if bbox else None
    if footprint:
        footprint.update(bbox_source='target_ink' if ink else 'legacy_target_glyph_bbox',clean_bbox=bbox)
    return dict(regions=result,footprint=footprint,stroke_size_px=None)
