"""Version Moltest/DUKE annotation targets without rebuilding or modifying the CT cache.

Uses point-associated components from region_grow_roi for every annotation. No whole-lung
MiMSeg/region_grow foreground is accepted as an annotation target.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from tqdm import tqdm

LOG = logging.getLogger(__name__)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)


def sparse_save(path, array):
    """Standard .npy with filesystem holes for all-zero blocks."""
    array = np.ascontiguousarray(array)
    with open(path, 'wb') as f:
        np.lib.format.write_array_header_1_0(f, np.lib.format.header_data_from_array_1_0(array))
        data = memoryview(array).cast('B')
        for start in range(0, len(data), 65536):
            block = data[start:start + 65536]
            if np.frombuffer(block, dtype=np.uint8).any():
                f.write(block)
            else:
                f.seek(len(block), 1)
        f.truncate()
        f.flush()
        os.fsync(f.fileno())
    loaded = np.load(path, mmap_mode='r')
    if not np.array_equal(loaded, array):
        raise ValueError(f'Write verification failed: {path}')


def crop_reference(geometry):
    start = np.array(geometry['crop_start_zyx'][::-1])
    stop = np.array(geometry['crop_stop_zyx'][::-1])
    ref = sitk.Image([int(v) for v in stop-start], sitk.sitkUInt8)
    ref.SetSpacing(geometry['spacing_xyz'])
    ref.SetDirection(geometry['direction'])
    origin = np.array(geometry['origin_xyz']) + np.array(geometry['direction']).reshape(3, 3) @ (start * ref.GetSpacing())
    ref.SetOrigin(origin.tolist())
    return ref


def linked_targets(image, annotations, dataset, crop=None):
    """Keep only ROI components linked to supplied points, in physical space.

    All annotation categories are retained. No MiMSeg/global-region fallback.
    A nearest component within 3 mm accommodates seed rounding, but ambiguous
    links and excessive extents are recorded for review, never guessed.
    """
    array = sitk.GetArrayFromImage(image)
    if not np.isin(array, [0, 1, 255]).all():
        raise ValueError('region_grow_roi must be binary')
    components, count = ndimage.label(array > 0, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(components.ravel())
    boxes = ndimage.find_objects(components)
    spacing = np.array(image.GetSpacing()[::-1])
    radius = np.ceil(3 / spacing).astype(int)
    records, selected = [], set()
    for number, row in enumerate(annotations):
        keys = ['coord'+k for k in 'XYZ'] if dataset == 'DUKE' else [k+'_world' for k in 'XYZ']
        point = tuple(float(row[k]) for k in keys)
        if not np.isfinite(point).all():
            raise ValueError('Nonfinite annotation coordinates')
        index = image.TransformPhysicalPointToIndex(point)
        zyx = np.array(index[::-1])
        rec = dict(annotation_id=row.get('nodule_id',row.get('Unnamed: 0',str(number))),
                   category=row.get('Class_group','nodule'), point_lps=list(point), index_xyz=list(index),
                   malignant_label=row.get('Malignant_lbl'), status='unmatched')
        records.append(rec)
        if crop is not None:
            crop_index=crop.TransformPhysicalPointToIndex(point)
            if any(i<0 or i>=n for i,n in zip(crop_index,crop.GetSize())):
                rec['status']='point_outside_crop';continue
        if (zyx < 0).any() or (zyx >= array.shape).any():
            rec['status']='out_of_bounds'; continue
        lo=np.maximum(0,zyx-radius);hi=np.minimum(array.shape,zyx+radius+1)
        sl=tuple(slice(int(l),int(h)) for l,h in zip(lo,hi))
        candidates=np.argwhere(components[sl]>0)+lo
        if not len(candidates):continue
        distances=np.linalg.norm((candidates-zyx)*spacing,axis=1)
        if distances.min()>3:continue
        nearest=candidates[np.isclose(distances,distances.min(),atol=1e-8)]
        ids=np.unique(components[tuple(nearest.T)])
        if len(ids)!=1:
            rec['status']='ambiguous';continue
        component=int(ids[0]);box=boxes[component-1]
        extent=np.array([b.stop-b.start for b in box])*spacing
        rec.update(component=component,native_voxels=int(sizes[component]),nearest_mm=float(distances.min()),extent_mm=extent.tolist())
        if extent.max()>50:
            rec['status']='extent_requires_review';continue
        rec['status']='accepted';selected.add(component)
    mask=np.isin(components,list(selected))
    result=sitk.GetImageFromArray(mask.astype(np.uint8));result.CopyInformation(image)
    return result, records, dict(source_components=int(count),selected_components=len(selected),
                                source_voxels=int((array>0).sum()),selected_voxels=int(mask.sum()))


def restore_labels(old_label, old_nodules, new_nodules, air, vessel):
    labels = np.zeros(old_label.shape, dtype=np.uint8)
    labels[air] = 1
    labels[vessel] = 2
    labels[air & vessel] = 255
    if not np.array_equal(labels[~old_nodules], old_label[~old_nodules]):
        raise ValueError('Source airway/vessel masks differ outside old annotation targets')
    labels[new_nodules] = 0
    return labels


def repair(args):
    source = Path(args.manifest).resolve(); out = Path(args.output).resolve()
    if out == source.parent:
        raise ValueError('Use a new output directory; original cache is immutable')
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (out / '.repair.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return repair_locked(args, source, out)


def repair_locked(args, source, out):
    manifest = json.loads(source.read_text())
    from .prepare import validate_splits
    validate_splits(manifest['splits'])
    contract = dict(source_manifest_sha256=sha(source),
                    annotations_sha256={'Moltest 1':sha(args.moltest_annotations),'DUKE':sha(args.duke_annotations)},
                    algorithm='point_linked_region_grow_roi_v1', classes='ALL',
                    max_distance_mm=3., max_extent_mm=50., fusion=False)
    contract_path = out / 'repair-contract.json'
    if contract_path.exists():
        if not args.resume or json.loads(contract_path.read_text()) != contract:
            raise ValueError('Existing repair requires --resume with identical inputs')
    else:
        write_json(contract_path, contract)
    by_patient = {}
    for dataset, path in [('Moltest 1',args.moltest_annotations),('DUKE',args.duke_annotations)]:
        with open(path) as f:
            for row in csv.DictReader(f):
                patient=row['patient-id'] if dataset=='DUKE' else row['Patient']
                by_patient.setdefault((dataset,patient),[]).append(row)
    audits = []
    cases = [c for ss in manifest['splits'].values() for c in ss]
    def process_case(case):
        src = source.parent / case['cache']; dest = out / case['case_id']
        if case['dataset'] not in ('Moltest 1','DUKE'):
            if not dest.exists():
                dest.symlink_to(src, target_is_directory=True)
            if dest.resolve() != src.resolve():
                raise ValueError('Unexpected unchanged-case link')
            case['cache'] = case['case_id']
            return None
        done = dest / 'annotation-repair.json'
        if done.exists():
            audit = json.loads(done.read_text())
            if audit['contract'] != contract:
                raise ValueError('Case repair contract changed')
            for name, digest in audit['sha256'].items():
                if sha(dest / name) != digest:
                    raise ValueError(f'{case["case_id"]}: corrected file checksum mismatch: {name}')
            case.update(audit['case_updates']); return audit
        if shutil.disk_usage(out).free < 15 * 1024**3:
            raise OSError('Less than 15 GiB free; preserving space and stopping')
        LOG.info('Repairing %s', case['case_id'])
        original = json.loads((src / 'complete.json').read_text())
        geometry = json.loads((src / 'geometry.json').read_text()); ref = crop_reference(geometry)
        old = np.load(src / 'nodules.npy', mmap_mode='r').astype(bool)
        old_label = np.load(src / 'label.npy', mmap_mode='r')
        mask_folder=Path(next(p for p in original['sources'] if p.endswith('/airways_final.nrrd'))).parent
        patient=mask_folder.name
        selected=by_patient.get((case['dataset'],patient),[])
        roi_path=mask_folder/'region_grow_roi.nrrd'
        nodules=np.zeros(old.shape,dtype=bool);records=[];detail={}
        if selected and roi_path.is_file():
            im=sitk.ReadImage(str(roi_path))
            reader=sitk.ImageFileReader();reader.SetFileName(original['case']['image']);reader.ReadImageInformation()
            if im.GetSize()!=reader.GetSize() or any(not np.allclose(getattr(im,k)(),getattr(reader,k)(),atol=1e-5,rtol=0) for k in ('GetOrigin','GetSpacing','GetDirection')):
                raise ValueError(f'{case["case_id"]}: ROI/native CT geometry mismatch')
            mask,records,detail=linked_targets(im,selected,case['dataset'],crop=ref)
            nodules=sitk.GetArrayFromImage(sitk.Resample(mask,ref,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8))>0
            detail['source_sha256']=sha(roi_path)
        elif selected:
            records=[dict(annotation_id=r.get('nodule_id',r.get('Unnamed: 0',str(i))),
                          category=r.get('Class_group','nodule'),status='missing_roi') for i,r in enumerate(selected)]
            LOG.warning('%s: region_grow_roi unavailable for %d annotations',case['case_id'],len(selected))
        if old.any():
            masks = []
            for name in ('airways_final.nrrd', 'vessels_final.nrrd'):
                p = next(p for p in original['sources'] if p.endswith('/'+name))
                im = sitk.ReadImage(p)
                masks.append(sitk.GetArrayFromImage(sitk.Resample(im > 0, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0)
            labels = restore_labels(old_label, old, nodules, *masks)
        else:
            labels = np.array(old_label); labels[nodules] = 0
        stage = out / ('.'+case['case_id']+'.staging'); stage.mkdir(exist_ok=True)
        for name in ('image.npy', 'geometry.json'):
            if not (stage/name).exists():
                os.link(src/name, stage/name)
        for name, array, unchanged in [('label.npy',labels,np.array_equal(labels,old_label)),('nodules.npy',nodules.astype(np.uint8),np.array_equal(nodules,old))]:
            if (stage/name).exists():
                (stage/name).unlink()  # only this repair's unfinished staging output
            if unchanged:
                os.link(src/name,stage/name)
            else:
                sparse_save(stage/name,array)
        rng = np.random.default_rng(42); pools = {}
        for name, mask in [('airway',labels==1),('vessel',labels==2),('nodule',nodules)]:
            indices = np.flatnonzero(mask)
            if len(indices)>100000:indices=rng.choice(indices,100000,replace=False)
            pools[name] = indices
        np.savez(stage/'indices.npz', **pools)
        if not os.path.samefile(stage/'image.npy',src/'image.npy') or labels.shape!=old_label.shape or not np.isin(labels,[0,1,2,255]).all() or np.any(labels[nodules]!=0):
            raise ValueError('Corrected cache invariant failed')
        with np.load(stage/'indices.npz') as checked:
            for key, expected in pools.items():
                if not np.array_equal(checked[key],expected):
                    raise ValueError('Sampling pool write verification failed')
        updates = dict(cache=case['case_id'], has_nodules=bool(nodules.any()),
                       nodule_source='point_linked_region_grow_roi_all_annotations' if nodules.any() else 'unavailable')
        audit = dict(case_id=case['case_id'], contract=contract, case_updates=updates, annotations=records, mask_audit=detail, dataset=case['dataset'],
                     old_voxels=int(old.sum()), new_voxels=int(nodules.sum()),
                     labels_changed=int((labels!=old_label).sum()),
                     sha256={n:sha(stage/n) for n in ('label.npy','nodules.npy','indices.npz')})
        write_json(stage/'annotation-repair.json',audit)
        os.replace(stage,dest)
        case.update(updates)
        return audit
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(process_case,case) for case in cases]
        try:
            for future in tqdm(as_completed(futures),total=len(cases),desc='Repair annotation targets',unit='scan'):
                audit=future.result()
                if audit is not None:
                    audits.append(audit)
                    write_json(out/'repair-progress.json',dict(completed=len(audits),total=sum(c['dataset'] in ('Moltest 1','DUKE') for c in cases)))
        except BaseException:
            for future in futures:future.cancel()
            raise
    audits.sort(key=lambda a:a['case_id'])
    manifest['annotation_revision'] = dict(contract, source_manifest=str(source), case_identity_unchanged=True)
    validate_splits(manifest['splits'])
    write_json(out/'repair-audit.json',audits)
    write_json(out/'manifest.json',manifest)
    from collections import Counter
    by_dataset={ds:dict(Counter(r['status'] for a in audits if a['dataset']==ds for r in a['annotations'])) for ds in ('Moltest 1','DUKE')}
    write_json(out/'verification.json',dict(status='passed',by_dataset=by_dataset,manifest_sha256=sha(out/'manifest.json'),
                corrected_cases=len(audits),annotations=sum(sum(r['status']=='accepted' for r in a['annotations']) for a in audits),
                missing_annotations=sum(sum(r['status']=='missing_roi' for r in a['annotations']) for a in audits),
                unresolved_annotations=sum(sum(r['status']!='accepted' for r in a['annotations']) for a in audits),
                old_voxels=sum(a['old_voxels'] for a in audits),new_voxels=sum(a['new_voxels'] for a in audits)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--moltest-annotations',required=True);p.add_argument('--duke-annotations',required=True)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();logging.basicConfig(level=logging.INFO)
    if not 1<=args.workers<=4:p.error('--workers must be between 1 and 4')
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    repair(args)

if __name__=='__main__':main()
