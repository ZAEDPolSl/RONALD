import numpy as np
import pytest
import SimpleITK as sitk
from ronald.training.repair_annotations import linked_targets, restore_labels, sparse_save, crop_reference


def annotation(x,y,z):
    return dict(X_world=str(x),Y_world=str(y),Z_world=str(z),Class_group='fibrosis')


def test_original_roi_cannot_be_global_or_far_from_point():
    a=np.zeros((8,8,8),np.uint8);a[4,4,4]=1
    im=sitk.GetImageFromArray(a)
    mask,records,report=linked_targets(im,[annotation(4,4,4)],'Moltest 1')
    assert report['selected_voxels']==1 and records[0]['category']=='fibrosis'
    mask,records,_=linked_targets(im,[annotation(0,0,0)],'Moltest 1')
    assert records[0]['status']=='unmatched'
    a=np.zeros((60,8,8),np.uint8);a[:,4,4]=1
    mask,records,_=linked_targets(sitk.GetImageFromArray(a),[annotation(4,4,4)],'Moltest 1')
    assert records[0]['status']=='extent_requires_review'


def test_restore_foreground_hidden_by_old_wrong_nodule_mask():
    air=np.array([1,0,1,0,0],bool);vessel=np.array([0,1,1,0,0],bool)
    old_n=np.array([1,1,1,0,0],bool)
    old=np.zeros(5,np.uint8);new=np.array([0,0,0,1,0],bool)
    result=restore_labels(old,old_n,new,air,vessel)
    np.testing.assert_array_equal(result,[1,2,255,0,0])
    wrong=old.copy();wrong[4]=2
    with pytest.raises(ValueError,match='differ outside'):
        restore_labels(wrong,old_n,new,air,vessel)


def test_sparse_file_is_standard_npy(tmp_path):
    a=np.zeros((20,30,40),np.uint8);a[2,3,4]=255
    sparse_save(tmp_path/'a.npy',a)
    np.testing.assert_array_equal(np.load(tmp_path/'a.npy'),a)


def test_crop_reference_physical_origin():
    ref=crop_reference(dict(crop_start_zyx=[3,4,5],crop_stop_zyx=[7,9,11],
                           spacing_xyz=[.8,.8,1],origin_xyz=[10,20,30],
                           direction=[1,0,0,0,1,0,0,0,1]))
    assert ref.GetSize()==(6,5,4)
    np.testing.assert_allclose(ref.GetOrigin(),[14,23.2,33])


def test_annotation_initialization_preserves_split_identity(tmp_path):
    import json,hashlib
    from ronald.training.train import validate_annotation_initialization
    case=dict(case_id='c',patient_id='p',image_sha256='voxels',dataset='Moltest 1')
    old=dict(preprocessing={'spacing':[.8,.8,.8]},splits={'training':[case],'validation':[],'test':[]})
    source=tmp_path/'source.json';source.write_text(json.dumps(old))
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    new=dict(old,annotation_revision=dict(source_manifest=str(source),source_manifest_sha256=digest))
    target=tmp_path/'manifest.json';target.write_text(json.dumps(new))
    (tmp_path/'verification.json').write_text(json.dumps(dict(status='passed',manifest_sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
    validate_annotation_initialization(new,target,dict(manifest_sha256=digest))
    changed=json.loads(json.dumps(new));changed['splits']['training'][0]['patient_id']='other'
    with pytest.raises(ValueError,match='split identities'):
        validate_annotation_initialization(changed,target,dict(manifest_sha256=digest))


def test_only_seed_associated_component_survives():
    a=np.zeros((20,20,20),np.uint8);a[2:4,2:4,2:4]=1;a[15:17,15:17,15:17]=1
    selected,records,report=linked_targets(sitk.GetImageFromArray(a),[annotation(2,2,2)],'Moltest 1')
    assert sitk.GetArrayFromImage(selected).sum()==8
    assert report['source_components']==2 and report['selected_components']==1
    a=np.zeros((8,8,8),np.uint8);a[4,4,2]=1;a[4,4,6]=1
    mask,records,_=linked_targets(sitk.GetImageFromArray(a),[annotation(4,4,4)],'Moltest 1')
    assert records[0]['status']=='ambiguous'


def test_duke_all_labels_in_physical_space():
    a=np.zeros((10,10,10),np.uint8);a[4,4,4]=1
    im=sitk.GetImageFromArray(a);im.SetOrigin((-100,-100,-100));im.SetSpacing((2,2,2))
    row=dict(coordX='-92',coordY='-92',coordZ='-92',Malignant_lbl='0',nodule_id='benign')
    _,records,report=linked_targets(im,[row],'DUKE')
    assert records[0]['status']=='accepted' and records[0]['malignant_label']=='0'
    assert report['selected_voxels']==1


def test_repair_resume_preserves_ct_and_restores_old_wrong_targets(tmp_path):
    import json,csv
    from argparse import Namespace
    from ronald.training.repair_annotations import repair,sha
    root=tmp_path/'cache';root.mkdir();cases=[]
    for i,ds in enumerate(['Moltest 1','DUKE']):
        folder=root/f'case{i}';folder.mkdir();native=tmp_path/f'patient{i}';native.mkdir()
        a=np.zeros((12,12,12),np.uint8);a[8,8,8]=1
        v=np.zeros_like(a);v[4,4,4]=1
        roi=v.copy();roi[0,0,0]=1  # unrelated component must not enter the target
        paths={}
        for name,arr in [('ct',a),('airways_final',a),('vessels_final',v),('region_grow_roi',roi)]:
            p=native/(name+'.nrrd');sitk.WriteImage(sitk.GetImageFromArray(arr),str(p));paths[name]=str(p)
        old=np.zeros_like(a);old[8,8,8]=1
        labels=np.zeros_like(a);labels[4,4,4]=2 # old false target erased airway at8
        for name,arr in [('image',np.zeros(a.shape,np.float16)),('label',labels),('nodules',old)]:np.save(folder/(name+'.npy'),arr)
        geometry=dict(crop_start_zyx=[0,0,0],crop_stop_zyx=[12,12,12],spacing_xyz=[1,1,1],origin_xyz=[0,0,0],direction=[1,0,0,0,1,0,0,0,1])
        (folder/'geometry.json').write_text(json.dumps(geometry))
        (folder/'complete.json').write_text(json.dumps(dict(case={'image':paths['ct']},sources={p:{} for p in paths.values()})))
        cases.append(dict(case_id=f'case{i}',cache=f'case{i}',patient_id=f'p{i}',image_sha256=f'hash{i}',dataset=ds,has_nodules=True))
    manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(preprocessing={},splits={'training':[cases[0]],'validation':[cases[1]],'test':[]})))
    mol=tmp_path/'mol.csv';mol.write_text('Patient,X_world,Y_world,Z_world,Class_group\npatient0,4,4,4,fibrosis\n')
    duke=tmp_path/'duke.csv';duke.write_text('patient-id,coordX,coordY,coordZ,Malignant_lbl,nodule_id\npatient1,4,4,4,0,n0\n')
    old_hashes={str(p):sha(p) for p in root.glob('*/*.npy')}
    args=Namespace(manifest=manifest,output=tmp_path/'repaired',moltest_annotations=mol,duke_annotations=duke,resume=False,workers=2)
    repair(args)
    for c in cases:
        folder=args.output/c['case_id'];labels=np.load(folder/'label.npy');n=np.load(folder/'nodules.npy')
        assert labels[8,8,8]==1 and labels[4,4,4]==0 and n.sum()==1
        import os
        assert os.path.samefile(folder/'image.npy',root/c['cache']/'image.npy')
    assert all(sha(p)==digest for p,digest in old_hashes.items())
    args.resume=True;repair(args)
    verification=json.loads((args.output/'verification.json').read_text())
    assert verification['status']=='passed' and verification['annotations']==2
