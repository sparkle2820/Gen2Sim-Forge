"""Stored pre-action policy queries -> padded action chunks with causal masks."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np

from .engine import WorkflowError, member, read_json, sha256, write_json


class ActionChunkReader:
    """Torch-compatible map-style reader; scene labels load only when requested."""
    def __init__(self,root: str | Path,*,include_scene_labels: bool=False):
        self.root=Path(root);self.report=read_json(self.root/'dataset.json')
        if self.report.get('schema')!='gen2sim_action_chunk_dataset_v1':raise WorkflowError('Expected an action-chunk dataset')
        self.samples=json.loads((self.root/'samples.json').read_text())
        with np.load(self.root/'action-chunks.npz',allow_pickle=False)as z:self.arrays={k:z[k].copy()for k in z.files}
        n=len(self.samples)
        if (self.arrays['proprio'].shape!=(n,8) or self.arrays['actions'].shape!=(n,8,7)
                or self.arrays['valid_action_mask'].shape!=(n,8)):
            raise WorkflowError('Action-chunk array dimensions differ from the sample index')
        self.include_scene_labels=include_scene_labels;self.packs={};self.packets={};self.checked_label_files=set()

    def __len__(self) -> int:return len(self.samples)

    def __getitem__(self,index: int) -> dict:
        row=self.samples[index]
        if not row.get('query_rgb_file'):raise WorkflowError('Sample has no materialized query RGB')
        reference=Path(row['query_rgb_file'])
        path=reference if reference.is_absolute()else member(self.root,row['query_rgb_file'])
        key=str(path)
        if key not in self.packs:
            with np.load(path,allow_pickle=False)as z:self.packs[key]={k:z[k].copy()for k in ('main','wrist','proprio','controls')}
        rgb=self.packs[key];i=row['query_rgb_index']
        if int(rgb['controls'][i])!=row['query_control']:raise WorkflowError('RGB query control differs from its action window')
        if not np.array_equal(rgb['proprio'][i],self.arrays['proprio'][index]):raise WorkflowError('RGB query proprio differs from its action window')
        result={'main_images':rgb['main'][i].copy(),'wrist_images':rgb['wrist'][i].copy(),
            'states':self.arrays['proprio'][index].copy(),'actions':self.arrays['actions'][index].copy(),
            'valid_action_mask':self.arrays['valid_action_mask'][index].copy(),
            'sample_index':index,'query_control':row['query_control'],'task_language':row['task_language'],
            'training_eligible':bool(row['split']=='train'and row.get('training_eligible',True))}
        for camera,name in [('main','main_images'),('wrist','wrist_images')]:
            image=result[name]
            if image.shape!=(256,256,3)or image.dtype!=np.uint8:raise WorkflowError('Expected256px uint8 policy raw RGB')
            if hashlib.sha256(image.tobytes()).hexdigest()!=row[camera+'_sha256']:raise WorkflowError('Query RGB pixel identity differs')
        if self.include_scene_labels:result['scene_labels']=self._labels(row)
        return result

    def _labels(self,row: dict) -> dict:
        # Missing labels are ignored, rather than being labelled as empty background.
        labels={'available':np.zeros(2,bool),'instance_map':np.full((2,256,256),-1,np.int16),
            'semantic_map':np.full((2,256,256),-1,np.int16),'target_mask':np.zeros((2,256,256),bool),
            'depth_m':np.zeros((2,256,256),np.float32),'depth_valid':np.zeros((2,256,256),bool),
            'bbox_xyxy_visible':np.full((2,4),-1,np.int32),'K_policy_raw':np.zeros((2,3,3),np.float64),
            'T_camera_opengl_asset':np.zeros((2,4,4),np.float64),'uniform_asset_scale':np.zeros(2,np.float64),
            'depth_kind':np.zeros(2,np.int8)}
        F=np.array([[1.,0,0],[0,-1.,256.],[0,0,1.]])
        for i,camera in enumerate(('main','wrist')):
            binding=row.get('scene_annotations',{}).get(camera)
            if binding is None:continue
            path=member(self.root,binding['packet']);key=str(path)
            if key not in self.packets:
                document=read_json(path);self.packets[key]={'document':document,'frames':{f['id']:f for f in document['frames']}}
            packet=self.packets[key];frame=packet['frames'][binding['frame']]
            if frame['control']!=row['query_control']or frame['policy_raw_rgb_sha256']!=row[camera+'_sha256']:
                raise WorkflowError('Scene label binding differs from the exact action query')
            source=member(path.parent,frame['labels'])
            if str(source)not in self.checked_label_files:
                identity=packet['document']['files'][frame['labels']]
                if source.stat().st_size!=identity['bytes']or sha256(source)!=identity['sha256']:
                    raise WorkflowError('Scene label file identity differs')
                self.checked_label_files.add(str(source))
            with np.load(source,allow_pickle=False)as z:
                for name in ('instance_map','semantic_map','target_mask','depth_m','depth_valid'):
                    if z[name].shape!=(256,256):raise WorkflowError('Scene label dimensions differ')
                    labels[name][i]=z[name][::-1]
            labels['available'][i]=True
            role=frame['depth_role']
            if role=='native_geometric_camera_z':labels['depth_kind'][i]=1
            elif role=='appearance_composite_native_background_and_Gaussian_expected_camera_z':labels['depth_kind'][i]=2
            else:raise WorkflowError('Unsupported scene depth role')
            if frame['bbox_xyxy_visible']is not None:
                x0,y0,x1,y1=frame['bbox_xyxy_visible'];labels['bbox_xyxy_visible'][i]=[x0,256-y1,x1,256-y0]
            labels['K_policy_raw'][i]=F@np.asarray(frame['camera']['K_top_left'])
            labels['T_camera_opengl_asset'][i]=frame['T_camera_opengl_asset']
            labels['uniform_asset_scale'][i]=frame['uniform_asset_scale']
        return labels


def action_chunks(queries: list, actions: np.ndarray, horizon: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all() or not len(actions):
        raise WorkflowError('Recorded actions must be finite Tx7')
    if type(horizon) is not int or horizon != 8:
        raise WorkflowError('This bridge binds the recorded8-action query contract')
    controls = [q.get('control') for q in queries]
    if controls != list(range(0, len(actions), horizon)):
        raise WorkflowError('Queries must be pre-action indices0,8,... within the recorded controls')
    proprio = np.asarray([q['proprio'] for q in queries], dtype=np.float32)
    if proprio.shape != (len(queries), 8) or not np.isfinite(proprio).all():
        raise WorkflowError('Stored query proprio must be finite Nx8')
    chunks = np.zeros((len(queries), horizon, 7), dtype=np.float32)
    mask = np.zeros((len(queries), horizon), dtype=bool)
    for i, start in enumerate(controls):
        count = min(horizon, len(actions)-start)
        chunks[i, :count] = actions[start:start+count]
        mask[i, :count] = True
    return proprio, chunks, mask


def export(manifest_path: str | Path, destination: str | Path, *, allow_empty: bool = False) -> dict:
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    if manifest.get('schema') != 'gen2sim_supervision_sources_v1':
        raise WorkflowError('Expected gen2sim_supervision_sources_v1')
    if manifest.get('control_frequency_hz') != 20 or manifest.get('action_horizon') != 8:
        raise WorkflowError('Explicit20Hz and8-action source contract required')
    split_unit = manifest.get('split_unit', 'conditioning_group')
    if split_unit not in ('conditioning_group', 'episode'):
        raise WorkflowError('Supported split units are conditioning_group and episode')
    split = manifest.get('conditioning_group_split' if split_unit == 'conditioning_group' else 'episode_split', {})
    groups = {}
    for name, values in split.items():
        for value in values:
            if value in groups:
                raise WorkflowError('Conditioning groups overlap across splits')
            groups[value] = name
    if not groups:
        raise WorkflowError('Explicit conditioning-group split required')
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    all_proprio, all_actions, all_masks, records, sources = [], [], [], [], []
    seen = set()
    for row in manifest['episodes']:
        identity = (row['case'], row['initial_state'])
        if identity in seen:
            raise WorkflowError('Duplicate source episode identity')
        seen.add(identity)
        split_key = row['conditioning_group'] if split_unit == 'conditioning_group' else row['case']
        if split_key not in groups:
            raise WorkflowError('Episode lacks an explicit conditioning-group split')
        if row.get('episode_directory') is None:
            sources.append({**row, 'availability': 'MISSING_SUPERVISION'})
            continue
        folder = (manifest_path.parent/row['episode_directory']).resolve(strict=True)
        result, queries = read_json(folder/'result.json'), None
        import json
        queries = json.loads((folder/'queries.json').read_text())
        if (result['case'] != row['case'] or result['init_state_id'] != row['initial_state']
                or result['controls'] != row['controls'] or result['success'] != row['success']):
            raise WorkflowError('Supervision source differs from the matched episode index')
        with np.load(folder/'trajectory.npz', allow_pickle=False) as trajectory:
            actions = trajectory['actions']
        if len(actions) != result['controls']:
            raise WorkflowError('Action count differs from the source episode')
        proprio, chunks, mask = action_chunks(queries, actions)
        rgb_path = None
        rgb_reference = None
        if result.get('query_rgb_file'):
            rgb_path = member(folder,result['query_rgb_file'])
            with np.load(rgb_path,allow_pickle=False) as rgb:
                if rgb['controls'].tolist()!=[q['control']for q in queries]:
                    raise WorkflowError('Captured RGB controls differ from the source query indices')
                np.testing.assert_array_equal(rgb['proprio'],proprio)
                main,wrist=rgb['main'],rgb['wrist']
            import hashlib
            if main.shape!=(len(queries),256,256,3) or wrist.shape!=main.shape or main.dtype!=np.uint8 or wrist.dtype!=np.uint8:
                raise WorkflowError('Captured query images need Nx256x256x3 uint8')
            for i,query in enumerate(queries):
                if (hashlib.sha256(main[i].tobytes()).hexdigest()!=query['main_sha256']
                        or hashlib.sha256(wrist[i].tobytes()).hexdigest()!=query['wrist_sha256']):
                    raise WorkflowError('Captured image pixels differ from the policy query identities')
            # Bind actual pixels to the dataset, so moving it does not depend on an old workspace.
            rgb_reference=f'rgb/{len(sources):06d}.npz'
            target=destination/rgb_reference
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(rgb_path,target)
        offset = len(records)
        for i, query in enumerate(queries):
            for key in ('main_sha256', 'wrist_sha256'):
                if not isinstance(query.get(key), str) or len(query[key]) != 64:
                    raise WorkflowError('Original query image identities required')
            records.append({'sample': offset+i, 'case': row['case'], 'initial_state': row['initial_state'],
                            'conditioning_group': row['conditioning_group'], 'split': groups[split_key],
                            'split_unit':split_unit,'training_eligible':row.get('training_eligible',True),
                            'supervision_type':manifest.get('supervision_type','recorded_commands'),
                            'teacher':result.get('checkpoint'),
                            'command_source':result.get('command_source'),
                            'command_contract':result.get('command_contract'),
                            'scene_bundle_sha256':result.get('scene_bundle_sha256'),
                            'query_control': query['control'], 'task_language': result['language'],
                            'source_success': result['success'], 'valid_actions': int(mask[i].sum()),
                            'suite': result['suite'], 'task_index': result['task_index'],
                            'source_unnorm_key': (result.get('checkpoint') or {}).get('unnorm_key'),
                            'observation_backend':result.get('observation_backend','native_mujoco'),
                            'gaussian_artifact_sha256':result.get('gaussian_artifact_sha256'),
                            'query_rgb_file':rgb_reference,'query_rgb_index':i if rgb_path else None,
                            'main_sha256': query['main_sha256'], 'wrist_sha256': query['wrist_sha256']})
        all_proprio.append(proprio)
        all_actions.append(chunks)
        all_masks.append(mask)
        sources.append({**row, 'availability': 'SUPERVISION_AVAILABLE',
                        'source_result_sha256': sha256(folder/'result.json'),
                        'source_trajectory_sha256': sha256(folder/'trajectory.npz'),
                        'source_queries_sha256': sha256(folder/'queries.json'), 'samples': len(queries)})
    if not records and not allow_empty:
        raise WorkflowError('No recorded supervision available')
    proprio_array=np.concatenate(all_proprio) if all_proprio else np.empty((0,8),np.float32)
    action_array=np.concatenate(all_actions) if all_actions else np.empty((0,8,7),np.float32)
    mask_array=np.concatenate(all_masks) if all_masks else np.empty((0,8),bool)
    np.savez_compressed(destination/'action-chunks.npz', proprio=proprio_array,
                        actions=action_array, valid_action_mask=mask_array)
    import json
    (destination/'samples.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
    write_json(destination/'sources.json', {'episodes': sources})
    available = sum(row['availability']=='SUPERVISION_AVAILABLE' for row in sources)
    report = {'schema':'gen2sim_action_chunk_dataset_v1', 'status':'COMPLETE' if available==len(sources) else 'PARTIAL',
              'source_episodes':len(sources), 'available_episodes':available, 'missing_supervision_episodes':len(sources)-available,
              'samples':len(records), 'valid_control_actions':int(mask_array.sum()),
              'proprio_shape':list(proprio_array.shape), 'action_shape':list(action_array.shape),
              'conditioning_group_split':split if split_unit=='conditioning_group' else {},
              'split_unit':split_unit,'episode_split':split if split_unit=='episode' else {},
              'supervision_type':manifest.get('supervision_type','recorded_commands'),
              'training_selection':manifest.get('training_selection','all_outcomes'),
              'training_eligible_samples':sum(r['split']=='train' and r['training_eligible'] for r in records),
              'sample_splits':{name:sum(row['split']==name for row in records) for name in split},
              'successful_episode_samples':sum(row['source_success'] for row in records),
              'rgb_materialized_samples':sum(row['query_rgb_file'] is not None for row in records),
              'observation_phase':'Stored query immediately before action[query_control]; post-action qpos is not used as that input.',
              'action_contract':'Recorded LIBERO7D command at20Hz,8-control horizon, final partial horizon masked',
              'visual_inputs':'Per-sample query RGB paths/indexes when captured; remaining samples retain original image identities.',
              'normalization':'Proprio is stored raw; actions are executed controller commands. Model-specific statistics remain the downstream trainer responsibility.',
              'split_scope':'Engineering split by source conditioning/task group; real-object held-out generalization has a separate protocol.',
              'optimizer_steps':0, 'new_policy_queries':0, 'manifest_sha256':sha256(manifest_path)}
    write_json(destination/'dataset.json', report)
    return report
