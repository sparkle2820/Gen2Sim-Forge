"""Pinned local OFT runtime from an explicit host profile; no model downloads."""
from pathlib import Path
import os
import shutil
import sys
import time
import tempfile

from .engine import read_json, write_json


def install_regression_hidden_forward(policy):
    """L1 OFT consumes decoder hidden states; skip its unused vocabulary logits."""
    if not policy.cfg.use_l1_regression:
        return False
    import types
    original=policy.model._regression_or_discrete_prediction
    language=policy.model.language_model
    def regression(self,*args,**kwargs):
        action_head=kwargs.get('action_head',args[7]if len(args)>7 else None)
        if action_head is None:
            return original(*args,**kwargs)
        forward=language.forward
        def hidden_forward(*inputs,**options):
            if options.get('labels')is not None or options.get('output_hidden_states')is not True or options.get('return_dict')is not True:
                raise ValueError('OFT L1 hidden forward requires inference hidden-state output')
            options.pop('labels',None)
            options['output_hidden_states']=False
            output=language.model(*inputs,**options)
            return types.SimpleNamespace(hidden_states=(output.last_hidden_state,))
        language.forward=hidden_forward
        try:
            return original(*args,**kwargs)
        finally:
            language.forward=forward
    policy.model._regression_or_discrete_prediction=types.MethodType(regression,policy.model)
    return True


def load_component_cpu(checkpoint_path):
    """Preserve upstream component keys/dtypes without a temporary GPU state dict."""
    import torch
    state=torch.load(checkpoint_path,weights_only=True,map_location='cpu')
    return {k[7:]if k.startswith('module.')else k:v for k,v in state.items()}


def load(profile: dict, output: Path):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import torch
    source=Path(profile['checkpoint_dir']);metadata=read_json(Path(profile['hf_metadata']))
    if profile['base_ref']!=metadata['id']+'@'+metadata['sha']:
        raise ValueError('Runtime base identity differs from its pinned metadata')
    index=read_json(source/'model.safetensors.index.json');expected={x['rfilename']:x for x in metadata['siblings']}
    names=set(index['weight_map'].values())|{'action_head--150000_checkpoint.pt','proprio_projector--150000_checkpoint.pt'}
    for name in names:
        if not(source/name).is_file()or(source/name).stat().st_size!=expected[name]['size']:
            raise ValueError('Runtime checkpoint is incomplete: '+name)
    # The upstream loader syncs config/code; isolate those writes outside the result artifact.
    scratch=tempfile.TemporaryDirectory(prefix='gen2sim-oft-')
    checkpoint=Path(scratch.name)
    for path in source.iterdir():
        if path.suffix in('.json','.py','.model'):
            shutil.copyfile(path,checkpoint/path.name)
    for name in names:
        (checkpoint/name).symlink_to((source/name).resolve())
    sys.path[:0]=[profile['pipeline_root'],profile['openvla_root'],profile['libero_root']]
    os.environ.update(OPENVLA_OFT_ROOT=profile['openvla_root'],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import _modpath
    _modpath.setup()
    import openvla_oft_policy as bridge
    import experiments.robot.openvla_utils as official
    original=official.AutoModelForVision2Seq.from_pretrained
    original_component=official.load_component_state_dict
    def loader(*args,**kwargs):
        kwargs.update(attn_implementation='sdpa',output_loading_info=True)
        model,info=original(*args,**kwargs);write_json(output/'loading-info.json',info);return model
    official.AutoModelForVision2Seq.from_pretrained=loader
    official.load_component_state_dict=load_component_cpu
    started=time.monotonic();previous=os.getcwd()
    try:
        os.chdir(profile['openvla_root'])
        policy=bridge.build_from_cfg(str(checkpoint),image_transform=profile['image_transform'],unnorm_key=profile['unnorm_key'])
    finally:
        official.AutoModelForVision2Seq.from_pretrained=original
        official.load_component_state_dict=original_component;os.chdir(previous)
    policy.model.language_model.config.use_cache=False
    hidden_only=install_regression_hidden_forward(policy)
    policy._gen2sim_runtime_scratch=scratch
    for module in (policy.model,policy.proprio_projector,policy.action_head):module.eval();module.requires_grad_(False)
    torch.cuda.synchronize()
    # Component initialization leaves temporary allocator blocks; release them
    # before the first vision/language forward on a16GiB shared display GPU.
    torch.cuda.empty_cache()
    return policy,{'base_ref':profile['base_ref'],'model_load_s':time.monotonic()-started,'model_loads':1,
                  'gpu':torch.cuda.get_device_name(0),'visible_device_index':profile['device_index'],
                  'host':profile['host'],'backbone_dtype':'bfloat16','loaded_output_dtype':str(policy.action_head.model.fc2.weight.dtype),
                  'attention':'sdpa','use_cache':False,'component_deserialization':'CPU state dict -> original BF16 destination modules',
                  'regression_hidden_forward':hidden_only,'decoder_hidden_states':'last_only'if hidden_only else 'upstream',
                  'vocabulary_logits':'unused by L1 action head; omitted within regression call'if hidden_only else 'upstream'}
