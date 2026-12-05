import sys
from types import SimpleNamespace

from workflow.oft_runtime import load_component_cpu,install_regression_hidden_forward


def test_component_reader_deserializes_on_cpu_and_preserves_tensor_objects(monkeypatch):
    tensors={'weight':object(),'bias':object()};calls=[]
    def read(path,**kwargs):calls.append((path,kwargs));return tensors
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(load=read))
    result=load_component_cpu('component.pt')
    assert calls==[('component.pt',{'weights_only':True,'map_location':'cpu'})]
    assert result['weight']is tensors['weight']and result['bias']is tensors['bias']


def test_component_reader_keeps_upstream_ddp_prefix_semantics(monkeypatch):
    value=object();ordinary=object()
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(load=lambda *a,**k:{'module.layer.weight':value,'other':ordinary}))
    result=load_component_cpu('ddp.pt')
    assert result=={'layer.weight':value,'other':ordinary}


def test_l1_hidden_forward_preserves_hidden_result_and_discrete_path():
    calls=[];hidden=object();logits=object()
    class Language:
        def model(self,**kwargs):
            calls.append('decoder');assert 'labels'not in kwargs and kwargs['output_hidden_states']is False
            return SimpleNamespace(last_hidden_state=hidden)
        def forward(self,**kwargs):
            calls.append('logits');return SimpleNamespace(hidden_states=[hidden],logits=logits)
        def __call__(self,**kwargs):return self.forward(**kwargs)
    language=Language();original_forward=language.forward
    class Model:
        language_model=language
        def _regression_or_discrete_prediction(self,action_head=None):
            result=language(labels=None,output_hidden_states=True,return_dict=True)
            return result.hidden_states[-1]if action_head is not None else result.logits
    policy=SimpleNamespace(cfg=SimpleNamespace(use_l1_regression=True),model=Model())
    assert install_regression_hidden_forward(policy)
    assert policy.model._regression_or_discrete_prediction(action_head=object())is hidden
    assert calls==['decoder']and language.forward==original_forward
    assert policy.model._regression_or_discrete_prediction()is logits
    assert calls==['decoder','logits']


def test_l1_hidden_forward_restores_language_forward_on_failure():
    import pytest
    language=SimpleNamespace(forward=lambda **kw:None,model=lambda **kw:None)
    original=language.forward
    class Model:
        language_model=language
        def _regression_or_discrete_prediction(self,action_head=None):raise RuntimeError('decoder failed')
    policy=SimpleNamespace(cfg=SimpleNamespace(use_l1_regression=True),model=Model())
    install_regression_hidden_forward(policy)
    with pytest.raises(RuntimeError,match='decoder failed'):
        policy.model._regression_or_discrete_prediction(action_head=object())
    assert language.forward is original
