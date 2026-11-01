"""Executed LIBERO commands -> OFT motion and official signed-gripper targets."""
import numpy as np
from .engine import WorkflowError


def commands_to_targets(commands: np.ndarray, statistics: dict) -> np.ndarray:
    values = np.asarray(commands,dtype=np.float32).copy()
    if values.shape[-1]!=7 or not np.isfinite(values).all():
        raise WorkflowError('Expected finite7D controller commands')
    if not np.isin(values[...,6],[-1,0,1]).all():
        raise WorkflowError('Recorded gripper commands must match official signs -1/0/+1')
    values[...,6]=(1-values[...,6])/2
    low,high=np.asarray(statistics['q01']),np.asarray(statistics['q99'])
    mask=np.asarray(statistics.get('mask',[True]*7),dtype=bool)
    if low.shape!=(7,) or high.shape!=(7,) or mask.shape!=(7,):
        raise WorkflowError('Action statistics must contain7dimensions')
    return np.where(mask,2*(values-low)/(high-low+1e-8)-1,values).astype(np.float32)
