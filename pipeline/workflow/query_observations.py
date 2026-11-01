"""Lossless query RGB capture; callers pass already-rendered pre-action observations."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .engine import WorkflowError


class QueryCapture:
    def __init__(self):
        self.records, self.main, self.wrist, self.proprio = [], [], [], []

    def append(self, control: int, main: np.ndarray, wrist: np.ndarray, proprio: np.ndarray) -> dict:
        if type(control) is not int or control < 0 or (self.records and control <= self.records[-1]['control']):
            raise WorkflowError('Query controls must be increasing pre-action indices')
        images = [np.asarray(main), np.asarray(wrist)]
        if any(image.shape != (256,256,3) or image.dtype != np.uint8 for image in images):
            raise WorkflowError('Query RGB must be256x256x3 uint8')
        state = np.asarray(proprio, dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise WorkflowError('Query proprio must be finite8D')
        record = {'control':control, 'main_sha256':hashlib.sha256(images[0].tobytes()).hexdigest(),
                  'wrist_sha256':hashlib.sha256(images[1].tobytes()).hexdigest(), 'proprio':state.tolist(),
                  'rgb_index':len(self.records)}
        self.records.append(record)
        self.main.append(images[0].copy())
        self.wrist.append(images[1].copy())
        self.proprio.append(state.copy())
        return record

    def save(self, path: str | Path) -> None:
        if not self.records:
            return
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_suffix(path.suffix+'.partial')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, main=np.stack(self.main), wrist=np.stack(self.wrist),
                                proprio=np.stack(self.proprio), controls=np.array([x['control']for x in self.records]),
                                main_sha256=np.array([x['main_sha256']for x in self.records]),
                                wrist_sha256=np.array([x['wrist_sha256']for x in self.records]),
                                schema=np.array('gen2sim_query_rgb_v1'))
        temporary.replace(path)
