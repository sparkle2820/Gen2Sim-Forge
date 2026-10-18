"""Read existing heads/features to compare fixed training and development loss."""
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '1'
result_stream = sys.stdout
sys.stdout = sys.stderr
import numpy as np
import torch

sys.path.insert(0, '/root/openvla-oft')
from prismatic.models.action_heads import L1RegressionActionHead

root = Path('/root/gen2sim2real_training_20261018/pilot01')
cache = torch.load(root/'features.pt', weights_only=True, map_location='cpu')
records = []
for label in ['initial', 'native', 'gs']:
    head = L1RegressionActionHead(input_dim=4096, hidden_dim=4096, action_dim=7)
    head.load_state_dict(torch.load(root/f'{label}-action-head.pt', weights_only=True, map_location='cpu'))
    head = head.cuda().bfloat16().eval()
    with torch.no_grad():
        for split, name in [(0, 'train'), (1, 'development')]:
            indices = torch.where(cache['split'] == split)[0]
            labels = cache['labels'][indices].numpy()
            for target in ['native', 'gs']:
                prediction = torch.cat([head.model(cache[target][i:i+1].cuda().bfloat16()).float().cpu() for i in indices]).numpy()
                records.append({'head':label,'split':name,'target':target,'windows':len(indices),
                    'normalized_L1':float(np.mean(np.abs(prediction.astype(np.float64)-labels)))})
    del head
    torch.cuda.empty_cache()
print(json.dumps({'status':'PASS','scope':'Read-only BF16 inference from existing heads and fixed cached features','records':records}), file=result_stream)
