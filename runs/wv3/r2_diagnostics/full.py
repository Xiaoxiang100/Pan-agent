from pathlib import Path
import torch,json,hashlib
from pan_pipeline import initialize,build_model,load_checkpoint
initialize(123, torch.device('cuda:0'))
d=Path('runs/wv3/r2_short20')
p=d/'checkpoints/bestPSNR.pth'
model=build_model('tide_orbit8_scene')
packet=load_checkpoint(model,p)
assert packet['epoch']==591 and packet['model']=='tide_orbit8_scene'
assert p.read_bytes()==(d/'checkpoints/epoch_0591.pth').read_bytes()
print(hashlib.sha256(p.read_bytes()).hexdigest())
model.cuda().eval()
with torch.inference_mode():
    for h,w in [(128,128),(80,112),(33,45)]:
        args=[torch.rand(1,c,y,x,device='cuda:0') for c,y,x in [(4,h,w),(4,h*4,w*4),(1,h*4,w*4)]]
        y=model(*args)
        print([tuple(x.shape) for x in args],tuple(y.shape),y.isfinite().all().item(),y.min().item(),y.max().item())
        assert y.shape==args[1].shape and y.isfinite().all()
