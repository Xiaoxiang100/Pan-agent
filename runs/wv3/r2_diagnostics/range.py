from pan_pipeline import prepare_formal_eval,build_model,load_checkpoint,Patches
from pathlib import Path
import torch
import numpy as np
from PIL import Image
prepare_formal_eval(torch.device("cuda:0"))
torch.set_num_threads(1)
m=build_model('tide_orbit8_scene')
d=Path('runs/wv3/r2_short20')
load_checkpoint(m,d/'checkpoints/bestPSNR.pth')
m.eval().cuda()
with torch.inference_mode():
    ds=Patches(Path('wv3/test128'),200)
    acc=[]
    same=0
    for _,l,p,b,names in torch.utils.data.DataLoader(ds,batch_size=4):
        y=m(l.cuda(),b.cuda(),p.cuda())
        assert torch.isfinite(y).all()
        acc.append(y.cpu())
        u=np.uint8(y.clamp(0,1).cpu().numpy().transpose(0,2,3,1)*255)
        for name,a in zip(names,u):
            with Image.open(d/'score/predictions'/name) as im:
                same+=np.array_equal(a,np.array(im))
    y=torch.cat(acc)
    print('range',y.amin().item(),y.amax().item(),'under',int((y<0).sum()),'over',int((y>1).sum()),'numel',y.numel(),'fraction',((y<0)|(y>1)).float().mean().item(),'matches',same)
    print('band fraction',((y<0)|(y>1)).float().mean((0,2,3)))
    for a in (.15,.3,.5):
        args=[torch.full((1,c,h,h),a,device='cuda:0') for c,h in [(4,128),(4,512),(1,512)]]
        y=m(*args)
        print('constant',a,tuple(y.shape),y.isfinite().all().item(),y.amin().item(),y.amax().item())
