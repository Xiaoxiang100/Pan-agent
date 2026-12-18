from pan_pipeline import Patches, initialize, load_checkpoint
from pathlib import Path
import torch,importlib
initialize(123,torch.device("cuda:0"))
ds=Patches(Path("wv3/train128"),2150)
t,l,p,b,_=next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(ds,range(448*4,449*4)),batch_size=4)))
t,l,p,b=[x.cuda() for x in (t,l,p,b)]
for name in ['joint','bound']:
    lib=importlib.import_module('models.tide_orbit8_'+name)
    m=lib.build().cuda()
    if name=='bound':
        with torch.no_grad():
            for h,w in [(16,24),(128,128)]:
                y=m(torch.rand(1,4,h,w,device='cuda'),torch.rand(1,4,4*h,4*w,device='cuda'),torch.rand(1,1,4*h,4*w,device='cuda'))
                print(y.shape,y.isfinite().all().item())
    load_checkpoint(m,Path('runs/wv3/joint300/checkpoints/last.pth'))
    def disturb(mod,args,out):
        return out+32*shift
    def hook(mod,args,out):
        stats.append(args[0].detach().abs().amax())
    m.corrections[0].preview.register_forward_hook(disturb)
    for c in m.corrections:
        c.feedback.register_forward_hook(hook)
    for shift in (0,1,2,4,8,16,32,64):
        stats=[]
        m.zero_grad(set_to_none=True)
        pred=m(l,b,p)
        loss=lib.training_loss(pred,t)
        loss.backward()
        grad=torch.stack([x.grad.norm() for x in m.parameters()]).norm()
        print(name,shift,torch.stack(stats+[pred.detach().abs().amax(),loss.detach(),grad]).cpu().numpy())
