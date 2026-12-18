"""Inspect loss gradients on expanded kernels in the existing trained network. No updates."""
import torch,sys,importlib,json
from torch.nn import functional as F
from pathlib import Path
from pan_pipeline import Patches,initialize,load_checkpoint
from models.tide_orbit import C4FeatureConv,C4ScalarHead
initialize(123,torch.device('cuda:0'))
torch.set_num_threads(1)
ds=Patches(Path('wv3/train128'),2150,cache=True)
orig=F.conv2d
for name in sys.argv[1:]:
    d=Path('runs/wv3')/name
    lib=importlib.import_module('models.'+json.loads((d/'recipe.json').read_text())['model'])
    model=lib.build().cuda()
    load_checkpoint(model,d/'checkpoints/bestPSNR.pth')
    model.eval()
    print(name)
    modules={}
    kernels={}
    def hook(mod,args):
        global key
        key=modules[mod]
    key=None
    def capture(x,weight,*args,**kwargs):
        global key
        if key:
            weight.retain_grad()
            kernels[key]=weight
            key=None
        return orig(x,weight,*args,**kwargs)
    for k,m in model.named_modules():
        if isinstance(m,(C4FeatureConv,C4ScalarHead)) or k=='stem':
            modules[m]=k
            m.register_forward_pre_hook(hook)
    F.conv2d=capture
    stats={}
    scores=[]
    for i,(t,l,p,b,n) in enumerate(torch.utils.data.DataLoader(ds,batch_size=4)):
        t,l,p,b=[x.cuda() for x in (t,l,p,b)]
        model.zero_grad(set_to_none=True)
        pred=model(l,b,p)
        with torch.no_grad():
            e=pred.clamp(0,1).mul(255).trunc().div(255)-t
            scores.append(-10*torch.log10(e.square().mean((1,2,3))))
        lib.training_loss(pred,t).backward()
        for k,w in kernels.items():
            grad=w.grad.detach()
            if k not in stats: stats[k]=[torch.zeros_like(grad) for _ in range(2)]
            stats[k][i%2].add_(grad,alpha=len(n))
    F.conv2d=orig
    print('training approximate PSNR',torch.cat(scores).mean().item())
    def align(g,m):
        if isinstance(m,C4ScalarHead):
            parts=g.chunk(4,dim=1)
        else:
            sets=getattr(m,'output_sets',1)
            parts=g.reshape(sets,4,-1,*g.shape[1:]).unbind(1)
            parts=[x.flatten(0,1) for x in parts]
        out=[]
        for j,x in enumerate(parts):
            if getattr(m,'oriented_input',False):
                x=x.roll(-j*(x.shape[1]//4),dims=1)
            out.append(torch.rot90(x,-j,(-2,-1)))
        return torch.stack(out)
    print('module shared norm, asym norm, asym cross-half cos, shared cos, cosine after mean vector removal per channel')
    def cos(x,y):
        return F.cosine_similarity(x.flatten(),y.flatten(),dim=0,eps=1e-15)
    for k,(a,b) in stats.items():
        m=model.get_submodule(k)
        a,b=align(a,m),align(b,m)
        for label,x,y in ([(k+'.pan',a[:,:,:2],b[:,:,:2]),(k+'.ms',a[:,:,2:],b[:,:,2:])] if k=='stem' else [(k,a,b)]):
            u=x.mean(0,keepdim=True).expand_as(x)
            v=y.mean(0,keepdim=True).expand_as(y)
            print(label,*[float('%.5g'%z.item()) for z in [(u+v).norm()/2150,(x+y-u-v).norm()/2150,cos(x-u,y-v),cos(u,v),cos((x-u)-(x-u).mean((-2,-1),keepdim=True),(y-v)-(y-v).mean((-2,-1),keepdim=True))]])
