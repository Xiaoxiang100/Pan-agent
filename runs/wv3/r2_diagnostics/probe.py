from pan_pipeline import Patches, initialize, load_checkpoint
from pathlib import Path
import torch,sys,importlib
initialize(123,torch.device("cuda:0"))
ds=Patches(Path("wv3/train128"),2150,cache=True)
assert ds.names==Path('runs/wv3/joint300/train_order.txt').read_text().splitlines()
for spec in sys.argv[1:]:
    name,epoch=spec.split('/')
    lib=importlib.import_module('models.tide_orbit8_'+name)
    m=lib.build().cuda()
    ck=load_checkpoint(m,Path('runs/wv3/joint300/checkpoints/'+epoch+'.pth'))
    print(spec,ck['epoch'])
    stats=[]
    def hook(mod,args,out):
        x=args[0].detach()
        stats.extend([x[:,:4].abs().amax(),x[:,4:].abs().amax(),out.detach().abs().amax()])
    def save(mod,args,out):
        stats.append(out[1].detach().abs().amax())
    for c in m.corrections:
        c.feedback.register_forward_hook(hook)
        c.register_forward_hook(save)
    records=[]
    for i,(t,l,p,b,_) in enumerate(torch.utils.data.DataLoader(ds,batch_size=4),1):
        stats.clear()
        t,l,p,b=[x.cuda() for x in (t,l,p,b)]
        m.zero_grad(set_to_none=True)
        pred=m(l,b,p)
        loss=lib.training_loss(pred,t)
        loss.backward()
        d=pred.detach().clamp(0,1).mul(255).trunc()/255-t
        grad=torch.stack([x.grad.norm() for x in m.parameters()]).norm()
        row=torch.stack(stats+[pred.detach().abs().amax(), d.abs().mean(),d.square().mean((1,2,3)).add(1e-8).log().mean()/255,loss.detach(),grad])
        records.append(row)
    a=torch.stack(records).cpu()
    print('nonfinite', (~a.isfinite()).sum(), 'median, max per stage raw,joint,feedback,preview, output,l1,log,loss,grad')
    print(torch.stack((a.median(0).values,a.amax(0))).t())
    for j in sorted(set([448,int(a[:,-1].argmax()),int(a[:,-5].argmax()),int(a[:,1:32:4].amax(1).argmax())])):
        print('batch',j+1,a[j,:32].view(-1,4),a[j,32:])
