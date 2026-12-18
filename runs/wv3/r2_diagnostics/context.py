from pan_pipeline import Patches,initialize,load_checkpoint,build_model
from pathlib import Path
import torch,sys,json,numpy as np
from torch.nn.functional import avg_pool2d
initialize(123,torch.device('cuda:0'))
torch.set_num_threads(1)
def box(x,k):
    return avg_pool2d(x,k,1,k//2,count_include_pad=False)
def corr(x,y):
    return np.corrcoef(x,y)[0,1].round(4)
d=Path('runs/wv3')/sys.argv[1]
model=build_model(json.loads((d/'recipe.json').read_text())['model']).cuda()
load_checkpoint(model,d/'checkpoints/bestPSNR.pth')
model.eval()
def summarize(a):
    print('BMS rmse range / n / avg psnr / mean per-band mse^0.5 / mean predicted 4th / std 4th')
    for l,r in zip([0,.05,.075,.10,.125,.15],[.05,.075,.10,.125,.15,2]):
        m=a[(a[:,0]>=l)&(a[:,0]<r)]
        if len(m):
            print(l,len(m),round(m[:,1].mean(),4),np.sqrt(m[:,2:6].mean(0)).round(5),m[:,6:8].mean(0).round(4))
    print('psnr',a[:,1].mean())
with torch.inference_mode():
    for split,n in [('train128',2150),('test128',200)]:
        print(split)
        rows=[]; cs=[]; maps=[]; phase=[]; energy=[]
        for i,(t,l,p,b,_) in enumerate(torch.utils.data.DataLoader(Patches(Path('wv3')/split,n),batch_size=8)):
            t,l,p,b=[x.cuda() for x in (t,l,p,b)]
            y=model(l,b,p).clamp(0,1).mul(255).trunc()/255
            err=y-t
            f=err[:,3:4]
            mse=err.square().mean((2,3))
            rows.append(torch.cat([(b-t).square().mean((1,2,3)).sqrt()[:,None],-10*mse.mean(1,keepdim=True).log10(),mse,y[:,3].mean((1,2))[:,None],y[:,3].std((1,2))[:,None]],1))
            energy.append(torch.stack([(f**2).mean(),box(f,3).square().mean(),box(f,9).square().mean(),(f[:,:,:,0]**2).mean(),(f[:,:,:,-1]**2).mean(),(f[:,:,0,:]**2).mean(),(f[:,:,-1,:]**2).mean()])*len(t))
            p=p.roll(1,dims=-1)
            feats=torch.cat([p-box(p,9),p-box(p,3),p.roll(-1,-1)-p.roll(1,-1),p.roll(-1,-2)-p.roll(1,-2),y-b,y-box(y,3)],dim=1)
            feats=feats[:,:,8:-8,8:-8]
            feats=feats/(feats.square().mean((2,3),keepdim=True).sqrt()+1e-5)
            nf=f[:,:,8:-8,8:-8]/(f.square().mean((2,3),keepdim=True).sqrt()+1e-5)
            c=(nf*feats).reshape(len(t),-1,4,28,4,28).mean((3,5))
            cs.append(c)
            phase.append(f.square().reshape(len(t),32,4,32,4).mean((1,3)))
        a=torch.cat(rows).cpu().numpy()
        summarize(a)
        print('4th error total, smooth3/9, first/last cols, first/last rows', (torch.stack(energy).sum(0)/n).sqrt())
        print('4th phase',torch.cat(phase).mean(0).sqrt())
        z=torch.cat(cs).cpu().numpy()
        print('normalized cross moment mean/rms, half correlations l-r t-b, neighbor pairs gap0/1/2 tiles')
        for k in range(z.shape[1]):
            c=z[:,k]
            print(k,round(c.mean(),4),round((c.mean((1,2))**2).mean()**.5,4),corr(c[:,:,:2].mean((1,2)),c[:,:,2:].mean((1,2))),corr(c[:,:2,:].mean((1,2)),c[:,2:,:].mean((1,2))),[corr(np.r_[c[:,:,:-s].flatten(),c[:,:-s,:].flatten()],np.r_[c[:,:,s:].flatten(),c[:,s:,:].flatten()]) for s in [1,2,3]])
