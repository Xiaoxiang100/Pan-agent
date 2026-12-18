from pathlib import Path
import numpy as np
from PIL import Image
import sys
runs=[Path('runs/wv3')/r for r in sys.argv[1:]]
def read(p):
    with Image.open(p) as im: return np.array(im,dtype=np.float64)
data=[]
for name in (runs[0]/'test_order.txt').read_text().splitlines():
    gt=read(Path('wv3/test128/ms')/name)
    data.append(np.stack([read(r/'score/predictions'/name)-gt for r in runs]))
a=np.stack(data,axis=1)
for r,e in zip(runs,a):
    mse=np.mean(e**2,axis=(1,2,3))
    psnr=10*np.log10(255**2/mse)
    print(r.name,'PSNR %.7f'%psnr.mean(),'RMSE',np.mean(e**2,axis=(0,1,2))**.5,'bias',np.mean(e,axis=(0,1,2)))
    print('MSE share',np.mean(np.mean(e**2,axis=(1,2))/(4*mse[:,None]),axis=0))
    print('L1/log gradient ratio p10/50/90',np.quantile(np.sqrt(np.mean(e!=0,axis=(1,2,3))*mse)/2,[.1,.5,.9]))
    print('tail >=16px count/MAE/MSE',np.mean(abs(e)>=16),np.sum(abs(e)*(abs(e)>=16))/np.sum(abs(e)),np.sum(e**2*(abs(e)>=16))/np.sum(e**2))
    print('phase RMSE',np.mean(e.reshape(-1,32,4,32,4,4)**2,axis=(0,1,3,5))**.5)
    print('lag1 err corr x/y',[(np.take(e,range(127),axis=k)*np.take(e,range(1,128),axis=k)).mean((0,1,2))/(e**2).mean((0,1,2)) for k in (2,1)])
    if r==runs[0]: ref=psnr
    else: print('wins vs first',sum(psnr>ref),'dPSNR p05/50/95',np.quantile(psnr-ref,[.05,.5,.95]))
