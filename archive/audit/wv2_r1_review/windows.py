"""Exact nonuniform 32x32 overlap, any integer translation, in stored orientation."""
import numpy as np
from pathlib import Path
from PIL import Image
import json
data=Path("inputs/WV2_data")
def pixels(p):
    a=np.array(Image.open(p))
    return a if a.ndim==2 else a.view(np.uint32).squeeze(2)
def hashes(a):
    # 2-D rolling polynomial hash mod 2**64, followed by pixel checks on all hits.
    def axis(t,base):
        powers=np.array([pow(base,i,2**64) for i in range(128)],np.uint64)
        inv=np.array([pow(base,-i,2**64) for i in range(97)],np.uint64)
        cum=np.pad(np.cumsum(t*powers,axis=1,dtype=np.uint64),((0,0),(1,0)))
        return ((cum[:,32:]-cum[:,:-32])*inv)
    key=axis(axis(a,10007).T,100003).T
    # Exclude uniform tiles exactly by counting changes between adjacent pixels.
    def sums(t,h,w):
        s=np.pad(t.cumsum(0).cumsum(1),((1,0),(1,0)))
        return s[h:,w:]+s[:-h,:-w]-s[:-h,w:]-s[h:,:-w]
    active=sums(a[1:]!=a[:-1],31,32)+sums(a[:,1:]!=a[:,:-1],32,31)
    return key,active>0
report={}
for m in ('pan','ms'):
    test=sorted((data/'test128'/m).glob('*.tif'))
    bank=[pixels(p) for p in test]
    pairs=[hashes(a) for a in bank]
    keys=np.stack([x for x,_ in pairs]).flatten()
    valid=np.flatnonzero(np.stack([mask for _,mask in pairs]).flatten())
    idx=valid[np.argsort(keys[valid])]
    vals=keys[idx]
    # Small direct bitmap prefilter to reduce binary searches.
    mask=(1<<23)-1
    bitmap=np.zeros(1<<23,bool)
    bitmap[vals&mask]=True
    matched=set()
    ranges={}
    for p in sorted((data/'train128'/m).glob('*.tif')):
        a=pixels(p)
        k,active=hashes(a)
        yy,xx=np.where(active & bitmap[k&mask])
        kk=k[yy,xx]
        lo=vals.searchsorted(kk)
        for z in np.flatnonzero(vals[lo.clip(max=len(vals)-1)]==kk):
            y,x=yy[z],xx[z]
            for offset in range(lo[z],vals.searchsorted(kk[z],side='right')):
                i,j,l=np.unravel_index(idx[offset],(80,97,97))
                if np.array_equal(a[y:y+32,x:x+32],bank[i][j:j+32,l:l+32]):
                    matched.add((p.name,test[i].name))
                    pair=p.name+" vs "+test[i].name
                    b=a[y:y+32,x:x+32]
                    key=hash(b.tobytes())
                    if pair not in ranges:ranges[pair]={}
                    if key not in ranges[pair]:
                        ranges[pair][key]=(float(b.std()),int(b.min()),int(b.max()),int((b!=20).sum()))
    report[m]=dict(nonuniform_exact_pairs=sorted(matched),test_windows=len(valid),max_std_range_non20={k:max(v.values()) for k,v in ranges.items()})
    print(m,len(matched),sorted(matched)[:12],flush=True)
Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
