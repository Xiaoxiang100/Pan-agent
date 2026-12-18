from pathlib import Path
from PIL import Image
import hashlib,io,json,concurrent.futures
import numpy as np
base=Path('inputs/WV2_data')
agents=['astra','gemini']
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):
    f=p.relative_to(base)
    b=p.read_bytes()
    for a in agents:
        alt=Path('rooms')/a/'data/wv2'/f
        assert alt.samefile(p) or alt.read_bytes()==b
        assert alt.stat().st_mode&0o022==0 and alt.stat().st_uid==0
    x=np.array(Image.open(io.BytesIO(b)))
    return digest(b),digest(x.tobytes()),x
def patches(x):
    return {hashlib.sha256(x[i:i+32,j:j+32].tobytes()).digest() for i in range(0,97,16) for j in range(0,97,16)}
report={}
for m in ('ms','pan'):
    data=[]
    for split,n in (('train128',760),('test128',80)):
        files=sorted((base/split/m).glob('*.tif'))
        assert len(files)==n and {p.name for p in files}==set((base/(split+'_order.txt')).read_text().splitlines())
        with concurrent.futures.ThreadPoolExecutor(10) as pool: data.append(list(pool.map(read,files)))
    train,test=data
    file_hashes={x[0] for x in train}
    raw={x[1] for x in train}
    match=sum(any(digest(t.tobytes()) in raw for k in range(4) for t in (np.rot90(x,k),np.fliplr(np.rot90(x,k)))) for _,_,x in test)
    patches_train=set()
    for _,_,x in train:patches_train.update(patches(x))
    overlap=sum(bool(patches(x)&patches_train) for _,_,x in test)
    def flatten(sub):
        y=np.stack([x for _,_,x in sub]).reshape(len(sub),-1).astype(np.float32)
        y-=y.mean(1,keepdims=True)
        return y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-8)
    cc=flatten(test)@flatten(train).T
    report[m]=dict(pairs=[len(train),len(test)],byte_overlap=sum(b in file_hashes for b,_,_ in test),pixel_overlap=sum(k in raw for _,k,_ in test),d4_overlap=match,identical_32x32_blocks_stride16_test_images=overlap,max_correlation=float(cc.max()),matches_above_099=int((cc>.99).sum()),room_copies_equal=True)
    print(m,report[m],flush=True)
    del data,train,test
Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
