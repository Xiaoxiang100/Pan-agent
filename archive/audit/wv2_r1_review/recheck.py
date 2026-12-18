"""Run from auto_research with runtime/python/bin/python. Only temporary inference outputs."""
import hashlib,io,json,os,subprocess,sys,tarfile,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from importlib import import_module
out=Path(__file__).resolve().parent
base=Path.cwd()
ref=base.parent/'Pan-agent'
src=json.loads((base/'audit/initial.json').read_text())['source_commit']
assert src=='aa972b5875dec8a1825ec2f13d6c5d3afea84cf2'
data=base/'inputs/WV2_data'
def git(repo,*a):
    return subprocess.check_output(['git','-c',f'safe.directory={repo}','-C',str(repo),*a])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
agent,run=sys.argv[1:]
repo=ref if agent=='baseline' else base/'rooms'/agent/'work'/agent
r=repo/'runs'/run
recipe=json.loads((r/'recipe.json').read_text())
ck=r/'checkpoints/bestPSNR.pth'
manifest=json.loads((r/'score/inference_manifest.json').read_text())
assert digest(ck)==manifest['checkpoint_sha256']
with tempfile.TemporaryDirectory(prefix='wv2-audit-',dir='/tmp') as tmp:
    root=Path(tmp)
    for name in ('newpan/metrics.py','newpan/demo_deep_methods_cli.py','pan_pipeline.py','run.py','launch.py','profile_models.py'):
        buf=git(ref,'show',src+':'+name)
        assert buf==(repo/name).read_bytes()
        p=root/name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(buf)
    with tarfile.open(r/'source.tar.gz') as f:
        for x in f:
            if x.name.startswith('models/') and x.name.endswith('.py'):
                assert x.isfile() and '..' not in Path(x.name).parts
                p=root/x.name
                p.parent.mkdir(exist_ok=True,parents=True)
                buf=f.extractfile(x).read()
                assert buf==git(repo,'show',recipe['source']['git_commit']+':'+x.name)
                assert buf==git(repo,'show',(src if agent=='baseline' else 'final')+':'+x.name)
                p.write_bytes(buf)
    sys.path.insert(0,str(root))
    import pan_pipeline as pp
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['model']==recipe['model'] and state['epoch']==manifest['checkpoint_epoch']
    assert state['recipe']==recipe['recipe']
    assert state['global_step']==190*state['epoch']
    assert all(int(s['step'])==state['global_step'] for s in state['optimizer']['state'].values())
    print('Checking',agent,run,'epoch',state['epoch'],flush=True)
    os.chdir(root)
    # Load clean, unmodified release logic. No archived prediction or room-local dataset is passed.
    floats=[]
    def observed_model():
        model=pp.build_model(recipe['model'])
        def capture(_,args,value):
            floats.append(value.detach().cpu().clone())
        model.register_forward_hook(capture)
        return model
    res=pp.evaluate(pp.DatasetSpec(data,760,80),recipe['model'],ck,root/'fresh',model_factory=observed_model)
    recorded=json.loads((r/'result.json').read_text())
    names=sorted(p.name for p in (data/'test128/ms').iterdir())
    assert len(names)==80
    def score(path):
        cmd=[sys.executable,str(root/'newpan/demo_deep_methods_cli.py'),'--gt-dir',str(data/'test128/ms'),'--prediction-dir',str(path)]
        return json.loads(subprocess.check_output(cmd))['metrics']
    archived=score(r/'score/predictions')
    arr=[]
    for name in names:
        a=root/'fresh/predictions'/name
        b=r/'score/predictions'/name
        v=np.array(Image.open(a)).astype(int)
        z=np.array(Image.open(b)).astype(int)
        t=np.array(Image.open(data/'test128/ms'/name)).astype(int)
        delta=np.abs(v-z)
        arr.append([digest(a)==digest(b),int(delta.max()),int(np.count_nonzero(delta)),10*np.log10(255**2/np.mean((v-t)**2))])
    all_preds=torch.cat(floats).numpy().transpose(0,2,3,1).astype(np.float64)*255.
    order=(data/'test128_order.txt').read_text().splitlines()
    target=np.stack([np.array(Image.open(data/'test128/ms'/x)) for x in order])
    def psnr(x):return float((10*np.log10(255**2/np.mean((x-target)**2,axis=(1,2,3)))).mean())
    sensitivity={'float_psnr':psnr(all_preds),'round_to_nearest_psnr_diagnostic_only':psnr(np.rint(all_preds.clip(0,255))),'mean_signed_error_in_gray_levels':float((all_preds-target).mean())}
    assert len(floats)==20 and len(order)==80
    result=dict(sensitivity=sensitivity,agent=agent,run=run,reference=src,device=torch.cuda.get_device_name(),checkpoint_sha256=digest(ck),epoch=state['epoch'],optimizer_steps=state['global_step'],images=len(names),recorded=recorded['metrics'],archived_rescore=archived,from_weights=res['metrics'],direct_numpy_psnr=np.mean([x[3] for x in arr]),identical_tiffs=sum(x[0] for x in arr),max_abs_delta=max(x[1] for x in arr),differing_band_values=sum(x[2] for x in arr))
    (out/(run+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
