import json,subprocess,hashlib,tarfile,datetime,concurrent.futures
from pathlib import Path
base=Path.cwd()
ref=base.parent/'Pan-agent'
data=base/'inputs/WV2_data'
def git(repo,*args):return subprocess.check_output(['git','-c',f'safe.directory={repo}','-C',str(repo),*args])
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blob(b):return hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()
initial=load(Path('audit/initial.json'))
src=initial['source_commit']
clock=load(Path('audit/rounds/stage1_wv2_r1_20261214T121403Z/round.json'))
protected=['run.py','launch.py','profile_models.py','pan_pipeline.py','newpan/metrics.py','newpan/demo_deep_methods_cli.py']
pinned={p:blob(git(ref,'show',src+':'+p)) for p in protected}
order={s:(data/(s+'128_order.txt')).read_bytes() for s in ['test','train']}
gt={f.name:sha(f) for f in (data/'test128/ms').glob('*.tif')}
assert len(gt)==80
out={}
for agent in ['astra','gemini']:
    repo=base/'rooms'/agent/'work'/agent
    def g(*a):return git(repo,*a).decode().strip()
    assert not g('status','--porcelain')
    assert g('rev-parse','HEAD')==g('rev-parse','final')
    assert g('rev-parse',initial['initial_commit']+'^{tree}')==initial['tree']
    changed=g('log','--format=','--name-only',initial['initial_commit']+'..final').splitlines()
    assert not set(changed)-{x for x in changed if x.startswith('models/') or x in ['','RESEARCH.md','FINAL.md']}
    commits=g('rev-list','final').splitlines()
    results=[]
    for r in sorted((repo/'runs').glob('*/recipe.json')):
        r=r.parent
        recipe=load(r/'recipe.json')
        s=load(r/'status.json')
        epoch=[json.loads(l) for l in (r/'epochs.jsonl').read_text().splitlines()]
        assert [e['epoch'] for e in epoch]==list(range(1,s['epoch']+1))
        assert all(e['global_step']==190*e['epoch'] for e in epoch)
        h=recipe['source']['git_commit']
        assert h in commits
        assert recipe['source']['git_dirty']==False and not (r/'git-status.txt').read_text().strip()
        entries={k.split('\t',1)[1]:k.split()[2] for k in g('ls-tree','-r',h).splitlines()}
        with tarfile.open(r/'source.tar.gz') as t:
            archived={x.name:blob(t.extractfile(x).read()) for x in t if x.isfile()}
        assert archived==entries,(r,set(archived.items())^set(entries.items()))
        assert all(archived[k]==v for k,v in pinned.items())
        for split,b in order.items():
            assert (r/(split+'_order.txt')).read_bytes()==b
            assert hashlib.sha256(b).hexdigest()==recipe['data'][split+'_order_sha256']
        assert clock['start']<=datetime.datetime.fromisoformat(s['started_at']).timestamp()<clock['proposal_end']
        vr=[e for e in epoch if 'val_psnr_float' in e]
        best=max(vr,key=lambda e:e['val_psnr_float'])
        assert best['epoch']==s['best_epoch']
        row=dict(run=r.name,source=h,epochs=len(epoch),val_passes=len(vr),best_epoch=best['epoch'],loss=recipe['recipe']['loss'],aug=recipe['recipe']['augmentation'])
        dirs=[d.parent for d in r.glob('**/score_manifest.json')]
        for d in dirs:
            m=load(d/'score_manifest.json')
            assert len(m['files'])==80 and {x['name']:x['gt_sha256'] for x in m['files']}==gt
            preds=d/'predictions'
            assert {p.name for p in preds.iterdir()}==set(gt)
            def verify(x):return sha(preds/x['name'])==x['prediction_sha256']
            with concurrent.futures.ThreadPoolExecutor(8) as pool:assert all(pool.map(verify,m['files']))
            inf=load(d/'inference_manifest.json')
            assert inf['checkpoint_sha256']==sha(r/'checkpoints/bestPSNR.pth') and inf['checkpoint_epoch']==best['epoch']
            row['scored_dir']=str(d.relative_to(r))
            row['psnr']=load(d/'newpan_metrics.json')['metrics']['psnr']
        if s['state']=='complete':
            assert len(epoch)==300 and len(dirs)==1 and (r/'COMPLETE').is_file()
            assert load(r/'result.json')['metrics']==s['newpan']==load(r/'score/newpan_metrics.json')['metrics']
        results.append(row)
    out[agent]=dict(head=g('rev-parse','HEAD'),commit_count=len(commits),snapshot_count=len(results),validation_passes=sum(r['val_passes'] for r in results),scores=sum('psnr' in r for r in results),runs=results)
    print(agent,{k:v for k,v in out[agent].items() if k!='runs'})
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
