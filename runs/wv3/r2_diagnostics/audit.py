from pathlib import Path
import json,hashlib,sys
read=lambda p: json.loads(p.read_text())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
runs=Path('runs/wv3')
main=runs/'r2_scene600'
resume=runs/'r2_short20'
reference=read(main/'score/score_manifest.json')
gt={f['name']:f['gt_sha256'] for f in reference['files']}
assert len(gt)==200
metrics=['psnr','ssim','sam_rad','ergas','scc','q']
def check(root,packet,e,m,h):
    assert (root/'COMPLETE').is_file()
    assert h==sha(packet)
    i=read(root/'inference_manifest.json')
    assert (i['checkpoint_epoch'],i['checkpoint_sha256'],i['images'])==(e,h,200)
    assert read(root/'newpan_metrics.json')['metrics']==m
    sm=read(root/'score_manifest.json')
    assert sm['source_sha256']==reference['source_sha256']
    assert len(sm['files'])==200
    assert gt=={f['name']:f['gt_sha256'] for f in sm['files']}
    assert all(len(f['prediction_sha256'])==64 for f in sm['files'])
    assert len(list((root/'predictions').glob('*.tif')))==200
best=-1
for path in sorted(runs.iterdir()):
    if not (path/'result.json').exists():continue
    r=read(path/'result.json')
    c=read(path/'recipe.json')
    s=read(path/'status.json')
    assert s['state']=='complete' and (path/'COMPLETE').is_file()
    assert c['data']==read(main/'recipe.json')['data']
    assert c['recipe']['augmentation']=='none' and not c['source']['git_dirty']
    p=path/'checkpoints/bestPSNR.pth'
    h=sha(p)
    check(path/'score',p,r['checkpoint_epoch'],r['metrics'],h)
    print(path.name,r['checkpoint_epoch'],r['metrics']['psnr'],h)
    if r['metrics']['psnr']>best:
        best=r['metrics']['psnr']
        winner=path
assert (resume/'COMPLETE').is_file()
r=read(resume/'result.json')
c=read(resume/'recipe.json')
s=read(resume/'status.json')
print(c['resume'],c['recipe'])
assert c['resume']['checkpoint_sha256']==sha(main/'checkpoints/bestPSNR.pth')
rows=[json.loads(x) for x in (resume/'resume_scores.jsonl').read_text().splitlines()]
epochs=[json.loads(x) for x in (resume/'epochs.jsonl').read_text().splitlines()]
assert len(rows)==len(epochs)==20
assert max(rows,key=lambda x:x['metrics']['psnr'])['metrics']==r['metrics']
res=['','#### r2_short20 逐轮正式成绩','',f"模型 tide_orbit8_scene，142,644 参数，16.402 GFLOPs。干净提交 `{c['source']['git_commit']}`，训练计时合计 {sum(x['seconds'] for x in epochs):.2f} s，含完整逐轮评测的程序墙钟 {s['wall_seconds']} s，显存峰值 allocated / reserved {s['peak_cuda_allocated_mib']} / {s['peak_cuda_reserved_mib']} MiB。下表路径相对 `runs/wv3/r2_short20/checkpoints/`。逐一核对了 20 份 .pth 的 SHA-256、推理清单、200 图评分清单及六项结果，均与 `resume_scores.jsonl` 一致。", '', '| 权重 | LR | 浮点 PSNR | NewPan PSNR | SSIM | SAM rad | ERGAS | SCC | Q | SHA-256 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for e,(row,a) in enumerate(zip(rows,epochs),581):
    assert row['epoch']==a['epoch']==e and row['images']==200
    p=resume/row['checkpoint']
    check(resume/'epoch_scores'/p.stem,p,e,row['metrics'],row['sha256'])
    res.append(f"| `{p.name}` | {a['learning_rate']:.6g} | {a['val_psnr_float']:.7f} | "+' | '.join(f"{row['metrics'][k]:.9f}" for k in metrics)+f" | `{row['sha256']}` |")
(runs/'r2_diagnostics/resume_table.md').write_text('\n'.join(res)+'\n')
print('WINNER',winner,best,sha(winner/'checkpoints/bestPSNR.pth'))
print('improved',sum(x['metrics']['psnr']>read(main/'result.json')['metrics']['psnr'] for x in rows))
