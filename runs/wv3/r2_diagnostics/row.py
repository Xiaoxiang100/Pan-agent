from pathlib import Path
import sys,json,hashlib
name,flops=sys.argv[1:]
d=Path('runs/wv3')/name
load=lambda f: json.loads((d/f).read_text())
s=load('status.json')
assert s['state']=='complete'
r=load('result.json')
i=load('score/inference_manifest.json')
c=load('recipe.json')
assert not c['source']['git_dirty'] and c['recipe']['augmentation']=='none'
assert c['data']==json.loads((d.parent/'pan600/recipe.json').read_text())['data']
p=d/'checkpoints'/r['checkpoint']
sha=hashlib.sha256(p.read_bytes()).hexdigest()
assert i['checkpoint_sha256']==sha and i['images']==r['images']==200
assert i['checkpoint_epoch']==s['best_epoch']==r['checkpoint_epoch']
a=[json.loads(x) for x in (d/'epochs.jsonl').read_text().splitlines()]
assert len(a)==s['epochs'] and a[-1]['global_step']==538*len(a)
print(f"""
#### {name} 实测

| 运行 | epoch | PSNR ↑ | SSIM ↑ | SAM rad ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| {name} | {s['best_epoch']} | """+' | '.join(f"{r['metrics'][k]:.9f}" for k in ['psnr','ssim','sam_rad','ergas','scc','q'])+" |")
print(f"""
`{s['model']}`，{s['parameters']:,} 参数，{flops} GFLOPs。训练计时合计 {sum(x['seconds'] for x in a):.2f} s，程序墙钟 {s['wall_seconds']} s，峰值 allocated / reserved {s['peak_cuda_allocated_mib']} / {s['peak_cuda_reserved_mib']} MiB。干净提交 `{c['source']['git_commit']}`，权重 `{p}`，核对推理清单 SHA-256 为 `{sha}`。
""")
print("浮点验证（轮次 / dB）为 "+'、'.join(f"{x['epoch']} / {x['val_psnr_float']:.6f}" for x in a if x['epoch'] in {55,100,150,200,250,300,400,500,550,s['best_epoch'],len(a)-10,len(a)-5,len(a)})+"。")
