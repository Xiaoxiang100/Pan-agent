#!/usr/bin/env python3
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import csv,json,hashlib,statistics,sys,subprocess,shutil,tarfile
import numpy as np
from PIL import Image
base=Path.cwd()
root=base.parents[1]
hist=root/'work/astra/runs'
dest=base/'summary'
dest.mkdir(exist_ok=True)
metrics=('psnr','ssim','sam_rad','ergas','scc','q')
sys.path.insert(0,str(base/'repo/newpan'))
from metrics import psnr
read=lambda path: json.loads(path.read_text())
sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
paper='https://ojs.aaai.org/index.php/AAAI/article/download/38933/42895#page=6'
paper_rows={'wv2':[42.3120,0.9733,0.0209,0.8888], 'gf2':[47.9932,0.9902,0.0098,0.5126], 'wv3':[31.2311,0.9305,0.0687,2.8950]}
targets={'wv2':42.6,'gf2':48.0,'wv3':31.4}
mix={'wv2':hist/'w23-orbit8-mix','gf2':hist/'gf2/short01','wv3':hist/'wv3/main600'}
known={'wv2':80,'gf2':200,'wv3':200}
def review(ds,path,model):
    res=read(path/'result.json')
    rec=read(path/'recipe.json')
    epoch=res['checkpoint_epoch']
    checkpoint=path/'checkpoints/bestPSNR.pth'
    score=path/(('epoch_scores/epoch_%04d'%epoch) if rec.get('resume') else 'score')
    man=read(score/'score_manifest.json')
    inf=read(score/'inference_manifest.json')
    assert (score/'COMPLETE').is_file()
    assert rec['model']==model==inf['model'] and rec.get('dataset','wv2')==ds
    assert rec['parameter_count']==res['parameters'] and res['images']==known[ds]==inf['images']==len(man['files'])
    assert inf['checkpoint_epoch']==epoch and sha(checkpoint)==inf['checkpoint_sha256']
    assert res['metrics']==read(score/'newpan_metrics.json')['metrics']
    data=root/'inputs'/(ds.upper()+'_data')
    for key in ['train','test']:
        assert rec['data'][key+'_order_sha256']==sha(data/(key+'128_order.txt'))
    assert rec['data']['test_order_sha256']==inf['split_order_sha256']
    assert all(sha(base/'repo/newpan'/name)==digest for name,digest in man['source_sha256'].items())
    if model=='tide_orbit8_scene':
        assert res['parameters']==142644 and not rec['source']['git_dirty']
        with tarfile.open(path/'source.tar.gz') as arc:
            relevant=[p for p in (base/'repo').rglob('*.py') if p.relative_to(base/'repo').parts[0] in ('models','newpan','pan_pipeline.py','run.py')]
            for p in relevant:
                assert arc.extractfile(p.relative_to(base/'repo').as_posix()).read()==p.read_bytes(),str(p)
    pairs={}
    for f in man['files']:
        fn=f['name']
        gt=data/'test128/ms'/fn
        pred=score/'predictions'/fn
        assert sha(gt)==f['gt_sha256'] and sha(pred)==f['prediction_sha256']
        with Image.open(gt) as im, Image.open(pred) as out:
            pairs[fn]=float(psnr(np.asarray(out),np.asarray(im)))
    assert len(pairs)==known[ds] and abs(statistics.mean(pairs.values())-res['metrics']['psnr'])<1e-10
    return dict(dataset=ds,model=model,images=res['images'],params=res['parameters'],epoch=epoch,metrics=res['metrics'],result_path=str(path/'result.json'),checkpoint=str(checkpoint),sha256=sha(checkpoint),code_commit=rec['source']['git_commit'],manifest=str(score/'score_manifest.json'),test_order_sha256=inf['split_order_sha256'],per_image_psnr=pairs)
def compare(ds,ref,new):
    changes={key:new['metrics'][key]-ref['metrics'][key] for key in metrics}
    deltas=[v-ref['per_image_psnr'][k] for k,v in new['per_image_psnr'].items()]
    return dict(delta=changes,improved=sum(d>0 for d in deltas),declined=sum(d<0 for d in deltas),median_db=statistics.median(deltas))

def collect(codes):
    scene_main={'wv2':base/'repo/runs/scene_300','gf2':base/'repo_gf2/runs/gf2/scene_300','wv3':hist/'wv3/r2_scene600'}
    scene_short={'gf2':scene_main['gf2'].parent/'scene_short20','wv3':hist/'wv3/r2_short20'}
    all_data={}
    for ds in targets:
        dp=scene_main[ds]
        row=dict(target=targets[ds], paper_mmmamba=dict(zip(metrics,paper_rows[ds])),mix=review(ds,mix[ds],'tide_orbit8_mix'))
        if ds=='wv2':
            row['local_mmmamba']=review(ds,root.parent/'Pan-agent/runs/baseline-mmmamba-300ep','mmmamba')
        if (ds=='wv3' or codes.get(ds)==0) and (dp/'COMPLETE').is_file():
            main=review(ds,dp,'tide_orbit8_scene')
            row['main']=main
            recipe=read(dp/'recipe.json')
            refmain=mix[ds] if ds!='gf2' else hist/'gf2/main300'
            assert recipe['recipe']==read(refmain/'recipe.json')['recipe']
            assert not recipe['resume']
            assert recipe['source']['git_commit']=='820b16f04eda4ba73ad9a581dcf82224bae51eb4' or ds=='wv3'
            row['mix_main_psnr']=read(refmain/'result.json')['metrics']['psnr']
            best=main
            if ds in scene_short and (scene_short[ds]/'COMPLETE').is_file():
                dp2=scene_short[ds]
                short=review(ds,dp2,'tide_orbit8_scene')
                shortrec=read(dp2/'recipe.json')
                assert shortrec['resume']['checkpoint_sha256']==main['sha256']
                rows=[json.loads(l) for l in (dp2/'resume_scores.jsonl').read_text().splitlines()]
                assert len(rows)==min(20,recipe['recipe']['epochs']-main['epoch'])
                assert max(rows,key=lambda r:r['metrics']['psnr'])['sha256']==short['sha256']
                for r in rows:
                    assert r['images']==known[ds] and r['sha256']==sha(dp2/r['checkpoint'])
                    assert r['metrics']==read(dp2/('epoch_scores/epoch_%04d'%r['epoch'])/'newpan_metrics.json')['metrics']
                row['short']=short
                row['resume_epochs']=len(rows)
                best=max([main,short],key=lambda r:r['metrics']['psnr'])
            row['selected']=best
            row['passed']=best['metrics']['psnr']>=targets[ds]
            row['comparison']=compare(ds,row['mix'],best)
            if ds=='wv3':
                assert best['sha256']==sha(base/'reference/wv3/bestPSNR.pth')=='c1aa197cd1682f58641e8e3f1f47b71ca6647325880c88a13b040d26506b9aff'
                assert read(scene_short[ds]/'rescoring/r2_verify591/newpan_metrics.json')['metrics']==best['metrics']
        all_data[ds]=row
        print(ds, row.get('selected',{}).get('metrics'),row.get('comparison','pending'),flush=True)
    return all_data

def write_report(all_data,final):
    lines=['# Astra 三星统一架构验收','',
           '状态为**'+('已完成并通过文件核验**' if final else '进行中，未完成的部分不作结论**')+'。分数是否达标见下表。','',
           '使用 `final-wv3`（`820b16f04eda4ba73ad9a581dcf82224bae51eb4`）的 `tide_orbit8_scene`，142,644 个参数。三颗卫星使用同一架构，分别训练权重。','',
           '| 数据集 | 图数 | 目标 dB | scene dB | 较 mix 的变化 | 较论文 MMMamba 的变化 | 较 mix 提升的图数 | 结论 |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    rows=[]
    digests=[]
    choices=[]
    weights=dest/'weights'
    weights.mkdir(exist_ok=True)
    for ds,row in all_data.items():
        D=ds.upper()
        if 'selected' not in row:
            lines.append(f"| {D} | {known[ds]} | {targets[ds]:.1f} | — | — | — | — | 待完成 |")
            continue
        new=row['selected']
        scores=new['metrics']
        c=row['comparison']
        gap=c['delta']['psnr']
        status=('达标' if row['passed'] else '**未达标**')+('，**较旧版掉点**' if gap<0 else '')
        lines.append(f"| {D} | {known[ds]} | {targets[ds]:.1f} | {scores['psnr']:.6f} | {gap:+.6f} | {scores['psnr']-paper_rows[ds][0]:+.6f} | {c['improved']}/{known[ds]} | {status} |")
        w=weights/f'{D}_tide_orbit8_scene.pth'
        if not w.exists():
            tmp=w.with_suffix('.part')
            shutil.copyfile(new['checkpoint'],tmp)
            tmp.replace(w)
        assert sha(w)==new['sha256']
        digests.append(f"{new['sha256']}  weights/{w.name}")
        choices.append(f"- **{D}** 选中第 {new['epoch']} 轮。[权重副本](weights/{w.name})\n  \n  SHA-256 `{new['sha256']}`  \n  来源 `{new['checkpoint']}`")
    lines+=['','## NewPan 正式成绩及公开对照','',
        '| 数据集 | 模型 | PSNR ↑ | SSIM ↑ | SAM (rad) ↓ | ERGAS ↓ | SCC ↑ | Q ↑ |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for ds,row in all_data.items():
        D=ds.upper()
        for key,title in [('selected','**scene**'),('mix','mix'),('local_mmmamba','MMMamba 本地'),('paper_mmmamba','MMMamba 论文')]:
            if key not in row: continue
            ref=row[key]
            pub=key=='paper_mmmamba'
            values=ref if pub else ref['metrics']
            fmt='.4f' if pub else '.8f'
            cells=[format(values[m],fmt) if m in values else '—' for m in metrics]
            lines.append(f"| {D} | {title} | "+' | '.join(cells)+' |')
            rows.append([D,title.strip('*')]+[values.get(m,'') for m in metrics]+[paper if pub else ref['result_path']])
    lines+=['',f'本地分数取自 test128 全集的正式 NewPan 逐图平均，导出时截断为 uint8。本地 MMMamba 成绩取自项目已有的 WV2 300 轮实测。另列 [MMMamba 论文表 1]({paper}) 的四项公开指标，未报告的 SCC 和 Q 用横线标记。论文值仅作参照。','',
            '## 变化与选权','']
    for ds,row in all_data.items():
        if 'selected' not in row: continue
        delta=row['comparison']['delta']
        worse=[m for m in metrics if delta[m]*(1 if m not in ['sam_rad','ergas'] else -1)<0]
        lines.append(f"- **{ds.upper()}** 主训 scene {row['main']['metrics']['psnr']:.6f} dB，同轮数 mix {row['mix_main_psnr']:.6f} dB。"+(f"从第 {row['main']['epoch']} 轮续训 {row['resume_epochs']} 轮，续训最高 {row['short']['metrics']['psnr']:.6f} dB。" if 'short' in row else '未续训。')+('最终较 mix 退步的指标为 '+', '.join(worse)+'。' if worse else '最终六项均未低于旧版表现。'))
    lines+=['','WV2 和 GF2 各从头训练 300 轮，均为 seed 123、batch 4、AdamW、模型损失、无增强。WV2 不续训。GF2 从主训最佳权重续训最多 20 轮，受 300 轮上限约束，按正式 PSNR 比较主训与每轮续训。WV3 复用既有 600 轮及短续训记录。旧版对照分别为 `w23-orbit8-mix`、`gf2/short01` 和 `wv3/main600`。WV3 的旧版没有追加短续训。','',
            '主训的浮点验证 PSNR 仅用于选权。test128 已参与选权，结论限于此基准和种子。','',
            '## 对齐权重','']+choices+['','在本目录执行 `sha256sum -c SHA256SUMS` 可核对副本。[完整数值和来源](metrics.csv) · [逐图 PSNR 与核验记录](evidence.json)']
    import io
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(['dataset','model',*metrics,'source'])
    writer.writerows(rows)
    save('metrics.csv',buf.getvalue())
    save('SHA256SUMS','\n'.join(digests)+'\n')
    save('evidence.json',json.dumps(all_data,ensure_ascii=False,indent=2)+'\n')
    save('REPORT.md','\n'.join(lines)+'\n')

import os,time,datetime,fcntl,traceback
def save(name,content):
    path=dest/name
    tmp=dest/(name+'.tmp')
    tmp.write_text(content)
    tmp.replace(path)

def progress():
    codes={}
    output=[]
    for ds,path in [('wv2',base/'repo/runs/scene_300'),('gf2',base/'repo_gf2/runs/gf2/scene_300')]:
        codefile=base/(ds+'.exit_code')
        if codefile.exists():
            codes[ds]=int(codefile.read_text())
        short=path.parent/'scene_short20'
        is_short=(short/'status.json').exists()
        file=(short if is_short else path)/'status.json'
        status=read(file) if file.exists() else {}
        state=status.get('state','pending')
        warn='，状态超过 20 分钟未更新，请查日志' if ds not in codes and file.exists() and time.time()-file.stat().st_mtime>1200 else ''
        if state=='complete' and ds not in codes: state='阶段完成，等待后续步骤'
        desc=('短续训' if is_short else '主训')+f" {status.get('epoch',0)}/{status.get('epochs',300)}"
        if 'scored_epochs' in status: desc+=f"，已评分 {status['scored_epochs']} 轮"
        if ds in codes: desc+='，退出码 '+str(codes[ds])
        output.append(f"- **{ds.upper()}** {desc}，{state}{warn}")
    return codes,output

def record(state,output):
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    save('STATUS.md',f'# {state}\n\n北京时间 {stamp}\n\n'+'\n'.join(output)+'\n- **WV3** 已核对历史评分和权重。\n\n[结果汇总](REPORT.md) · [监控日志](monitor.log)\n')
def watch():
    print('monitor started', os.getpid(), flush=True)
    last=None
    failures=0
    while True:
        try:
            codes,output=progress()
            done=len(codes)==2
            if any(codes.values()):
                record('训练异常，请查对应的 runner.log',output)
                if done: return 1
            else:
                record('正在核验' if done else '验收中',output)
            if codes!=last:
                data=collect(codes)
                if done:
                    write_report(data,False)
                    with (dest/'checks.log').open('a') as log:
                        subprocess.run(['bash',str(base/'finish_checks.sh')],cwd=base,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360)
                if done:
                    assert all('selected' in r for r in data.values())
                    verified=json.loads(subprocess.check_output([sys.executable,'-B','verify_result.py'],text=True))
                    for r in verified:
                        s=data[r['dataset']]['selected']
                        assert r['metrics']==s['metrics'] and r['weight_sha256']==s['sha256']
                write_report(data,done)
                print(datetime.datetime.now(),'published',codes,flush=True)
                last=codes
                if done:
                    record('已完成，达标情况见汇总',output)
                    save('COMPLETE',datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
                    return 0
            failures=0
        except Exception:
            traceback.print_exc()
            failures+=1
            record('核验异常，详见日志，将自动重试',locals().get('output',[]))
            if failures>=10:
                record('核验失败，详见监控和核验日志',locals().get('output',[]))
                return 2
        if '--once' in sys.argv: return int(failures>0)
        time.sleep(60)
if __name__=='__main__':
    with (dest/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(watch())

