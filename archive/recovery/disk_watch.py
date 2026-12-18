"""Local recovery copies for the requested Astra WV3 R2 only. Never starts or stops jobs."""
import os,time,sys,json,tempfile,shutil
from pathlib import Path
os.umask(0o077)
base=Path('/m2v_model/shengyu03/syx/auto_research')
audit=base/'audit/single/astra'
repo=base/'rooms/astra/work/astra'
local=Path(__file__).resolve().parent
session=Path(sys.argv[1]).resolve()
assert session.parent==audit/'sessions' and session.name.startswith('stage3_wv3_r2_')
clock=json.loads((session/'round.json').read_text())['clock']
assert clock['participants']==['astra'] and clock['round']==2
end=clock['hard_end']+600
summary=audit/'handoff'/(session.name+'_summary.json')
def write(path,data):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as out:
        out.write(data); out.flush(); os.fsync(out.fileno())
    tmp.replace(path)
def save(f):
    if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(base):return
    st=f.stat()
    if not 0<st.st_size<128*2**20:return
    dst=local/'mirror'/f.relative_to(base)
    if dst.exists() and (dst.stat().st_mtime_ns,dst.stat().st_size)==(st.st_mtime_ns,st.st_size):return
    data=f.read_bytes()
    if len(data)!=st.st_size or st.st_mtime_ns!=f.stat().st_mtime_ns:return
    if f.suffix=='.json':json.loads(data)
    dst.parent.mkdir(parents=True,exist_ok=True)
    write(dst,data);os.utime(dst,ns=(st.st_atime_ns,st.st_mtime_ns))
while True:
    status=dict(time=time.time(),round=session.name,errors=[],local=str(local),finished=False)
    try:
        f=os.statvfs(base)
        status['free_GiB']=round(f.f_bavail*f.f_frsize/2**30,2)
        if status['free_GiB']<512:status['errors'].append('Shared storage below 512 GiB')
        with tempfile.TemporaryFile(dir=audit) as test:
            test.write(b'0'*4096);test.flush();os.fsync(test.fileno())
    except OSError as e:status['errors'].append(str(e))
    try:
        files=[audit/'orchestrator.json',audit/'round.json',audit/'progress_events.jsonl',base/'PROGRESS-astra.md',summary,*session.glob('*'),*(repo/'reports/wv3').glob('*.md')]
        for run in (repo/'runs/wv3').glob('*/status.json'):
            if run.stat().st_mtime<clock['start']:continue
            files.extend(run.parent.glob('*.json*'))
            files.extend([run.parent/k for k in ('source.tar.gz','checkpoints/bestPSNR.pth','checkpoints/last.pth','train.log','score/score_manifest.json','score/inference_manifest.json')])
        for f in files:
            try:save(f)
            except (OSError,ValueError) as e:status['errors'].append(str(e))
        orch=json.loads((audit/'orchestrator.json').read_text())
        status['state']=orch['state']
        if summary.is_file():
            report=json.loads(summary.read_text())
            status['decision']=report['handoff_decision']
            status['finished']=orch['state']!='running'
        elif not Path('/proc',str(orch['orchestrator_pid'])).exists():
            status['errors'].append('Orchestrator exited without a summary')
    except (OSError,ValueError,KeyError) as e:status['errors'].append(str(e))
    raw=(json.dumps(status,indent=2)+'\n').encode()
    write(local/'status.json',raw)
    try:write(audit/'disk_watch_wv3_r2.json',raw)
    except OSError as e:print(time.ctime(),str(e),flush=True)
    if status['errors']:print(time.ctime(),status['errors'],flush=True)
    if status['finished'] or time.time()>=end:break
    time.sleep(60)
