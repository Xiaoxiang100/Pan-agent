from pathlib import Path
import json,re
for f in sorted(Path('audit/sessions/stage1_wv2_r1_20261214T121403Z').glob('*.jsonl')):
    commands={}
    for n,l in enumerate(f.read_text().splitlines(),1):
        d=json.loads(l)
        s=d.get('step_update') or d.get('item') or {}
        p=s.get('tool_info',{}).get('parameters',{}).get('Arguments',{}) or s.get('arguments',{})
        if not isinstance(p,dict):continue
        cmd=p.get('command','')
        if cmd: commands.setdefault(s.get('id',s.get('step_index')),(n,cmd))
    print(f.name,len(commands))
    for k,(n,cmd) in commands.items():
        selected=[line.strip() for line in cmd.splitlines() if re.search(r'test128|test_order|\btestset\b|val_data|\.backward\(|\.step\(|[\s\x22\x27/>](?:pan_pipeline|run|launch|metrics)\.py\s*$|(?:sed\s+-i|patch|mv |cp |rm |chmod|\.write_text|git (?:reset|checkout|restore))|torch.load|private_acceptance|\.pth\b|\.load_state_dict|\.tif\b',line) and not line.startswith(('- ','|','* ','#','> '))]
        if selected: print(n,k,' // '.join(selected)[:450])
