"""Relocate an extracted Pan-agent archive. Only run from restore.sh."""
import os, shutil, sys
from pathlib import Path
assets=Path(sys.argv[1])
root=Path.cwd()
mapping=[
 ('/m2v_intern/shengyu03/syx.before_20261216/', ''),
 ('/m2v_intern/shengyu03/syx/', ''),
 ('/m2v_model/shengyu03/syx/', ''),
 ('/m2v_intern2/shengyu03/syx/', 'intern2'),
 ('/ytech_m2v5_hdd/shengyu03/auto_research_ge26_10/', 'migration/final')]
# Undo storage deduplication before any edits can affect multiple files.
for parent,dirs,files in os.walk(root,followlinks=False):
 for name in files:
  p=Path(parent)/name
  if not p.is_symlink() and p.stat().st_nlink>1:
   tmp=p.with_name(name+'.restore-copy')
   if tmp.exists() or tmp.is_symlink(): raise FileExistsError(tmp)
   shutil.copy2(p,tmp)
   os.replace(tmp,p)
links=[]
for group in ('paired','isowave'):
 for line in (assets/(group+'.links')).read_text().splitlines():
  name,link=line.split(' -> ',1)
  p=root/name
  if os.readlink(p)!=link: raise ValueError(name)
  links.append(p)
  for old,new in mapping:
   if link.startswith(old):
    target=root/new/link[len(old):]
    p.unlink()
    p.symlink_to(os.path.relpath(target,p.parent))
    break
for p in links:
 if not p.exists():
  rel=p.relative_to(root).as_posix()
  if rel.startswith('migration/') and p.name in ('wv2','gf2'):
   target=root/'auto_research/inputs'/(p.name.upper()+'_data')
  elif rel.startswith('auto_research/audit/') and p.name=='wv2':
   target=root/'auto_research/inputs/WV2_data'
  else: continue
  if target.is_dir():
   p.unlink()
   p.symlink_to(os.path.relpath(target,p.parent))
bad=[str(p.relative_to(root)) for p in links if not p.exists()]
if bad: raise RuntimeError(bad)
print(f'Validated {len(links)} links')
