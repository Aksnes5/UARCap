from pathlib import Path as P
import subprocess as sp,sys,re,hashlib
def g(*args):return sp.check_output(['git',*args]).decode().strip()
def get(name,rev,pat):
 if not re.fullmatch(r'[A-Za-z0-9_]+',name) or not re.fullmatch(r'[0-9a-f]{7,40}',rev):
  raise ValueError('expected a simple snapshot name and commit hex')
 f={}
 for l in g('ls-tree','-r',rev).splitlines():
  a,p=l.split('\t',1)
  if not re.search(pat,p) or not a.startswith('100'):continue
  path=P('../auditdata',name,p)
  if not path.resolve().is_relative_to(P('../auditdata',name).resolve()):
   raise ValueError('path outside snapshot')
  if path.is_file() and g('hash-object','--no-filters',path)==a.split()[-1]:continue
  f[path]=a.split()[-1]
 print(name,len(f),flush=True)
 if not f:return
 ids=list(set(f.values()))
 missing=[l.split()[0] for l in sp.check_output(['git','--no-lazy-fetch','cat-file','--batch-check'],input=('\n'.join(ids)+'\n').encode()).decode().splitlines() if 'missing' in l]
 for i in range(0,len(missing),280):
  sp.run(['git','-c','fetch.negotiationAlgorithm=noop','fetch','-q','--no-write-fetch-head','--no-tags','--no-recurse-submodules','--filter=blob:none','origin',*missing[i:i+280]],check=True)
 proc=sp.Popen(['git','--no-lazy-fetch','cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
 for p,h in f.items():
  proc.stdin.write((h+'\n').encode());proc.stdin.flush()
  n=int(proc.stdout.readline().split()[-1]);b=proc.stdout.read(n);proc.stdout.read(1)
  assert hashlib.sha1(f'blob {n}\0'.encode()+b).hexdigest()==h
  p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':
 if len(sys.argv)>1:get(*sys.argv[1:])
 else:
  get('live','128c4ed',r'^research/uarcap_v3_live_status/.*(?<!\.jpg)(?<!\.png)$')
  get('ready','028e8bc',r'^research/uarcap_(query_guided_selection|v3_offline_.*)/')
  get('base','29ec97d',r'^research/uarcap_query_guided_selection/')
  get('tool','f546e0b',r'^research/uarcap_v3_analysis_toolkit/|^research/uarcap_v3_live_status/[^/]+$')
  get('next','03d2986',r'^research/uarcap_v3_next_research/')
  get('server','1df47f0',r'^research/uarcap_query_guided_selection/.*(py|md)$')
  get('fix','ac3bd52',r'^research/uarcap_query_guided_selection/.*(py|md)$')
