from replay import *
import subprocess,collections,urllib.parse,zipfile,io,gzip,lzma
g=lambda *args:subprocess.check_output(['git','--no-lazy-fetch',*args]).decode('utf8')
refs={a.split('refs/heads/')[1]:a.split()[0] for a in (d/'heads14.txt').read_text(encoding='utf-8-sig').splitlines()}
pins="bb1ab76 29ec97d dcfa342 1df47f0 4cc1b70 9c1b92d d7c24c2 7254445 94fbe3f 028b168 4b564d0 5b72050 910de35 3459aa7 a47c251 61fbfcb 4037461 af140a2 6004b88 b81d170 0d90679 c31dc82".split()
fixed={s:g('rev-parse',s).strip() for s in pins}
allrefs={**refs,**{'pin/'+s:k for s,k in fixed.items() if k not in refs.values()}}
trees={};objects=collections.defaultdict(list)
for rev in set(allrefs.values()):
 a=[]
 for x in g('-c','core.quotePath=false','ls-tree','-r','-z',rev).strip('\0').split('\0'):
  if not x:continue
  h,f=x.split('\t',1);b=h.split()[-1];a.append((b,f));objects[b].append(f)
 trees[rev]=a
save('RESEARCH_BRANCH_PROVENANCE.json',dict(heads=refs,pins=fixed,tree_counts={k:len(v) for k,v in trees.items()},distinct=len(objects)))
data=('\n'.join(objects)+'\n').encode()
check=subprocess.check_output(['git','--no-lazy-fetch','cat-file','--batch-check'],input=data).decode().splitlines()
size={a.split()[0]:int(a.split()[2]) for a in check if ' blob ' in a}
print(len(objects),len(size),sum(size.values())//10**6,flush=True)
print('\n'.join(sorted({f for v in objects.values() for f in v if re.search('videodatainfo|rerank_sentence|top20.*msr|msr.*top20|source_url.*(tsv|csv|json)',f,re.I)}))[:1500],flush=True)
batch=subprocess.Popen(['git','--no-lazy-fetch','cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
status={};manifest=[]
for b,n in size.items():
 if n>65_000_000:continue
 batch.stdin.write((b+'\n').encode());batch.stdin.flush();h=batch.stdout.readline()
 raw=batch.stdout.read(n);batch.stdout.read(1)
 assert hashlib.sha1(b'blob '+str(n).encode()+b'\0'+raw).hexdigest()==b
 f=objects[b][0];s='hashed'
 if raw.startswith(b'version https://git-lfs'):s='LFS'
 else:
  try:
   if f.endswith('.xz'):raw=lzma.decompress(raw);s='xz'
   if f.endswith('.gz'):raw=gzip.decompress(raw);s='gz'
   if f.endswith('.zip'):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
     if sum(m.file_size for m in z.infolist())<500_000_000:assert z.testzip()==None;s='zip'
   if re.search(r'\.json(\.xz|\.gz)?$',f):json.loads(raw);s+=' JSON'
   elif re.search(r'\.(md|txt|csv|py|tsv|tex|jsonl)$|SHA256SUMS',f):raw.decode('utf-8-sig');s+=' text'
   if 'SHA256SUMS' in f or 'MANIFEST' in f:manifest.append((b,f,len(raw.splitlines())))
  except Exception as e:s+=' pointer-text' if raw.startswith(b'/home/') else ' '+type(e).__name__
 status[b]=s
batch.stdin.close();batch.wait()
print(collections.Counter(status.values()))
save('MANIFEST_READS.json',manifest)
with (out/'ALL_RESEARCH_ASSET_INDEX.csv').open('w',encoding='utf-8-sig',newline='') as fp:
 w=csv.writer(fp,lineterminator='\n');w.writerow('branch commit_sha path github_url blob_sha file_type scientific_topic experiment_status protocol_version data_split model_identity usable_for_analysis evidence_priority inspection'.split())
 for br,rev in allrefs.items():
  for b,f in trees[rev]:
   x=f.lower(); ext=P(x).suffix; s=status.get(b,'size limit' if b in size else 'tree only')
   level='D' if re.search('next_research|candidate|optional_experiment',x) else 'B' if re.search('audit|analysis_toolkit|offline_development|diagnostic|statistics',x) else 'C' if ext in ['.py','.sh','.yaml'] or re.search('protocol|dag|config',x) else 'A' if re.search('predic|result|metric|receip|retrieval|top20|live_status|manifest|scores',x) else 'E' if ext in ['.md','.tex','.pdf','.pptx','.docx'] else 'F'
   phase=re.search(r'\bp\d+[ab]?(?=__|\b)',x.replace('/',' '));sp=re.search('test2690|dev300|test2990|msvd|vidhalluc',x)
   w.writerow([br,rev,f,'https://github.com/Aksnes5/UARCap/blob/'+rev+'/'+urllib.parse.quote(f),b,ext or 'other',phase[0] if phase else f.split('/')[int(f.startswith('research/'))],('certified artifacts' if 'public_artifacts/' in x and rev==fixed['bb1ab76'] else 'prototype' if level=='D' else 'review status before reuse'), 'V3' if 'uarcap_v3' in x or 'query_guided' in x else 'see commit',sp[0] if sp else 'mixed/unknown','0bb883f8' if 'public_artifacts/' in x and rev==fixed['bb1ab76'] else 'unbound','review' if s.startswith(('hashed','xz','gz','zip')) else 'no',level,s])
