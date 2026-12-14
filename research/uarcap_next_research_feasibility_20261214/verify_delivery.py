"""Offline structural and numerical verification. Run without -O."""
from pathlib import Path
import hashlib,csv,re,json,zipfile,xml.etree.ElementTree as ET
r=Path(__file__).resolve().parent
assert __debug__
lines=(r/'SHA256SUMS.txt').read_text('utf8').splitlines()
for line in lines:
 h,n=line.split('  ',1)
 assert Path(n).name==n and hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
for f in r.glob('*.md'):
 for link in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):
  assert link.startswith('https://') or (r/link).is_file(),(f,link)
for f in r.glob('*.json'):json.loads(f.read_bytes())
def rows(f):
 with (r/f).open(encoding='utf-8-sig',newline='') as h:yield from csv.DictReader(h)
for f,n in [('CAPTION_REPLAY',324),('VERIFIED_RUNS',108),('ALL_RESEARCH_ASSET_INDEX',139355),('LITERATURE_DATABASE',43),('P3_CHECK',10),('DUAL_DB_ORACLE_PER_QUERY',2690),('SLOT_COVERAGE',320),('EDIT_CEILINGS',36),('RANK_SENSITIVITY',15)]:
 assert sum(1 for a in rows(f+'.csv'))==n,f
assert max(float(a['max_error']) for a in rows('CAPTION_REPLAY.csv'))<2.28e-13
assert (r/'VERIFIED_BIBLIOGRAPHY.bib').read_text('utf8').count('@misc{')==43
a=list(rows('P3_CHECK.csv'));assert sum(float(x['delta'])>0 for x in a)==5 and all(float(x['p'])>.05 and float(x['holm'])>.05 for x in a)
q=list(rows('DUAL_DB_ORACLE_PER_QUERY.csv'))
assert len({v['id'] for v in q})==2690
for k in '1357':
 for x in q:assert abs(float(x[k+'_F_oracle'])-max(float(x[k+'_M']),float(x[k+'_F'])))<1e-8
assert abs(sum(max(0,float(x['FminusM_5'])) for x in q)/len(q)-5.38661253)<1e-7
for f in r.glob('*.xlsx'):
 with zipfile.ZipFile(f) as z:
  assert z.testzip() is None
  for path in z.namelist():
   if path.endswith('.xml'):ET.fromstring(z.read(path))
  for path in [p for p in z.namelist() if re.fullmatch('xl/worksheets/sheet[12].xml',p)]:
   s=ET.fromstring(z.read(path))
   assert s.find('.//{*}pane').get('state')=='frozen'
   assert not any(c.get('t')=='e' for c in s.findall('.//{*}c'))
   if f.name.startswith('CANDIDATE'):
    v={c.get('r'):c.findtext('{*}v') for c in s.findall('.//{*}c')}
    lookup={x['方向']:float(x['用户权重']) for x in rows('RANK_SENSITIVITY.csv')}
    scores=sorted(lookup.values(),reverse=True)
    assert float(v['C5'])==1 and len(list(s.findall('.//{*}f')))==31
    for i in range(8,23):
     t=lookup[v['B'+str(i)]]
     assert abs(float(v['C'+str(i)])-t)<1e-9 and int(v['D'+str(i)])==scores.index(t)+1
   if path.endswith('sheet2.xml'):assert len(list(s.findall('.//{*}hyperlink')))==49
print('OK',len(lines),'SHA256 entries, linked files, counts, replay, paired bounds, spreadsheet scores and ranks')
