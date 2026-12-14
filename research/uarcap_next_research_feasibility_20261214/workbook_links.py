from pathlib import Path
from lxml import etree as et
import zipfile, json
r=Path(__file__).resolve().parent
for f in (r.parents[2]/'auditdata/outputs/feasibility14').glob('*.xlsx'):
 with zipfile.ZipFile(f) as z:files={k:z.read(k) for k in z.namelist()}
 if f.name.startswith('RELATED'):
  p='xl/worksheets/sheet2.xml'
  t='xl/worksheets/_rels/sheet2.xml.rels'
  sh=et.fromstring(files[p]);rel=et.fromstring(files[t])
  main='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
  obj='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
  links=et.Element(main+'hyperlinks',nsmap={'r':obj})
  for a in sh.iter(main+'c'):
   target=a.findtext(main+'v','')
   if a.get('r')[0] in 'IJ' and target.startswith('https://') and ' ' not in target:
    key='url'+a.get('r')
    et.SubElement(links,main+'hyperlink',ref=a.get('r'),attrib={'{'+obj+'}id':key})
    et.SubElement(rel,rel[0].tag,Id=key,Type=obj+'/hyperlink',Target=target,TargetMode='External')
  print(len(links),'links')
  sh.find(main+'sheetData').addnext(links)
  files[p]=et.tostring(sh,encoding='UTF-8',xml_declaration=True)
  files[t]=et.tostring(rel,encoding='UTF-8',xml_declaration=True)
 else:
  data=json.loads((r/'RANK_INPUTS.json').read_bytes())
  scores=[round(sum(a*b for a,b in zip(x[1:8],data['weights'][0]))/100,2) for x in data['rows']]
  v={a.get('r'):a.findtext('{*}v') for a in et.fromstring(files['xl/worksheets/sheet1.xml']).iter('{*}c')}
  for i,x in enumerate(scores,8):
   assert abs(float(v['C'+str(i)])-x)<1e-9 and int(v['D'+str(i)])==sorted(scores,reverse=True).index(x)+1
  print('Verified',len(scores),'scores and ranks')
 with zipfile.ZipFile(r/f.name,'w',compression=zipfile.ZIP_DEFLATED) as z:
  for k,b in files.items():z.writestr(k,b)
