"""Populate empty export caches for PPT readers and validate native series against saved cell values."""
from pathlib import Path
import re,sys,zipfile,xml.etree.ElementTree as E
def workbook(f,fix=False):
    with zipfile.ZipFile(f) as z:
        assert not z.testzip()
        files={n:z.read(n) for n in z.namelist()}
    sheet=E.fromstring(files['xl/worksheets/sheet1.xml'])
    ss=[''.join(s.itertext()) for s in E.fromstring(files['xl/sharedStrings.xml'])]
    cells={c.get('r'):c for c in sheet.iterfind('.//{*}c')}
    assert not any(c.get('t')=='e' for c in cells.values())
    def val(a):
        el=cells[a];v=el.findtext('{*}v')
        return ss[int(v)] if el.get('t')=='s' else v
    assert abs(float(val('G14'))-1.60775097)<1e-7
    assert abs(float(val('G19'))+.502839567)<1e-7
    charts=sorted(n for n in files if re.search('/charts/chart[0-9]+.xml$',n))
    assert len(charts)==2
    for n,(first,last,cols) in zip(charts,[(9,14,'EF'),(19,21,'GH')]):
        c=E.fromstring(files[n])
        ns='{'+c.tag[1:].split('}')[0]+'}'
        E.register_namespace('c',ns[1:-1])
        E.register_namespace('a','http://schemas.openxmlformats.org/drawingml/2006/main')
        cat=c.find('.//{*}catAx')
        if fix:
            for g in list(cat):
                if g.tag.endswith('Gridlines'):cat.remove(g)
            for a in c.findall('.//{*}majorGridlines//{*}srgbClr'):a.set('val','F2F2F2')
            for a in c.findall('.//{*}majorGridlines//{*}prstDash'):a.set('val','solid')
        assert cat.find('{*}majorGridlines') is None
        series=c.findall('.//{*}ser')
        assert len(series)==2
        for i,s in enumerate(series):
            assert s.findtext('{*}tx/{*}v')==['k=5','k=7'][i]
            assert s.find('.//{*}srgbClr').get('val')==['233B50','267665'][i]
            for part,col,kind in [('cat','B','str'),('val',cols[i],'num')]:
                entry=s.find('{*}'+part+'/{*}'+kind+'Ref')
                assert entry.findtext('{*}f')==f'QFES!${col}${first}:${col}${last}'
                cache=entry.find('{*}'+kind+'Cache')
                expected=[val(col+str(k)) for k in range(first,last+1)]
                if fix and not cache.findall('{*}pt'):
                    cache.find('{*}ptCount').set('val',str(len(expected)))
                    for j,value in enumerate(expected):
                        pt=E.SubElement(cache,ns+'pt',idx=str(j))
                        E.SubElement(pt,ns+'v').text=value
                assert expected==[pt.findtext('{*}v') for pt in cache.findall('{*}pt')]
        if fix:files[n]=E.tostring(c,encoding='utf-8',xml_declaration=True)
    if fix:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for n,b in files.items():z.writestr(n,b)
        workbook(f)
if __name__=='__main__':
    workbook(Path(sys.argv[1]),'--fill-empty-cache' in sys.argv)
    print('PASS editable chart bindings, colors, caches and cells')
