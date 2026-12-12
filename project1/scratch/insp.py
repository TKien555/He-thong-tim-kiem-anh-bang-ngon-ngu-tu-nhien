import docx,sys,re
sys.stdout.reconfigure(encoding='utf-8')
from lxml import etree
d=docx.Document(r'c:\CDCNTT\BTL\Báo cáo CDCNTT.docx')
def s(e):
    x=etree.tostring(e,pretty_print=True).decode()
    return re.sub(r' xmlns:\w+="[^"]+"','',x)
for i in (160,161,162,167,170,171,193,194,195):
    print('=====',i); print(s(d.paragraphs[i]._p)[:1500])
t=d.tables[5]
print(s(t.rows[1]._tr)[:3000])
for t in d.tables[5:8]:
    for r in t.rows: print([c.text for c in r.cells])
