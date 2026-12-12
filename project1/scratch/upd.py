import win32com.client, os
w = win32com.client.DispatchEx('Word.Application')
w.Visible = False
w.DisplayAlerts = 0
doc = w.Documents.Open(r'c:\CDCNTT\BTL\Báo cáo CDCNTT.docx')
doc.Fields.Update()
for t in doc.TablesOfContents: t.Update()
for t in doc.TablesOfFigures: t.Update()
doc.Repaginate()
print('pages', doc.ComputeStatistics(2))
doc.Save()
doc.ExportAsFixedFormat(r'c:\CDCNTT\BTL\project1\scratch\out.pdf', 17)
doc.Close(0)
w.Quit()
