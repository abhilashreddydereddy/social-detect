import pymupdf
doc = pymupdf.open('paper/Research Paper Writing.pptx')
print("pptx pages/slides:", len(doc))
