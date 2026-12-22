import pymupdf

doc1 = pymupdf.open('paper/Mjp report claude(1).PDF')
print("--- Mjp report claude(1).PDF ---")
for i in range(min(5, len(doc1))):
    print(f"--- Page {i+1} ---")
    print(doc1[i].get_text()[:300])

doc2 = pymupdf.open('paper/mjp review 1.pdf')
print("--- mjp review 1.pdf ---")
for i in range(min(5, len(doc2))):
    print(f"--- Page {i+1} ---")
    print(doc2[i].get_text()[:300])
