with open("doc1_body_full.txt", "r", encoding="utf-8") as f:
    text1 = f.read()

with open("doc2_cover_full.txt", "r", encoding="utf-8") as f:
    text2 = f.read()

print("doc1 length:", len(text1))
print("doc2 length:", len(text2))
