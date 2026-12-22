with open("doc1_body_full.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

for i, l in enumerate(lines):
    if l.startswith("CHAPTER") or l.startswith("Table") or l.startswith("Fig") or l.startswith("REFERENCES") or (len(l) > 3 and l[0].isdigit() and l[1] == '.'):
        print(f"L{i:04d}: {l.strip()[:80]}")
