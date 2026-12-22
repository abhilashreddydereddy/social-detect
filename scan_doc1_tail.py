with open("doc1_body_full.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

for i in range(240, len(lines)):
    print(f"L{i:04d}: {lines[i].strip()[:100]}")
