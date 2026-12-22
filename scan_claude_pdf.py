with open('mjp_report_claude_text.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for idx, line in enumerate(lines):
    line_s = line.strip()
    if any(line_s.startswith(f"{i}.") for i in range(1, 10)) or "Chapter" in line_s or "CHAPTER" in line_s or "Architecture" in line_s or "System Design" in line_s:
        print(f"L{idx:04d}: {line_s[:100]}")
