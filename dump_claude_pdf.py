import pymupdf

doc = pymupdf.open('paper/Mjp report claude(1).PDF')
with open('mjp_report_claude_text.txt', 'w', encoding='utf-8') as f:
    for i, page in enumerate(doc):
        f.write(f"\n\n=== PAGE {i+1} ===\n\n")
        f.write(page.get_text())

print("Wrote mjp_report_claude_text.txt, length:", len(open('mjp_report_claude_text.txt', 'r', encoding='utf-8').read()))
