#!/usr/bin/env python3
"""Cross-check every numeric claim in main.tex against the analysis CSVs.

Collects all numeric cells from analysis/*.csv as floats, scans main.tex for
numeric tokens, and reports those no CSV value can explain. Filters out
identifier digits (Qwen2.5, Llama-3.1, GPT-3.5), layout dimensions, protocol
constants, and DOI strings so the residue is small enough to audit by eye.
"""
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "..", "paper-progress", "progress6", "main.tex")

csv_floats = []

# dataset-level statistics quoted in the manuscript (means, shares) come from
# preprocessed/, not from the analysis outputs
PRE = os.path.join(HERE, "..", "preprocessed")
for name in ("amazon", "yelp", "movielens"):
    path = os.path.join(PRE, f"{name}_1500.csv")
    if not os.path.exists(path):
        continue
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    ratings = [float(r["rating"]) for r in rows]
    n = len(ratings)
    csv_floats += [n, sum(ratings) / n, sum(1 for x in ratings if x in (3, 4)) / n,
                   sum(1 for x in ratings if x in (4, 5)) / n,
                   sum(1 for x in ratings if x == 1) / n, sum(1 for x in ratings if x == 5) / n]

for path in sorted(glob.glob(os.path.join(HERE, "*.csv"))):
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            for cell in row:
                cell = cell.strip().replace("\u2212", "-")
                if re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", cell):
                    csv_floats.append(float(cell))

def explained(value, decimals):
    tol = 0.5 * 10 ** (-decimals) + 1e-12
    return any(abs(f - value) <= tol for f in csv_floats)

src = open(TEX, encoding="utf-8").read()
for pat in (r"\\cite\{[^}]*\}", r"\\ref\{[^}]*\}", r"\\label\{[^}]*\}",
            r"\\bibitem\{[^}]*\}", r"\\url\{[^}]*\}", r"\\doi\{[^}]*\}",
            r"\\includegraphics(\[[^]]*\])?\{[^}]*\}"):
    src = re.sub(pat, " ", src)

PROTOCOL = {37500, 22500, 15000, 5000, 125000, 3000, 1500, 1494, 1490, 1499,
            4000, 42, 50, 32, 100, 300, 30, 10, 5, 3, 2, 1}
TOKEN = re.compile(
    r"(?P<sci>(?P<sc>\d+(?:\.\d+)?)\s*\\times\s*10\^\{?\s*(?P<se>-?\d+)\s*\}?)"
    r"|(?P<num>[-+\u2212]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+\u2212]?\d+\.\d+)"
)
MODEL = re.compile(r"(Qwen2\.5|Llama|LLaMA|GPT|Dolphin|Mistral|v)[\w.\-]*$")

unmatched = []
for lineno, line in enumerate(src.split("\n"), 1):
    for m in TOKEN.finditer(line):
        start, end = m.start(), m.end()
        prefix, suffix = line[:start], line[end:]
        if MODEL.search(prefix):
            continue
        if re.match(r"\s*\\,?\s*(cm|pt|mm|em|ex|in|bp|GB)\b", suffix):
            continue
        ctx = line[max(0, start - 45): end + 45].replace("\n", " ")

        if m.group("sci"):
            coef = float(m.group("sc"))
            if explained(coef, 1):
                continue
            tag = "sci"
        else:
            raw = m.group("num").replace("\u2212", "-").replace(",", "").lstrip("+")
            # "--0.251" is a range separator, not a negative number
            ambiguous = raw.startswith("-") and prefix.endswith("-")
            if ambiguous:
                raw = raw[1:]
            value = float(raw)
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            is_pct = bool(re.match(r"\s*\\?%", suffix)) or bool(
                re.match(r"(--|\u2013)[-+]?\d+(\.\d+)?\s*\\?%", suffix))
            if is_pct:
                value, decimals = value / 100.0, decimals + 2
            if explained(value, decimals) or (ambiguous and explained(-value, decimals)):
                continue
            if decimals == 0 and abs(value) in PROTOCOL:
                continue
            tag = "pct" if is_pct else f"{decimals}dp"
        if re.search(r"\[\s*[-+\d.,\s]*$", line[:start]) and "]" in suffix[:30]:
            tag = "ci"
        unmatched.append((lineno, m.group(0).strip(), tag, ctx))

print(f"CSV numeric values: {len(csv_floats)}")
print(f"unmatched tokens: {len(unmatched)}\n")
for lineno, tok, tag, ctx in unmatched:
    print(f"L{lineno:<5} {tok:<14} {tag:<5} | {ctx}")
