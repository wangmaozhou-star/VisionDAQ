"""Read existing audits without rerunning inference or modifying samples."""
from collections import Counter
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent


def rows(file):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["reference"] != "?"]


def main():
    data = rows("out/anshin/comparison.csv")
    print("group n | correct/wrong/empty   opencv crnn svtr fallback")
    for group in dict.fromkeys(r["group"] for r in data):
        sub = [r for r in data if r["group"] == group]
        counts = []
        for method in ("opencv", "crnn", "svtr", "fallback"):
            good = sum(r[method] == r["reference"] for r in sub)
            missing = sum(not r[method] for r in sub)
            counts.append(f"{good}/{len(sub)-good-missing}/{missing}")
        print(group, len(sub), *counts)
    blind = [r for r in data if r["group"] == "blind"]
    audit = rows("out/blind/audit.csv")
    key = lambda r: (r["clip"], r["frame"], r["reference"])
    subset = {key(r): r for r in audit}
    print("blind reasons", Counter(subset[key(r)]["reason"] for r in blind))
    for r in blind:
        if r["opencv"] and r["opencv"] != r["reference"]:
            print(r["clip"], r["frame"], r["reference"], "->", r["opencv"])


if __name__ == "__main__":
    main()
