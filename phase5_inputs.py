"""Create a label-free work list. No filtering on readability or labels."""

import csv, json
from pathlib import Path

out = Path("out/phase5")
p4 = Path("out/phase4")
jobs = {}
for r in csv.DictReader((p4 / "local_manifest.csv").open(encoding="utf8")):
    jobs.setdefault(r["video"], set()).add(int(r["frame"]))
stills = [
    r["file"] for r in json.loads((p4 / "mendeley_catalog.json").read_text("utf8"))
]
for s in Path("data/studio3/labels.jsonl").read_text("utf-8-sig").splitlines():
    row = json.loads(s)
    if row["settings"]["device"] == "scale":
        stills.append("data/studio3/" + row["file"])
assert len(stills) == 668
(out / "inputs.json").write_text(
    json.dumps(
        dict(videos={k: sorted(v) for k, v in jobs.items()}, stills=stills), indent=2
    )
)
