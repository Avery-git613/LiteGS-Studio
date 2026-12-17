"""Repeat on a clean, running local server. No scene edits. Updates the rate comparison variants."""
import argparse
import csv
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("poster_hd", 9, [.25,.53,.62,.62]),
    ("bonsai_hd", 8, [.425,.21,.56,.36]),
    ("dozer_hd", 1, [.34,.38,.46,.53]),
]


def main(port):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/api/"
    out = []
    with client.open(url+"scenes") as r:
        assert all(s["base_gaussians"] == s["orig_gaussians"] for s in json.load(r)["scenes"]
                   if s["scene_id"] in {c[0] for c in CASES})
    for fraction in (.10,.20,.34):
        for sid, view, box in CASES:
            q = dict(scene_id=sid,view_idx=view,box_norm=box,fraction=fraction,tolerance=.3)
            req = urllib.request.Request(url+"refine", json.dumps(q).encode(), {"Content-Type":"application/json"})
            with client.open(req, timeout=180) as r:
                d = json.load(r)
            a,*_,hard = d["choices"]
            c = next(i for i in d["choices"] if i["key"] == d["selected"])
            assert c["bytes"] <= a["bytes"] and c["outside_db"] >= a["outside_db"]-.30001
            assert c["inside_db"] >= a["inside_db"] and view not in d["test_views"]
            assert c["bytes"] == len(client.open(url+f"model/{sid}/rate_c/mesongs").read())
            print(sid, fraction, d["selected"], [(r["key"],r["bytes"],r["inside_db"],r["outside_db"],r.get("test_db")) for r in d["choices"]], flush=True)
            for row in d["choices"]:
                out.append(dict(scene=sid,view=view,box=json.dumps(box),fraction=fraction,tolerance=.3,
                                selected=row["key"]==c["key"],test_count=len(d["test_views"]),
                                **{k:v for k,v in row.items() if k not in ("crop","heat")}))
    with (ROOT/"assets/adaptive.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8080)
    main(parser.parse_args().port)
