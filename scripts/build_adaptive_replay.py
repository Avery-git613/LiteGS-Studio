"""Capture an independent local run and bundle its real crops and measurements."""
import argparse
import json
from pathlib import Path
import urllib.request
from check_adaptive import CASES, ROOT


def capture(port):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}/api/"
    with client.open(base+"scenes") as response:
        scenes = {s["scene_id"]:s for s in json.load(response)["scenes"]}
    records = []
    for sid, view, box in CASES:
        assert scenes[sid]["base_gaussians"] == scenes[sid]["orig_gaussians"]
        for fraction in (.10,.20,.34):
            params = dict(scene_id=sid, view_idx=view, box_norm=box, fraction=fraction, tolerance=.3)
            req = urllib.request.Request(base+"refine", json.dumps(params).encode(),
                                         {"Content-Type": "application/json"})
            with client.open(req, timeout=180) as response:
                d = json.load(response)
            a = d["choices"][0]
            b = next(r for r in d["choices"] if r["key"] == d["selected"])
            assert b["eligible"] and b["bytes"] <= a["bytes"] and b["outside_db"] >= a["outside_db"] - .30001
            print(sid, fraction, b["inside_db"]-a["inside_db"], flush=True)
            records.append(d)
    return records


def build(records):
    static = ROOT/"litegs/web/static"
    ui = (static/"workspace.js").read_text("utf8")
    studio = (static/"studio.js").read_text("utf8")
    script = ui[ui.index("function showAdaptive()"):ui.index("function applyAdaptive(")]
    script += studio[studio.index("function downloadTrial()"):studio.index("function applyPair()")]
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LiteGS Studio · 限体积回放</title><style>__CSS__
body{overflow:auto;height:auto;padding:3vh 2vw}
#trial{margin:auto;position:static;width:min(990px,96vw);max-height:none}
nav{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:16px}
nav span{margin-left:auto}nav button{border:1px solid #444}
h1{font-size:20px;margin-right:auto}
#trial .online{display:none}
</style><dialog open id="trial">
<nav><h1>LiteGS Studio　/　限体积实验</h1><small>离线回放　独立复测 · 无实时编码</small></nav>
<nav id="cases"><button class="chosen">海报文字</button><button>盆栽花瓣</button><button>工程车驾驶室</button>
<span>基准保留率</span><button class="chosen">10%</button><button>20%</button><button>34%</button></nav>
<div id="trialResult"></div><div class="actions"><button class="btn" onclick="downloadTrial()">下载实验记录</button></div>
</dialog><script>
const records=__DATA__, $=id=>document.getElementById(id);
let trialData,activeId;
__JS__
const options=[...document.querySelectorAll('nav button')];
let scene=0,rate=0;
function load(){
 options.forEach((b,i)=>b.classList.toggle('chosen',i===scene||i===3+rate));
 trialData=records[3*scene+rate];activeId=trialData.params.scene_id;showAdaptive();
}
options.forEach((b,i)=>b.onclick=()=>{if(i<3)scene=i;else rate=i-3;load()});
load();
</script></html>"""
    out = page.replace("__CSS__", (static/"studio.css").read_text("utf8")).replace("__JS__", script)
    (ROOT/"assets/adaptive_replay.html").write_text(
        out.replace("__DATA__", json.dumps(records,separators=(",",":"))), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8080)
    parser.add_argument("--reuse",action="store_true")
    args = parser.parse_args()
    cache = ROOT/"outputs/adaptive_replay.json"
    if not args.reuse:
        cache.write_text(json.dumps(capture(args.port)), "utf8")
    build(json.loads(cache.read_text("utf8")))
