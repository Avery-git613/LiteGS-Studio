"""Build a self-contained classroom replay from nine real compression trials."""
from pathlib import Path
import argparse
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "litegs/web/static"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/api/"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    trials = []
    summary = ["scene,view,keep_pct,points,roi_points,a_bytes,b_bytes,inside_delta_db,outside_delta_db,full_delta_db"]
    for scene, idx, box in [
        ("poster_hd", 9, [.25, .53, .62, .62]),
        ("bonsai_hd", 8, [.425, .21, .56, .36]),
        ("dozer_hd", 1, [.34, .38, .46, .53]),
    ]:
        for pct in [10, 20, 34]:
            params = dict(scene_id=scene, view_idx=idx, box_norm=box, fraction=pct/100)
            request = urllib.request.Request(url + "roi_trial", json.dumps(params).encode(),
                                             {"Content-Type": "application/json"})
            with client.open(request, timeout=120) as response:
                trial = json.load(response)
            a, b = trial["rows"]
            assert a["kept"] == b["kept"]
            trials.append(dict(params=params, **trial))
            delta = [round(b[k]-a[k], 4) for k in ("inside_db", "outside_db", "full_db")]
            summary.append(",".join(map(str, [scene, idx, pct, a["kept"], trial["selected"],
                                               a["bytes"], b["bytes"], *delta])))
            print(summary[-1], flush=True)

    # Reuse the same plot and measurement formatting as the live workbench.
    ui = (STATIC / "studio.js").read_text("utf-8")
    result_ui = ui[ui.index("function showTrial()"):ui.index("function applyPair()")]
    css = (STATIC / "studio.css").read_text("utf-8")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LiteGS Studio · 实验回放</title>
<style>__CSS__
*{box-sizing:border-box;margin:0}body{padding:2vh 2vw;background:#0e1216}main{max-width:900px;margin:auto}
nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px}nav button{border:1px solid #37414b}
#trial{margin:auto;position:static;width:100%;max-height:none}h1{font-size:21px;margin:0 auto 0 0}
#trial p{font-size:14px}mark{background:#223933;color:#7aeac7;padding:5px 10px;border-radius:5px}
#trialResult h2{margin-top:12px}button.chosen{color:#70e6c2}
</style><main><nav><h1>LiteGS Studio　/　局部保护实验</h1><mark>离线回放 · 9 组预先实测</mark></nav>
<dialog open id="trial"><nav id="scenes"><button class="chosen">海报文字</button><button>盆栽花瓣</button><button>工程车驾驶室</button></nav>
<nav id="rates">保留率 <button class="chosen">10%</button><button>20%</button><button>34%</button></nav>
<div id="trialResult"></div><div class="actions"><button class="btn" onclick="downloadTrial()">下载本组原始记录</button></div>
</dialog></main><script>
const records=__DATA__, $=id=>document.getElementById(id);
let trialData, activeId;
__RESULT__
function select(){
 const index=id=>[...$(id).children].findIndex(el=>el.classList.contains('chosen'));
 trialData=records[3*index('scenes')+index('rates')];activeId=trialData.scene_id;showTrial();
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
 b.parentElement.querySelector('.chosen').classList.remove('chosen'); b.classList.add('chosen');select();
});
select();
</script></html>"""
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    (out / "roi_replay.html").write_text(html.replace("__CSS__", css).replace("__RESULT__", result_ui)
        .replace("__DATA__", json.dumps(trials, separators=(",", ":"))), "utf-8")
    (out / "roi_trials.csv").write_text("\n".join(summary)+"\n", "utf-8")


if __name__ == "__main__":
    main()
