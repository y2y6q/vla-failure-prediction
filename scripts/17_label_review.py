"""Second-reviewer check of the failure-type labels (docs/plan_2026-11-27.md, step 2).

`page`: a local web page that shows each failure's 6-frame image from 07b (front and wrist camera at 6 times) and the
four category definitions, and nothing else: no rule label, no first-pass label, no run or group name. The failures of
all given runs are shuffled together (fixed seed) and renamed item_001, item_002, ... The reviewer picks one category
per item (and may add a note); the choices are kept in the browser (localStorage) and exported as a CSV.
key.csv maps the items back to run and episode; the page does not read it, and the reviewer should not open it.

    python scripts/17_label_review.py page --runs outputs/smolvla_batch_<ts> ... --out outputs/label_review
    # open outputs/label_review/index.html in a browser; "导出 CSV" saves label_review_<reviewer>.csv

`agree`: the exported CSV against the labels already in the repo, per item:
    first   = the first visual pass (data/labels/<run>_review.csv reviewer_category; rows the CSV marks as not blind
              are counted too, the md says how many),
    final   = 08's final_category (rule, or the adjudicated category where the first pass and the rule disagreed),
and the second reviewer vs each: agreement, Cohen's kappa, confusion table, and the list of disagreements for the
user to settle (plan: "由你最后裁定").

    python scripts/17_label_review.py agree --key outputs/label_review/key.csv \
        --second outputs/label_review/label_review_<reviewer>.csv --out outputs/label_review/agreement
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CATS = ["Missed Grasp", "Dropped Object", "Wrong Placement", "Other/Unclear"]
SHUFFLE_SEED = 20261127

DEFINITIONS = [
    ("Missed Grasp", "没抓到碗",
     "夹爪从来没有稳稳地夹住碗并把它抬起来：合拢时两指之间是空的，或者夹住的是别的东西（例如盘子边）。"),
    ("Dropped Object", "掉落",
     "碗被夹住并抬起来了，但在到达盘子上方之前掉了（打滑或夹爪张开），碗落在盘子以外的地方。"),
    ("Wrong Placement", "放错位置",
     "碗被夹住、搬到盘子上方后夹爪张开，但碗没有稳稳地落在盘子上（例如搭在盘沿上、偏到盘子旁边）。"
     "放下后又被重新夹起来的，也算这一类。"),
    ("Other/Unclear", "其他 / 看不清",
     "不属于以上三类，或者从这 6 帧里判断不了（例如超时时碗还被夹在空中，看不出之前有没有松开过）。"),
]


def failures_of(run: Path) -> list[int]:
    s = json.loads((run / "batch_summary.json").read_text(encoding="utf-8"))
    eps = sorted(int(e) for e in s["failed_episodes"])
    missing = [e for e in eps if not (run / "failures" / f"episode_{e:03d}.jpg").exists()]
    if missing:
        raise SystemExit(f"{run}: no failures/episode_XXX.jpg for episodes {missing}")
    return eps


def page(a: argparse.Namespace) -> None:
    items = [(run, ep) for run in a.runs for ep in failures_of(run)]
    random.Random(SHUFFLE_SEED).shuffle(items)
    img = a.out / "img"
    if img.exists():
        shutil.rmtree(img)
    img.mkdir(parents=True)
    rows = []
    for i, (run, ep) in enumerate(items, 1):
        item = f"item_{i:03d}"
        shutil.copyfile(run / "failures" / f"episode_{ep:03d}.jpg", img / f"{item}.jpg")
        rows.append({"item": item, "run": run.name, "episode": ep})
    with open(a.out / "key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "run", "episode"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    defs = "\n".join(f"<dt><b>{html.escape(en)}</b>（{html.escape(zh)}）</dt><dd>{html.escape(txt)}</dd>"
                     for en, zh, txt in DEFINITIONS)
    cards = []
    for r in rows:
        opts = "".join(
            f'<label><input type="radio" name="{r["item"]}" value="{html.escape(c)}"> {html.escape(c)}</label>'
            for c in CATS)
        cards.append(f'<section class="card" id="{r["item"]}"><h3>{r["item"]}</h3>'
                     f'<a href="img/{r["item"]}.jpg" target="_blank"><img src="img/{r["item"]}.jpg" '
                     f'alt="{r["item"]}"></a><div class="opts">{opts}</div>'
                     f'<input class="note" name="{r["item"]}_note" placeholder="备注（可不填）"></section>')
    doc = PAGE.replace("__DEFS__", defs).replace("__CARDS__", "\n".join(cards)).replace("__N__", str(len(rows)))
    (a.out / "index.html").write_text(doc, encoding="utf-8")
    print(f"{len(rows)} items from {len(a.runs)} runs -> {a.out / 'index.html'}")


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>失败类型复核</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 20px;z-index:2;
 display:flex;gap:16px;align-items:center;flex-wrap:wrap}
main{max-width:1240px;margin:0 auto;padding:16px 20px}
dl{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 18px}
dt{margin-top:8px} dd{margin:2px 0 6px 0}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;margin:18px 0;padding:10px 14px}
.card.done{border-color:#7a9}
.card img{width:100%;height:auto;display:block}
.opts{display:flex;gap:18px;flex-wrap:wrap;margin:10px 0 6px}
.opts label{cursor:pointer}
.note{width:100%;box-sizing:border-box;padding:5px}
button{padding:6px 14px;font-size:14px}
</style></head><body>
<header>
 <b>失败类型复核</b>
 <span>审核人 <input id="reviewer" size="10" placeholder="名字"></span>
 <span id="progress"></span>
 <button id="export">导出 CSV</button>
 <button id="next">跳到下一条未标</button>
</header>
<main>
<p>下面 __N__ 张图，每张是一条<b>失败</b>的 episode（任务：把盘子旁边的黑碗拿起来放到盘子上；280 步内没成功就算失败）。
上排是正面相机，下排是手腕相机，从左到右是 6 个时刻。每条选一个类别；选择会自动保存在这个浏览器里，全部选完后点"导出 CSV"。
点图片可以放大。请不要打开同一文件夹里的 key.csv。</p>
<dl>__DEFS__</dl>
__CARDS__
</main>
<script>
const KEY = "vla_label_review_v1";
const state = JSON.parse(localStorage.getItem(KEY) || "{}");
const cards = [...document.querySelectorAll(".card")];
function save(){ localStorage.setItem(KEY, JSON.stringify(state)); update(); }
function update(){
  let n = 0;
  for (const c of cards){ const ok = !!(state[c.id] && state[c.id].cat); c.classList.toggle("done", ok); n += ok; }
  document.getElementById("progress").textContent = `已选 ${n} / ${cards.length}`;
}
for (const c of cards){
  const s = state[c.id] || {};
  for (const r of c.querySelectorAll("input[type=radio]")){
    if (r.value === s.cat) r.checked = true;
    r.addEventListener("change", () => { state[c.id] = {...(state[c.id]||{}), cat: r.value}; save(); });
  }
  const note = c.querySelector(".note");
  note.value = s.note || "";
  note.addEventListener("input", () => { state[c.id] = {...(state[c.id]||{}), note: note.value}; save(); });
}
const rv = document.getElementById("reviewer");
rv.value = state.__reviewer || "";
rv.addEventListener("input", () => { state.__reviewer = rv.value; save(); });
document.getElementById("next").onclick = () => {
  const c = cards.find(c => !(state[c.id] && state[c.id].cat));
  if (c) c.scrollIntoView({behavior: "smooth"});
};
document.getElementById("export").onclick = () => {
  const who = (rv.value || "").trim();
  if (!who){ alert("请先填审核人名字"); return; }
  const q = v => '"' + String(v || "").replace(/"/g, '""') + '"';
  const lines = ["item,category,note,reviewer"];
  for (const c of cards){ const s = state[c.id] || {}; lines.push([c.id, s.cat, s.note, who].map(q).join(",")); }
  const blob = new Blob(["\\ufeff" + lines.join("\\n") + "\\n"], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "label_review_" + who.replace(/[^A-Za-z0-9_-]+/g, "_") + ".csv";
  a.click();
};
update();
</script></body></html>
"""


def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in pairs) / n
    cx, cy = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(cx[c] * cy[c] for c in set(cx) | set(cy)) / n / n
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agree(a: argparse.Namespace) -> None:
    key = {r["item"]: r for r in csv.DictReader(open(a.key, encoding="utf-8"))}
    second = {r["item"]: r for r in csv.DictReader(open(a.second, encoding="utf-8-sig"))}
    if set(second) != set(key):
        raise SystemExit(f"items differ: only in key {sorted(set(key) - set(second))[:5]}, "
                         f"only in CSV {sorted(set(second) - set(key))[:5]}")
    bad = [i for i, r in second.items() if r["category"] not in CATS]
    if bad:
        raise SystemExit(f"{len(bad)} items without one of the four categories, e.g. {bad[:5]}")
    runs_dir = a.key.resolve().parents[1]
    first_cache, final_cache = {}, {}
    rows = []
    for item in sorted(key):
        run, ep = key[item]["run"], int(key[item]["episode"])
        if run not in first_cache:
            p = REPO / "data" / "labels" / f"{run}_review.csv"
            first_cache[run] = ({int(r["episode"]): r for r in csv.DictReader(open(p, encoding="utf-8"))}
                                if p.exists() else {})
            ft = runs_dir / run / "failure_types.csv"
            if not ft.exists():
                raise SystemExit(f"{ft} missing: run 08 on {run} first")
            final_cache[run] = {int(r["episode"]): r for r in csv.DictReader(open(ft, encoding="utf-8"))}
        f = first_cache[run].get(ep)
        fin = final_cache[run].get(ep)
        if fin is None:
            raise SystemExit(f"{run} episode {ep} not in failure_types.csv")
        rows.append({"item": item, "run": run, "episode": ep, "second": second[item]["category"],
                     "second_note": second[item].get("note", ""), "reviewer": second[item].get("reviewer", ""),
                     "first": f["reviewer_category"] if f else "", "first_reviewer": f.get("reviewer", "") if f else "",
                     "rule": fin["auto_category"], "final": fin["final_category"]})

    out = {}
    for ref in ["first", "final", "rule"]:
        pairs = [(r["second"], r[ref]) for r in rows if r[ref]]
        conf = {x: {y: sum(1 for p in pairs if p == (x, y)) for y in CATS} for x in CATS}
        out[ref] = {"n": len(pairs), "agree": sum(x == y for x, y in pairs), "kappa": kappa(pairs), "confusion": conf}
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "items.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (a.out / "agreement.json").write_text(json.dumps({"second": a.second.as_posix(), **out}, indent=2) + "\n")
    L = [f"第二审核人：{', '.join(sorted({r['reviewer'] for r in rows}))}；共 {len(rows)} 条失败。", "",
         "| 对照 | 条数 | 一致 | 一致率 | Cohen's kappa |", "|---|---|---|---|---|"]
    names = {"first": "Claude 第一遍看图", "final": "最终标签（规则，不一致处经加密帧裁定）", "rule": "08 状态规则"}
    for ref, v in out.items():
        L.append(f"| {names[ref]} | {v['n']} | {v['agree']} | {100 * v['agree'] / max(v['n'], 1):.1f}% "
                 f"| {v['kappa']:.2f} |")
    L += ["", "第二审核人（行）对最终标签（列）：", "", "| | " + " | ".join(CATS) + " |", "|" + "---|" * (len(CATS) + 1)]
    for x in CATS:
        L.append(f"| {x} | " + " | ".join(str(out['final']['confusion'][x][y]) for y in CATS) + " |")
    dis = [r for r in rows if r["second"] != r["final"]]
    L += ["", f"和最终标签不一致的 {len(dis)} 条（待裁定）：", "",
          "| item | 运行 | episode | 第二审核人 | 最终 | Claude 第一遍 | 规则 | 第二审核人备注 |", "|---|---|---|---|---|---|---|---|"]
    for r in dis:
        L.append(f"| {r['item']} | {r['run']} | {r['episode']} | {r['second']} | {r['final']} | {r['first']} "
                 f"| {r['rule']} | {r['second_note']} |")
    not_blind = sum(1 for r in rows if r["first"] and "not blind" in r["first_reviewer"].lower())
    L += ["", f"Claude 第一遍看图里，标明不是盲看的有 {not_blind} 条（看过 08 的自动分类之后才看图）。"]
    (a.out / "agreement.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("page")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("agree")
    g.add_argument("--key", type=Path, required=True)
    g.add_argument("--second", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"page": page, "agree": agree}[a.cmd](a)


if __name__ == "__main__":
    main()
