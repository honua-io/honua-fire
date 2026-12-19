"""One page over the attempts logs and ledgers of honua-fire workspaces.
usage: telemetry_page.py OUT.html WORKSPACE [WORKSPACE...] [--watch SECONDS]     (python3 -I; standard library only)
Each WORKSPACE is a study folder holding attempts.jsonl (and ledger.jsonl). With --watch the page is rewritten every SECONDS
and reloads itself in the browser."""
import html, json, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
STEPS = ["declare", "check_fit", "check_run", "canary", "evaluate", "bundle", "replay", "report", "check_report"]
def lines(p): return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []
def e(x): return html.escape(str(x))
def table(head, rows): return "<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td class='{c}'>{v}</td>" for v, c in r) + "</tr>" for r in rows) + "</table>"
def page(workspaces, refresh):
    studies, allA, prior, questions = [], [], Counter(), []; cands, cstat, cbasis, cfind = [], Counter(), Counter(), Counter()
    for w in workspaces:
        A = lines(w / "attempts.jsonl"); L = lines(w / "ledger.jsonl"); allA += [(w.name, a) for a in A]
        for x in L:
            c = (x.get("payload") or {}).get("contract") if x.get("kind") == "declare" else None
            if c:
                parts = (c.get("prior_work") or {}).get("parts") or []
                for q in parts: prior[q["verdict"]] += 1
                questions.append((w.name, c.get("question", ""), "synthetic, no search required" if c.get("synthetic") and not parts else "; ".join(f"{q['verdict']}: {q['part']}" + (f" [{', '.join(q.get('entries') or [])}]" if q.get("entries") else "") for q in parts) or "none"))
        for x in lines(w / "candidates.jsonl"):
            fc = Counter(f["candidate"] for f in x["findings"])
            for c in x["set"]["candidates"]:
                cands.append((w.name, c["rank"] if c["rank"] is not None else 99, c["status"], c["basis"], c["question"], ", ".join(c["grew_from"]), ", ".join(c["sources"]), c["note"], fc[c["id"]])); cstat[c["status"]] += 1; cbasis[c["basis"]] += 1
            for f in x["findings"]: cfind[f["code"]] += 1
        last = A[-1] if A else None; verdicts = [a["verdict"] for a in A if a["step"] == "evaluate" and a["verdict"]]
        furthest = max((STEPS.index(a["step"]) for a in A if a["result"] != "refused" and a["step"] in STEPS), default=-1)
        studies.append((w.name, len(A), sum(a["result"] == "refused" for a in A), sum(a["result"] == "flagged" for a in A), STEPS[furthest] if furthest >= 0 else "none", ", ".join(verdicts) or "none yet", sum(x.get("kind") == "look" for x in L), (last or {}).get("at", "")[:19].replace("T", " "), last))
    n = len(allA); by = {s: Counter() for s in STEPS}; secs = Counter()
    for _, a in allA: by.setdefault(a["step"], Counter())[a["result"]] += 1; secs[a["step"]] += a["seconds"]
    refusals = Counter((a["step"], a["error"], (a["message"] or "")[:110]) for _, a in allA if a["result"] == "refused")
    failed = Counter(c for _, a in allA for c in a["failed_checks"]); verdicts = Counter(a["verdict"] for _, a in allA if a["step"] == "evaluate" and a["verdict"])
    reached = [sum(1 for w in workspaces if any(a["step"] == s and a["result"] != "refused" for a in lines(w / "attempts.jsonl"))) for s in STEPS]
    out = [f"<!doctype html><meta charset=utf-8><title>Agent runs</title>" + (f"<meta http-equiv=refresh content={int(refresh)}>" if refresh else "") + """<style>
body{font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}p.sub{color:#555;margin:0 0 16px}
table{border-collapse:collapse;width:100%;background:#fff}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e3e3e3;vertical-align:top}
th{font-weight:600;background:#f1f1f1}td.n{text-align:right;font-variant-numeric:tabular-nums}td.bad{color:#a11;text-align:right;font-weight:600}td.warn{color:#8a5a00;text-align:right;font-weight:600}td.m{font:13px ui-monospace,monospace;color:#333}
.tiles{display:flex;gap:12px;flex-wrap:wrap}.tile{background:#fff;border:1px solid #e3e3e3;border-radius:6px;padding:10px 14px;min-width:120px}.tile b{display:block;font-size:22px}
</style>""", f"<h1>Agent runs</h1><p class=sub>{len(workspaces)} studies, written {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC. Source: each study's attempts log (advisory) and ledger.</p>",
           "<div class=tiles>" + "".join(f"<div class=tile><b>{v}</b>{e(k)}</div>" for k, v in (("steps tried", n), ("refused", sum(a["result"] == "refused" for _, a in allA)), ("flagged", sum(a["result"] == "flagged" for _, a in allA)), ("studies with a verdict", sum(1 for s in studies if s[5] != "none yet")))) + "</div>",
           "<h2>Candidate questions</h2>" + (table(["Proposed", "Survivors", "Replications", "Dropped", "Grown from a gap", "From a contradiction", "From a narrow-scope claim", "Other", "Grounding findings"], [[(len(cands), "n"), (cstat["survivor"], "n"), (cstat["replication"], "n"), (cstat["dropped"], "n"), (cbasis["gap"], "n"), (cbasis["contradiction"], "n"), (cbasis["narrow_scope"], "n"), (cbasis["other"], "n"), (e(", ".join(f"{k} {v}" for k, v in sorted(cfind.items())) or "none"), "")]]) + table(["Study", "Rank", "Status", "Basis", "Question", "Grew from", "Data", "Note", "Findings"], [[(e(c[0]), ""), ("" if c[1] == 99 else c[1], "n"), (e(c[2]), ""), (e(c[3]), ""), (e(c[4][:220]), ""), (e(c[5]), "m"), (e(c[6]), "m"), (e(c[7][:160]), ""), (c[8] or "", "bad")] for c in sorted(cands, key=lambda c: (c[0], c[1]))]) if cands else "<p class=sub>No candidate list proposed yet.</p>"),
           "<h2>Was the question already answered in print?</h2>" + (table(["Prior-work verdict", "Question parts"], [[(e(k), ""), (c, "n")] for k, c in prior.most_common()]) if prior else "<p class=sub>No declared question carries a prior-work search yet.</p>") + (table(["Study", "Question", "Parts and verdicts (register entries cited)"], [[(e(a), ""), (e(b[:200]), ""), (e(c[:400]), "m")] for a, b, c in questions]) if questions else ""),
           "<h2>Where studies get to</h2>" + table(["Step", "Studies that got through it", "Passed", "Flagged", "Refused", "Seconds in step"], [[(e(s), ""), (r, "n"), (by[s]["ok"], "n"), (by[s]["flagged"] or "", "warn"), (by[s]["refused"] or "", "bad"), (f"{secs[s]:.1f}", "n")] for s, r in zip(STEPS, reached)]),
           "<h2>Why steps were refused</h2>" + (table(["Step", "Reason", "Message", "Times"], [[(e(s), ""), (e(err), ""), (e(msg), "m"), (c, "n")] for (s, err, msg), c in refusals.most_common(25)]) if refusals else "<p class=sub>No refusals recorded.</p>"),
           "<h2>Checks that failed</h2>" + (table(["Check", "Times"], [[(e(k), ""), (c, "n")] for k, c in failed.most_common(25)]) if failed else "<p class=sub>No failed checks recorded.</p>"),
           "<h2>Verdicts</h2>" + (table(["Verdict", "Evaluations"], [[(e(k), ""), (c, "n")] for k, c in verdicts.most_common()]) if verdicts else "<p class=sub>No evaluation yet.</p>"),
           "<h2>Studies</h2>" + table(["Study", "Steps tried", "Refused", "Flagged", "Furthest step", "Verdicts", "Looks in ledger", "Last activity (UTC)", "Last step"], [[(e(s[0]), ""), (s[1], "n"), (s[2] or "", "bad"), (s[3] or "", "warn"), (e(s[4]), ""), (e(s[5]), ""), (s[6], "n"), (e(s[7]), ""), (e(f"{s[8]['step']}: {s[8]['result']}" if s[8] else ""), "")] for s in sorted(studies, key=lambda s: s[7], reverse=True)])]
    return "\n".join(out)
if __name__ == "__main__":
    a = sys.argv[1:]; watch = float(a[a.index("--watch") + 1]) if "--watch" in a else 0
    if watch: i = a.index("--watch"); a = a[:i] + a[i + 2:]
    out, ws = Path(a[0]), [Path(p) for p in a[1:]]
    while True:
        out.write_text(page(ws, watch))
        if not watch: break
        time.sleep(watch)
