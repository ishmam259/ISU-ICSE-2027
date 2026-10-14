"""Collect a finished T1 (or V1.6 proxy) kernel: download its output, judge every candidate with PLAN V1 §4.3, write
the kernel's NOTES.md and draft EXPERIMENTS.md rows.

  python Scripts/collect_t1.py --kernel farhantahsinkhan/isu-v1-0-targeted --dir V1.0_targeted --id E1.0
  python Scripts/collect_t1.py --kernel nasreenakhter229/isu-v1-6-proxy-7b --dir V1.6_proxy-7b --id E1.6 --no-download

Download uses the kaggle CLI with whatever account the shell has loaded (the kernel owner's). Rows go to
Kernels/<dir>/experiments_rows.md for review; they are never appended to EXPERIMENTS.md automatically.
Keep rule (§4.3.2d): confirmed D+ - D- >= 3, confirmed D- <= 2, >= 2 confirmed D+ genuine. Realism: Tier-0 paired
bootstrap (non-inferior) when a Tier-0 file lists the candidate. Fallbacks <= 5% (§3.3).
"""
import argparse
import datetime
import glob
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
TIER0 = ROOT / "Processed Dataset" / "tier0_v1"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tier0_row(cand):
    """Latest Tier-0 entry for this candidate (Kaggle runs first, then local)."""
    files = sorted(glob.glob(str(TIER0 / "kaggle_*" / "tier0" / "*.json")), reverse=True) + sorted(
        glob.glob(str(TIER0 / "*.json")))
    for f in files:
        c = load(f)["cands"].get(cand)
        if c:
            return c
    return None


def genuine_split(fail_raw, labels_dir):
    """TEAM_UPDATE task 3d: every failing scene -> genuine (the generated answer is wrong vs the label on a feature the
    VLM gets right on the real photo), anti (every flipped feature is one the VLM already got wrong on the real photo),
    or mixed/other. Labels from the base dataset (public_features keys only, normalised like the kit)."""
    out = {"genuine": [], "anti": [], "other": []}
    norm = lambda v: str(v).strip().upper() if v is not None else None
    for r in fail_raw["images"]:
        if not r["failure"]:
            continue
        lab = json.loads((labels_dir / f"{r['image']}.json").read_text())
        flipped = [k for k, ok in r["feature_matches"].items() if not ok]
        real, gen = r["real_prediction"] or {}, r["generated_prediction"] or {}
        truth = {k: norm(lab.get(k)) for k in flipped}
        g = [k for k in flipped if norm(real.get(k)) == truth[k] and norm(gen.get(k)) != truth[k]]
        a = [k for k in flipped if norm(real.get(k)) != truth[k]]
        kind = "genuine" if g else "anti" if len(a) == len(flipped) else "other"
        out[kind].append({"stem": r["image"], "genuine": g, "anti": a, "flipped": flipped})
    return out


def r_win(realism):
    g = dict(realism["generated_vs_real"]["summary"], **realism["generated_vs_real"]["distribution"])
    s = dict(realism["simulated_vs_real"]["summary"], **realism["simulated_vs_real"]["distribution"])
    w = sum((g[k] > s[k]) if d == "higher" else (g[k] < s[k])
            for k, d in realism["metric_directions"].items() if g.get(k) is not None and s.get(k) is not None)
    return w, g


def judge(rep, cand, ref):
    fc = load(rep / f"fail60_candidate_{cand}.json")["failure_raw"]
    fr = load(rep / f"fail60_ref_{ref}.json")["failure_raw"]
    conf = load(rep / f"flips_confirmed_{cand}.json") or load(rep / "flips_confirmed.json")
    sam = load(rep / f"sam_{cand}.json") or load(rep / "sam.json")
    real = load(rep / f"realism60_{cand}.json") or load(rep / "realism60.json")
    clip = load(rep / f"clip60_{cand}.json") or load(rep / "clip60.json")
    mc = load(rep / f"moon60_candidate_{cand}.json")
    mr = load(rep / f"moon60_ref_{ref}.json")
    t0 = tier0_row(cand)
    w, g = r_win(real)
    net, dm, gen = conf["net"], conf["D_minus"], conf["D_plus_genuine"]
    fb = t0["fallback_pct"] if t0 else None
    noninf = (t0["A"]["non_inferior"] and t0["B"]["non_inferior"]) if t0 else None
    keep = net >= 3 and dm <= 2 and gen >= 2 and (fb is None or fb <= 0.05) and noninf is not False
    why = []
    if net < 3:
        why.append(f"net {net:+d} < 3")
    if dm > 2:
        why.append(f"D- {dm} > 2")
    if gen < 2:
        why.append(f"genuine D+ {gen} < 2")
    if fb is not None and fb > 0.05:
        why.append(f"fallback {fb:.0%} > 5%")
    if noninf is False:
        why.append("realism inferior")
    moon = (mc["failure_raw"]["failures"], mr["failure_raw"]["failures"]) if mc and mr else None
    return {
        "cand": cand, "qwen": fc["failures"], "qwen_ref": fr["failures"], "executed": fc["executed"],
        "D_plus": conf["D_plus"], "D_minus": dm, "net": net, "genuine": gen,
        "rows": conf["rows"], "sam": sam["candidate"]["mean"], "sam_ref": sam["ref"]["mean"],
        "sam_le_010": sam["candidate"]["pct_le_0.10"], "sam_over": len(sam.get("per_image_over_ref_plus_0.10", [])),
        "fid": g["fid"], "kid": g["kid_mean"], "r_win": w,
        "clip_off": clip["candidate"]["official_failing"]["mean_cosine_distance"],
        "clip60": clip["candidate"]["fixed_60"]["mean_cosine_distance"],
        "clip60_ref": clip["ref"]["fixed_60"]["mean_cosine_distance"],
        "moon": moon, "fallback": fb, "dkid": t0["all"]["dkid"] if t0 else None,
        "s_img": t0["s_per_img"] if t0 else None,
        "keep": keep, "why": why,
    }


def proxy_notes(rep):
    s = load(rep / "proxy_summary.json")
    lines = [f"## V1.6 proxy: {s['model']}@{s['revision'][:8]} (4-bit)", "",
             f"Pilot gate (unparseable real-photo answers <= 2): **{'PASS' if s['pilot_pass'] else 'FAIL'}**", "",
             "| Run | Failures | Unparseable real | Unparseable gen | New answers | s/answer |", "|---|---|---|---|---|---|"]
    for name, r in s["runs"].items():
        lines.append(f"| {name} | {r['failures']}/{r['executed']} | {len(r['unparseable_real'])} | "
                     f"{len(r['unparseable_generated'])} | {r['new_answers']} | {r['s_per_answer']:.1f} |")
    runs = list(s["runs"].values())
    per = sum(r["s_per_answer"] * r["new_answers"] for r in runs) / max(sum(r["new_answers"] for r in runs), 1)
    gpu_h = per * 120 * 2 / 3600                                         # one process holds both T4s
    lines += ["", f"Cost: {per:.1f} s/answer -> 120 answers = {gpu_h:.2f} GPU-h on 2x T4 "
                  f"(stop condition: > 1 GPU-h -> drop)"]
    return "\n".join(lines), s, gpu_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--dir", required=True, help="Kernels/<dir> to write into")
    ap.add_argument("--id", required=True, help="experiment id prefix, e.g. E1.0")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--labels", default=str(ROOT / "Raw Dataset Collection" / "V0" / "base" / "labels"))
    a = ap.parse_args()
    kdir = ROOT / "Kernels" / a.dir
    out = kdir / "output"
    if not a.no_download:
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", a.kernel, "-p", str(out), "-o"], check=True)
    summ = load(out / "summary.json")
    rep = out / "reports"
    today = datetime.date.today().isoformat()
    notes = [f"# {a.dir}", "", f"Kaggle kernel `{a.kernel}`, collected {today} by Scripts/collect_t1.py.",
             f"Config: `{summ['config']}`; exit codes `{summ['exit_codes']}`; wall {summ['wall_s'] / 3600:.2f} h.", ""]
    rows = []
    if summ["config"].get("proxy"):
        text, s, gpu_h = proxy_notes(rep)
        notes.append(text)
        verdict = "keep" if s["pilot_pass"] and gpu_h <= 1 else "drop (cost)" if s["pilot_pass"] else "drop (pilot)"
        rows.append(f"| {a.id} | {today} | Farhan | {a.dir} ({a.kernel}) | Third-VLM proxy pilot, "
                    f"{s['model']} 4-bit | – | – | " + ", ".join(f"{n} {r['failures']}/{r['executed']}"
                    for n, r in s["runs"].items()) + f" (7B) | – | – | – | – | {gpu_h:.2f} GPU-h/120 answers | "
                    f"{verdict} | <fill in> |")
    else:
        cands = summ["config"]["candidate"]
        cands = cands if isinstance(cands, list) else [cands]
        ref = summ["config"]["ref"]
        notes += ["| Candidate | Qwen (ref) | conf D+ / D- / net | genuine D+ | Moondream (ref) | SAM (ref) | "
                  "FID | KID | R_win | CLIP fixed60 (ref) | fallback | ΔKID T0 | Verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cands:
            try:
                j = judge(rep, c, ref)
            except (TypeError, KeyError) as e:
                notes.append(f"| {c} | missing reports ({e}) |||||||||||| – |")
                continue
            v = "**keep**" if j["keep"] else "drop: " + ", ".join(j["why"])
            moon = f"{j['moon'][0]} ({j['moon'][1]})" if j["moon"] else "–"
            fb = f"{j['fallback']:.0%}" if j["fallback"] is not None else "–"
            dk = f"{j['dkid']:+.4f}" if j["dkid"] is not None else "–"
            notes.append(f"| {c} | {j['qwen']} ({j['qwen_ref']}) | {j['D_plus']} / {j['D_minus']} / {j['net']:+d} | "
                         f"{j['genuine']} | {moon} | {j['sam']:.3f} ({j['sam_ref']:.3f}) | {j['fid']:.1f} | "
                         f"{j['kid']:.4f} | {j['r_win']}/16 | {j['clip60']:.4f} ({j['clip60_ref']:.4f}) | {fb} | {dk} | {v} |")
            flips = "; ".join(f"{r['stem']} {r['kind']} {r['flipped_features']}" for r in j["rows"]) or "none"
            notes.append(f"|  ↳ flips: {flips} |||||||||||||")
            gs = genuine_split(load(rep / f"fail60_candidate_{c}.json")["failure_raw"], Path(a.labels))
            notes.append(f"|  ↳ failing scenes: genuine {len(gs['genuine'])}, anti {len(gs['anti'])}, "
                         f"other {len(gs['other'])} (task 3d) |||||||||||||")
            (kdir / f"genuine_split_{c}.json").parent.mkdir(parents=True, exist_ok=True)
            (kdir / f"genuine_split_{c}.json").write_text(json.dumps(gs, indent=1))
            rows.append(f"| {a.id} {c} | {today} | Farhan | {a.dir} ({a.kernel}) | {c} vs {ref}, T1 on the 60 | "
                        f"fallback {fb}; SAM ≤0.10 {j['sam_le_010']:.0%}, {j['sam_over']} imgs > ref+0.10 | "
                        f"{moon} | {j['qwen']}/{j['executed']} (ref {j['qwen_ref']}); conf D+ {j['D_plus']} "
                        f"D− {j['D_minus']} net {j['net']:+d}, genuine {j['genuine']} | {j['fid']:.1f} | "
                        f"{j['kid']:.4f} | – | {j['clip_off']:.4f} official / {j['clip60']:.4f} fixed60 | "
                        f"{'–' if j['s_img'] is None else f'{j['s_img']:.2f} s/img'} | "
                        f"{'keep' if j['keep'] else 'drop'} | <fill in> |")
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "NOTES.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    (kdir / "experiments_rows.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(notes))
    print(f"\nwrote {kdir / 'NOTES.md'} and {kdir / 'experiments_rows.md'} (review, then append to EXPERIMENTS.md)")


if __name__ == "__main__":
    main()
