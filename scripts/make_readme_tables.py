"""Build README.md from docs/README.template.md and results/*.json only.

Every number in the README comes from a json file via this script: the template holds
{{name}} placeholders (values) and {{TABLE:name}} placeholders (generated markdown tables) and
is checked to contain no decimal numbers of its own. Interpretive claims in the template are
asserted here against the json (the CLAIMS section), so the README cannot be built if one is
false. Figures are written to docs/figures/*.png.

Usage: .venv/bin/python scripts/make_readme_tables.py [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lob.common import RESULTS, ROOT, save_config  # noqa: E402

TEMPLATE = ROOT / "docs" / "README.template.md"
FIGS = ROOT / "docs" / "figures"
OUT = ROOT / "README.md"
# categorical slots 1-3 of the dataviz reference palette (light mode); oracle in neutral gray
C_DL, C_LR, C_OR = "#257de0", "#f47230", "#6b6b6b"
TEXT, GRID = "#333333", "#d9d9d9"
CLS = ("down", "stat", "up")


def J(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def f3(x): return f"{x:.3f}"
def f4(x): return f"{x:.4f}"
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def n_(x): return f"{int(x):,}"
def ci(c, f=f4): return f"[{f(c[0])}, {f(c[1])}]"
def mix(v): return " / ".join(f3(x) for x in v)


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fi, fiv, fdl, fck = J("fi2010"), J("fi2010_baseline_val"), J("fi2010_deeplob_seed0"), J("fi2010_checks")
    bn, bdl, bbl, btau = J("binance"), J("binance_deeplob_seed0"), J("binance_baseline_val"), J("binance_tau_val")
    brep, btest, fr = J("binance_data_report"), J("binance_data_report_test"), J("freeze")
    ref = fi["paper_reference"]
    V, T = {}, {}

    cfg = json.loads((RESULTS / "fi2010_deeplob_seed0.config.json").read_text())
    from lob.trading import FEES_BPS, MIN_VAL_TRADES, TAU_GRID
    V.update(lr=f"{cfg['lr']:g}", eps=f"{cfg['eps']:g}", batch=str(cfg["batch_size"]), patience=str(cfg["patience"]),
             max_epochs=str(cfg["max_epochs"]), conv=str(cfg["conv_filters"]), inc=str(cfg["inc_filters"]),
             fees=", ".join(f"{f:g}" for f in FEES_BPS), tau_grid=f"{TAU_GRID[0]:.2f}, {TAU_GRID[1]:.2f}, …, {TAU_GRID[-1]:.2f}",
             min_trades=str(MIN_VAL_TRADES))

    # ---------------- FI-2010 ----------------
    sf, ws = fi["straddle_free"]["pooled"], fi["with_straddles"]["pooled"]
    fb = sf["bootstrap_deeplob_minus_logreg"]
    rows = [["Paper DeepLOB (Table II, Setup 2, k = 10)", f4(ref["accuracy_pct"] / 100), f4(ref["precision_pct"] / 100),
             f4(ref["recall_pct"] / 100), f4(ref["f1_pct"] / 100), "–", "–"]]
    for lab, blk in (("no straddles", sf), ("with straddles", ws)):
        for name, nice in (("deeplob", "DeepLOB seed 0"), ("logreg", "OFI logistic regression"), ("majority", "Majority class")):
            m = blk["models"][name]
            rows.append([f"{nice} ({lab}, n = {n_(blk['n'])})", f4(m["accuracy"]), f4(m["precision_weighted"]),
                         f4(m["recall_weighted"]), f4(m["f1_weighted"]), f4(m["f1_macro"]),
                         mix(m["recall_per_class"])])
    T["fi_test"] = table(["Model", "Accuracy", "P (wtd)", "R (wtd)", "F1 (wtd)", "F1 (macro)",
                          "Recall down / stat / up"], rows)
    rows = []
    for scope, s in [("Pooled", sf)] + [(f"Day {d}", v) for d, v in fi["straddle_free"]["per_day"].items()]:
        b = s["bootstrap_deeplob_minus_logreg"]
        rows.append([scope, n_(s["n"]), f4(s["models"]["deeplob"]["f1_weighted"]), f4(s["models"]["logreg"]["f1_weighted"]),
                     f"{f4(b['f1_weighted']['diff'])} {ci(b['f1_weighted']['ci95'])}",
                     f"{f4(b['f1_macro']['diff'])} {ci(b['f1_macro']['ci95'])}"])
    T["fi_diff"] = table(["FI-2010 test (no straddles)", "n", "DeepLOB F1 (wtd)", "Logreg F1 (wtd)",
                          "F1 (wtd) diff [95% CI]", "F1 (macro) diff [95% CI]"], rows)
    dp = fi["straddle_free"]["deeplob_minus_paper_pct"]
    V.update(fi_acc=f4(sf["models"]["deeplob"]["accuracy"]), fi_f1w=f4(sf["models"]["deeplob"]["f1_weighted"]),
             paper_acc=f4(ref["accuracy_pct"] / 100), paper_f1=f4(ref["f1_pct"] / 100),
             fi_gap_acc_pp=f2(-dp["accuracy"]), fi_gap_f1_pp=f2(-dp["f1"]),
             fi_gap_min_pp=f2(min(-v for v in dp.values())), fi_gap_max_pp=f2(max(-v for v in dp.values())),
             fi_d_f1w=f4(fb["f1_weighted"]["diff"]), fi_d_f1w_ci=ci(fb["f1_weighted"]["ci95"]),
             fi_d_f1m=f4(fb["f1_macro"]["diff"]), fi_d_f1m_ci=ci(fb["f1_macro"]["ci95"]),
             fi_block=str(fb["block_len"]), fi_acf=str(fb["block_rule"]["acf_lag"]),
             fi_n_test=n_(sf["n"]), fi_n_ws=n_(ws["n"]), fi_n_straddle=n_(fi["counts"]["straddling"]),
             fi_n_train=n_(fiv["data"]["n_train"]), fi_n_val=n_(fiv["data"]["n_val"]),
             fi_purge=str(fiv["data"]["min_purge_rows"]), fi_C=str(fiv["logreg"]["C"]),
             fi_best=str(fdl["best_epoch"]), fi_stop=str(fdl["stopped_epoch"]),
             fi_minutes=f1(fdl["elapsed_s"] / 60), params=n_(fdl["params"]["total"]),
             params_lstm=n_(fdl["params"]["lstm"]),
             fi_test_stat=f3(sf["class_frac"][1]), fi_val_stat=f3(fiv["data"]["class_frac_val"][1]),
             label_best=f3(fck["label_recompute_train"]["best_match_row0"]),
             label_thresh=f2(fck["label_recompute_train"]["threshold"]),
             fi_segments=str(fck["segments"]["train_n_segments"]),
             acf_thresh=f"{fb['block_rule']['thresh']:g}", straddle_pp="0.1")

    # ---------------- Binance: data, freeze ----------------
    agg = brep["aggregate"]
    days = brep["days"]
    V.update(n_train_days=str(len(fr["train"])), n_val_days=str(len(fr["val"])), n_test_days=str(len(fr["test"])),
             train_first=fr["train"][0], train_last=fr["train"][-1], val_days=", ".join(fr["val"]),
             test_days=", ".join(fr["test"]), last_val=fr["last_val_date"],
             alpha=f"{fr['chosen']['alpha']:.3e}", stride=str(fr["chosen"]["train_stride"]),
             bn_C=f"{fr['chosen']['C']:g}", tau_dl=f2(fr["chosen"]["tau_deeplob"]), tau_lr=f2(fr["chosen"]["tau_logreg"]),
             bn_best=str(fr["chosen"]["deeplob_best_epoch"]), bn_stop=str(fr["chosen"]["deeplob_stopped_epoch"]),
             bn_best_acc=f4(bdl["best_val_acc"]), bn_minutes=f1(bdl["elapsed_s"] / 60),
             split_rule=fr["rule"], frozen_at=fr["frozen_at"], freeze_git=fr["git_hash"][:7], n_hashed=str(len(fr["hashes"])),
             prev_frozen_at=fr["previous"][0]["frozen_at"], prev_reason=fr["previous"][0]["replaced_because"],
             n_train_ends=n_(agg["train"]["n_valid_ends"]), n_epoch=n_(agg["train_windows_per_epoch"]),
             n_val_ends=n_(agg["val"]["n_valid_ends"]), n_test_ends=n_(btest["aggregate"]["n_valid_ends"]),
             frac_kept_train=f3(agg["train"]["frac_kept"]),
             inter_event_ms=f1(float(np.median([d["median_inter_event_ms"] for d in days]))),
             hor_train=f1(agg["train"]["median_horizon_s"]), hor_val=f1(agg["val"]["median_horizon_s"]),
             hor_test=f1(btest["aggregate"]["median_horizon_s"]),
             n_gaps=str(agg["train"]["n_gaps"] + agg["val"]["n_gaps"] + btest["aggregate"]["n_gaps"]),
             bn_val_acc_lr=f4(bbl["logreg"]["val"]["accuracy"]), bn_val_acc_dl=f4(bdl["val"]["accuracy"]))
    tc = btest["aggregate"]["class_frac"]
    V["test_mix"] = mix([tc["down"], tc["stationary"], tc["up"]])
    V["train_mix"] = mix([agg["train"]["class_frac"][k] for k in ("down", "stationary", "up")])

    # ---------------- Binance: classification ----------------
    C = bn["classification"]
    scopes = [("Pooled", C["pooled"])] + list(C["per_day"].items())
    rows, rows_mix = [], []
    for scope, s in scopes:
        m, b = s["models"], s["bootstrap_deeplob_minus_logreg"]
        rows.append([scope, n_(s["n"]), f3(s["class_frac"][1]),
                     " / ".join(f4(m[k]["accuracy"]) for k in ("deeplob", "logreg", "majority")),
                     " / ".join(f4(m[k]["f1_weighted"]) for k in ("deeplob", "logreg")),
                     " / ".join(f4(m[k]["f1_macro"]) for k in ("deeplob", "logreg")),
                     f"{f4(b['f1_weighted']['diff'])} {ci(b['f1_weighted']['ci95'])}",
                     f"{f4(b['f1_macro']['diff'])} {ci(b['f1_macro']['ci95'])}"])
        rows_mix.append([scope, mix(s["class_frac"]), mix(m["deeplob"]["pred_class_frac"]),
                         mix(m["logreg"]["pred_class_frac"]), mix(m["deeplob"]["recall_per_class"]),
                         mix(m["logreg"]["recall_per_class"])])
    T["bn_cls"] = table(["Binance test", "n", "Stationary share", "Accuracy DL / LR / majority",
                         "F1 (wtd) DL / LR", "F1 (macro) DL / LR", "F1 (wtd) diff [95% CI]",
                         "F1 (macro) diff [95% CI]"], rows)
    T["bn_mix"] = table(["Binance test", "True mix (down / stat / up)", "DeepLOB predicted mix",
                         "Logreg predicted mix", "DeepLOB recall per class", "Logreg recall per class"], rows_mix)
    pb = C["pooled"]["bootstrap_deeplob_minus_logreg"]
    stat = {d: s["class_frac"][1] for d, s in C["per_day"].items()}
    V.update(bn_d_f1w=f4(pb["f1_weighted"]["diff"]), bn_d_f1w_ci=ci(pb["f1_weighted"]["ci95"]),
             bn_d_f1m=f4(pb["f1_macro"]["diff"]), bn_d_f1m_ci=ci(pb["f1_macro"]["ci95"]),
             bn_block=str(pb["block_len"]),
             bn_acf_min=str(min(s["bootstrap_deeplob_minus_logreg"]["block_rule"]["acf_lag"] for _, s in scopes)),
             bn_acf_max=str(max(s["bootstrap_deeplob_minus_logreg"]["block_rule"]["acf_lag"] for _, s in scopes)),
             bn_acc_dl=f4(C["pooled"]["models"]["deeplob"]["accuracy"]),
             bn_acc_lr=f4(C["pooled"]["models"]["logreg"]["accuracy"]),
             stat_min=f2(min(stat.values())), stat_max=f2(max(stat.values())),
             stat_min_day=min(stat, key=stat.get), stat_max_day=max(stat, key=stat.get),
             day_d_min=f4(min(s["bootstrap_deeplob_minus_logreg"]["f1_weighted"]["diff"] for s in C["per_day"].values())),
             day_d_max=f4(max(s["bootstrap_deeplob_minus_logreg"]["f1_weighted"]["diff"] for s in C["per_day"].values())))

    # ---------------- Binance: trading ----------------
    tr = bn["trading"]
    trows = [("Perfect foresight", None, tr["perfect_foresight"]),
             ("DeepLOB", tr["models"]["deeplob"]["tau"], tr["models"]["deeplob"]["table"]),
             ("Logistic regression", tr["models"]["logreg"]["tau"], tr["models"]["logreg"]["table"])]
    rows, rows_fee = [], []
    for name, tau, x in trows:
        c = x["mean_spread_crossed_ci"]
        rows.append([name, "–" if tau is None else f2(tau), n_(x["n_trades"]), f3(x["hit_rate"]), f3(x["mean_gross_bps"]),
                     f"{f3(x['mean_spread_crossed_bps'])} {ci(c['ci95'], f3)}", f1(x["total_spread_crossed_bps"]),
                     "–" if tau is None else f4(x["share_of_oracle_total_pnl"]),
                     "–" if tau is None else f3(x["share_of_oracle_mean_bps_per_trade"]),
                     f3(x["breakeven_fee_bps_per_side"]), f2(x["daily_pnl_tstat"])])
        rows_fee.append([name] + [f2(x["mean_net_bps"][k]) for k in ("0.0", "1.0", "7.5", "10.0")])
    T["bn_trade"] = table(["Row", "tau", "Trades", "Hit rate", "Gross bps", "Spread-crossed bps/trade [95% CI]",
                           "Total PnL, 0 fee (bps)", "Share of oracle total PnL (headline)",
                           "Share of oracle bps/trade (secondary)", "Breakeven fee/side (bps)",
                           "Daily PnL t-stat"], rows)
    T["bn_fee"] = table(["Net bps per trade at fee/side", "0 bps", "1 bps", "7.5 bps", "10 bps"], rows_fee)
    o, tdl, tlr = (r[2] for r in trows)
    V.update(be_or=f3(o["breakeven_fee_bps_per_side"]), be_dl=f3(tdl["breakeven_fee_bps_per_side"]),
             be_lr=f3(tlr["breakeven_fee_bps_per_side"]), share_dl=f3(tdl["share_of_oracle_total_pnl"]),
             share_lr=f3(tlr["share_of_oracle_total_pnl"]),
             pt_share_dl=f3(tdl["share_of_oracle_mean_bps_per_trade"]),
             pt_share_lr=f3(tlr["share_of_oracle_mean_bps_per_trade"]),
             n_tr_dl=n_(tdl["n_trades"]), n_tr_lr=n_(tlr["n_trades"]), n_tr_or=n_(o["n_trades"]),
             n_test_days_t=str(len(o["daily_pnl_spread_crossed_bps"])))

    # ---------------- CLAIMS (every interpretive sentence in the template) ----------------
    cls_days = C["per_day"]
    claims = {
        "FI-2010 DeepLOB is below the paper on all four metrics, by under 2 points":
            all(-2 < v < 0 for v in dp.values()),
        "FI-2010 F1 diff CIs (pooled and per day, wtd and macro) exclude 0":
            all(s["bootstrap_deeplob_minus_logreg"][k]["ci95"][0] > 0 for s in
                [sf] + list(fi["straddle_free"]["per_day"].values()) for k in ("f1_weighted", "f1_macro")),
        "straddles change FI-2010 DeepLOB accuracy by < 0.1 pp":
            100 * abs(sf["models"]["deeplob"]["accuracy"] - ws["models"]["deeplob"]["accuracy"]) < float(V["straddle_pp"]),
        "FI-2010 test is more stationary-heavy than val": sf["class_frac"][1] > fiv["data"]["class_frac_val"][1],
        "Binance F1 diff CIs (pooled and every day, wtd and macro) exclude 0":
            all(s["bootstrap_deeplob_minus_logreg"][k]["ci95"][0] > 0 for _, s in scopes
                for k in ("f1_weighted", "f1_macro")),
        "Binance pooled F1 (wtd) margin is smaller than FI-2010's":
            pb["f1_weighted"]["diff"] < fb["f1_weighted"]["diff"],
        "DeepLOB beats logreg on accuracy every Binance test day":
            all(s["models"]["deeplob"]["accuracy"] > s["models"]["logreg"]["accuracy"] for s in cls_days.values()),
        "DeepLOB predicted stationary share ranks the test days in the same order as the true share":
            [d for d in sorted(cls_days, key=lambda d: cls_days[d]["class_frac"][1])]
            == [d for d in sorted(cls_days, key=lambda d: cls_days[d]["models"]["deeplob"]["pred_class_frac"][1])],
        "DeepLOB over-predicts stationary on the most stationary day and under-predicts it on the least":
            cls_days[V["stat_max_day"]]["models"]["deeplob"]["pred_class_frac"][1] > stat[V["stat_max_day"]]
            and cls_days[V["stat_min_day"]]["models"]["deeplob"]["pred_class_frac"][1] < stat[V["stat_min_day"]],
        "every trading row loses at 1 bps per side": all(x["mean_net_bps"]["1.0"] < 0 for _, _, x in trows),
        "every trading row earns > 0 at zero fee": all(x["mean_net_bps"]["0.0"] > 0 for _, _, x in trows),
        "oracle breakeven < 1 bp/side": o["breakeven_fee_bps_per_side"] < 1,
        "DeepLOB total-PnL share > logreg's": tdl["share_of_oracle_total_pnl"] > tlr["share_of_oracle_total_pnl"],
        "per-trade share exceeds total-PnL share for both models (selectivity)":
            all(x["share_of_oracle_mean_bps_per_trade"] > x["share_of_oracle_total_pnl"] for x in (tdl, tlr)),
        "Binance block length set by the W + k floor": pb["block_len"] > pb["block_rule"]["acf_lag"],
        "FI-2010 block length set by the W + k floor": fb["block_len"] > fb["block_rule"]["acf_lag"],
        "both DeepLOB runs exceed the 45-min seed rule": min(fdl["elapsed_s"], bdl["elapsed_s"]) > 45 * 60,
        "label recomputation below the threshold": not fck["label_recompute_train"]["passed"],
        "one re-freeze, before any test access": len(fr["previous"]) == 1,
    }
    failed = [k for k, ok in claims.items() if not ok]
    if failed:
        raise SystemExit("claims not supported by the json:\n  " + "\n  ".join(failed))

    # ---------------- figures ----------------
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT})
    # 1. per-day F1 diff with CIs
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    labels = [s for s, _ in scopes]
    for ax, key, title in zip(axes, ("f1_weighted", "f1_macro"), ("Weighted F1", "Macro F1")):
        d = np.array([s["bootstrap_deeplob_minus_logreg"][key]["diff"] for _, s in scopes])
        lo = np.array([s["bootstrap_deeplob_minus_logreg"][key]["ci95"][0] for _, s in scopes])
        hi = np.array([s["bootstrap_deeplob_minus_logreg"][key]["ci95"][1] for _, s in scopes])
        x = np.arange(len(labels))
        ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o", color=C_DL, ms=7, capsize=4, lw=2)
        ax.axhline(0, color=TEXT, lw=0.8)
        ax.set_xticks(x, [l.replace("2026-", "") for l in labels], rotation=0)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("DeepLOB − logreg (95% CI)")
    fig.suptitle("Binance test: DeepLOB minus logistic regression F1, pooled and per day (MM-DD)",
                 fontsize=10, color=TEXT, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIGS / "binance_f1_diff.png", dpi=150)
    plt.close(fig)
    # 2. val accuracy curves
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, h, title, maj in ((axes[0], fdl, "FI-2010", fdl["val_majority_frac"]),
                              (axes[1], bdl, "Binance BTCUSDT", bbl["majority"]["val"]["accuracy"])):
        ep = [x["epoch"] for x in h["history"]]
        acc = [x["val_acc"] for x in h["history"]]
        ax.plot(ep, acc, color=C_DL, lw=2)
        ax.axvline(h["best_epoch"], color=TEXT, lw=0.8, ls="--")
        ax.axhline(maj, color=C_OR, lw=1, ls=":")
        ax.annotate(f"best epoch {h['best_epoch']}", (h["best_epoch"], 0.5), xycoords=("data", "axes fraction"),
                    xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8, color=TEXT)
        ax.annotate("majority class", (ep[-1], maj), xytext=(-4, 4), textcoords="offset points",
                    ha="right", fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("epoch")
        style(ax)
    axes[0].set_ylabel("validation accuracy")
    fig.suptitle("DeepLOB seed 0: validation accuracy per epoch", fontsize=10, color=TEXT, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIGS / "deeplob_val_accuracy.png", dpi=150)
    plt.close(fig)
    # 3. net bps vs fee
    fees = [0.0, 1.0, 7.5, 10.0]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (name, _, x), col, mk in zip(trows, (C_OR, C_DL, C_LR), ("s", "o", "^")):
        y = [x["mean_net_bps"][str(f)] for f in fees]
        ax.plot(fees, y, color=col, lw=2, marker=mk, ms=7, label=name)
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.set_xticks(fees, ["0", "1", "7.5", "10"])
    ax.set_xlabel("fee per side (bps)")
    ax.set_ylabel("net bps per trade")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Binance test: net return per trade vs fee", fontsize=10, color=TEXT, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "net_bps_vs_fee.png", dpi=150)
    plt.close(fig)

    # ---------------- fill template ----------------
    tpl = TEMPLATE.read_text()
    stray = re.findall(r"(?<![\w{.:/])(?<!BY )\d+\.\d+(?![\w}])", re.sub(r"\{\{[^}]*\}\}", "", tpl))
    if stray:
        raise SystemExit(f"template contains hand-typed decimals: {stray}")
    out = re.sub(r"\{\{TABLE:(\w+)\}\}", lambda m: T[m.group(1)], tpl)
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: V[m.group(1)], out)
    left = re.findall(r"\{\{[^}]*\}\}", out)
    if left:
        raise SystemExit(f"unfilled placeholders: {left}")
    header = "<!-- GENERATED by scripts/make_readme_tables.py from docs/README.template.md and results/*.json; do not edit -->\n"
    OUT.write_text(header + out)
    save_config(RESULTS / "readme_build.json", dict(vars(args), script="make_readme_tables.py",
                                                    claims_checked=list(claims), n_values=len(V), tables=list(T)))
    print(f"README.md written: {len(V)} values, {len(T)} tables, {len(claims)} claims checked, 3 figures")


if __name__ == "__main__":
    main()
