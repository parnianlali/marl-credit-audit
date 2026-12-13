"""Week 3 -- D9 reporting additions. READ-ONLY: it only reads results/week3_sweep.csv.

No training, no thresholds changed (REGRET_MAX = 0.05 and CREDIT_MIN = 0.10 are imported from
eval/sweep.py, not redefined). It exposes the numbers behind the D9 PASS/FAIL printout:

  (a) margins: how far each D9 criterion is from its threshold, per method / regime / lambda;
  (b) per-game normalized regret (10 games, each averaged over its inits, as D11);
  (c) the QMIX lowest-loss-init secondary as margins, not just a pass set;
  (d) a self-check that the pass sets equal the ones the sweep printed.

Margin sign convention: positive = the criterion holds with room to spare, negative = it fails.
  regret margin = REGRET_MAX - (mean + t-CI of normalized regret)
  credit margin = (mean - t-CI of scaled_l2) - CREDIT_MIN
D9 holds at a lambda iff all four margins (2 criteria x {fixed, uniform}) are > 0 -- the same
arithmetic as eval.sweep.d9_holds, which is also called here so the two cannot drift apart.

Run from game_project/:
    python -m eval.week3_d9_report
"""

import csv
import pathlib

import numpy as np

from eval.sweep import (CREDIT_MIN, LAMS, PRIMARY, REGIMES, REGRET_MAX, build_index, d9_holds,
                        per_game, read_csv, stat)

RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
TXT_PATH = RESULTS_DIR / "week3_d9_report.txt"
PERGAME_CSV = RESULTS_DIR / "week3_d9_pergame_regret.csv"

# What eval/sweep.py printed (results/week3_sweep.txt). Hard-coded on purpose: they are the
# thing being checked, so they must not come from the code under check.
PUBLISHED_PASS = {
    ("VDN", "R1", False): [],
    ("VDN", "R2", False): [4.0],
    ("QMIX", "R1", False): [],
    ("QMIX", "R2", False): [1.0, 4.0],
    ("QMIX", "R1", True): [],
    ("QMIX", "R2", True): [2.0, 4.0],      # lowest-loss init only
}

LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


def margins(idx, method, regime, lam, lowest_only=False):
    """The four D9 margins for one cell, plus the binding one."""
    ext = PRIMARY[method]
    m = {}
    for b in ("fixed", "uniform"):
        key = (regime, lam, method, b, "shapley", ext)
        rm, rc = stat(per_game(idx, key, "nregret", lowest_only))
        cm, cc = stat(per_game(idx, key, "scaled_l2", lowest_only))
        m["regret/" + b] = REGRET_MAX - (rm + rc)
        m["credit/" + b] = (cm - cc) - CREDIT_MIN
    binding = min(m, key=m.get)
    return m, binding


def print_margins(idx, method, lowest_only=False):
    tag = "lowest-loss init only" if lowest_only else "mean over inits per game"
    out("\n=== (%s) %s: D9 margins (positive = holds) ===" % ("c" if lowest_only else "a", tag))
    for regime in REGIMES:
        out("  %s %s    regret margin          credit margin          binding" % (method, regime))
        out("    lam    fixed     uniform      fixed     uniform")
        for lam in LAMS:
            m, binding = margins(idx, method, regime, lam, lowest_only)
            ok = d9_holds(idx, method, regime, lam, lowest_only)[0]
            # cross-check: the margins and d9_holds must agree on pass/fail
            assert ok == (min(m.values()) > 0), (method, regime, lam, lowest_only)
            out("    %-6g %+8.3f  %+8.3f   %+8.3f  %+8.3f   %-15s %s"
                % (lam, m["regret/fixed"], m["regret/uniform"], m["credit/fixed"],
                   m["credit/uniform"], binding, "HOLDS" if ok else ""))


def print_pergame(idx, rows_csv):
    out("\n=== (b) per-game normalized regret (each game = mean over its inits) ===")
    out("  'n>0.05' = games out of 10 above the D9 regret bar; the criterion bounds mean + CI, not each game.")
    for method in ("VDN", "QMIX"):
        for regime in REGIMES:
            for lowest in ((False, True) if method == "QMIX" else (False,)):
                sel = "lowest_loss" if lowest else "mean_inits"
                out("  %s %s [%s]" % (method, regime, sel))
                out("    lam     n>0.05  max     games 0..9")
                for lam in LAMS:
                    # nregret does not depend on the baseline: confirm, then use 'fixed'
                    ext = PRIMARY[method]
                    vf = per_game(idx, (regime, lam, method, "fixed", "shapley", ext), "nregret", lowest)
                    vu = per_game(idx, (regime, lam, method, "uniform", "shapley", ext), "nregret", lowest)
                    assert np.allclose(vf, vu, atol=1e-12), "regret differs across baselines"
                    assert len(vf) == 10
                    out("    %-6g  %2d     %.3f   %s" % (lam, sum(v > REGRET_MAX for v in vf), max(vf),
                                                         " ".join("%.3f" % v for v in vf)))
                    for seed, v in enumerate(vf):
                        rows_csv.append([method, regime, lam, sel, seed, v])


def check_pass_sets(idx):
    out("\n=== (d) self-check: pass sets vs the ones printed by eval/sweep.py ===")
    for (method, regime, lowest), expected in PUBLISHED_PASS.items():
        got = [lam for lam in LAMS if d9_holds(idx, method, regime, lam, lowest)[0]]
        out("  %-4s %s %-11s got %-12s expected %s"
            % (method, regime, "lowest-loss" if lowest else "mean-inits", got, expected))
        assert got == expected, "pass set differs from the published one"
    out("  all pass sets match")


def main():
    idx = build_index(read_csv())
    out("D9 thresholds (imported, unchanged): regret bar %.2f, credit bar %.2f" % (REGRET_MAX, CREDIT_MIN))
    for method in ("VDN", "QMIX"):
        print_margins(idx, method)
    print_margins(idx, "QMIX", lowest_only=True)
    rows_csv = []
    print_pergame(idx, rows_csv)
    check_pass_sets(idx)

    with open(PERGAME_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "regime", "lam", "selection", "seed", "nregret"])
        w.writerows(rows_csv)
    TXT_PATH.write_text("\n".join(LINES) + "\n")
    print("\nwrote", TXT_PATH, "and", PERGAME_CSV)


if __name__ == "__main__":
    main()
