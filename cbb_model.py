"""College basketball: daily team ratings, features and an honest walk-forward backtest.

Ratings are ridge regressions on every earlier game, re-solved for each day (nothing from the day itself is used):
  * efficiency - points per 100 possessions, split into each team's offense and defense, adjusted for the opponent
  * shot       - the same with three-point and free-throw percentages pulled halfway to average (they are mostly luck)
  * tempo      - possessions per 40 minutes
  * results    - final margins and totals
  * market     - past closing spreads and totals (what sportsbooks thought of each team)
  * roster     - results and market again, but each season starts from who is on the roster (cbb_roster.py)
Recent games count more, last season counts for a fraction, and all non-Division I opponents share one rating.
A second ridge regression, retrained weekly, combines them into a margin and a total.

    python cbb_model.py             # backtest 2016+ -> output/cbb/backtest_report.txt, backtest_summary.json, oos_predictions.csv
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):       # one core per process: they run side by side
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

import backtest as bt
import cbb_data
import cbb_roster
from betting import BREAKEVEN_110
from model import walk_forward

OUT = Path("output/cbb")
CACHE = Path("cache/cbb/ratings")                      # not in git: rebuilt when missing (a few minutes)
FIRST_TEST_SEASON, HOLDOUT = 2016, 2022
TOTAL_KIND = "points"                                   # margin_dist: basketball totals run far above football's

# half-life in days, share of last season kept, ridge strength. Chosen on 2016-2021 (EXPERIMENTS.md 2026-12-30)
RATINGS = {"eff": (100, 0.3, 0.7), "shot": (100, 0.3, 0.7), "tempo": (40, 0.2, 1.5), "res": (100, 0.3, 0.4),
           "res_total": (60, 0.2, 3.0), "mkt": (25, 0.5, 0.05), "mkt_total": (15, 0.25, 0.15)}
# ratings that start each season from the rosters: what they learn from, games the start counts for, half-life in days
STARTS = {"ros": ("res", 7, 120), "ros_mkt": ("mkt", 0.7, 15)}
LUCK = 0.5                                              # share of a night's three-point and free-throw shooting kept in "shot"

FEATURES = {
    "margin": ["eff_margin", "shot_margin", "res_prior", "mkt_prior", "eff_early", "mkt_early", "ros", "ros_early", "ros_mkt",
               "ros_mkt_early", "is_neutral", "rest_diff"],
    "total": ["eff_total", "shot_total", "tempo_prior", "res_total_prior", "mkt_total_prior", "eff_total_early", "is_neutral", "rest_min"],
}


# ------------------------------------------------------------------------------------------------ games
def _luck_adjusted(b: pd.DataFrame) -> pd.Series:
    """Points with three-point and free-throw accuracy pulled toward the usual college rates (34% and 71%)."""
    threes = LUCK * b["tpm"] + (1 - LUCK) * 0.34 * b["tpa"]
    frees = LUCK * b["ftm"] + (1 - LUCK) * 0.71 * b["fta"]
    return 2 * (b["fgm"] - b["tpm"]) + 3 * threes + frees


def load_games(refresh: bool = False) -> pd.DataFrame:
    """One row per game with a Division I team, in the football pipeline's schema."""
    now = cbb_data.current_season()
    frames = []
    for s in range(cbb_data.FIRST_SEASON, now + 1):
        g, b, l = (cbb_data.table(n, s, refresh and s == now) for n in ("games", "box", "lines"))
        g = g.merge(l, on="game_id", how="left") if not l.empty else g
        if not b.empty:
            b = b[(b["poss"] >= 40) & (b["pts"] > 0)].copy()
            b["shot"] = _luck_adjusted(b)
            for side in ("home", "away"):
                g = g.merge(b[["game_id", "team", "poss", "minutes", "shot"]].rename(
                    columns={"team": f"{side}_team", "poss": f"{side}_poss", "minutes": f"{side}_min", "shot": f"{side}_shot"}),
                    on=["game_id", f"{side}_team"], how="left")
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g = g[~g["status"].isin(["cancelled", "postponed"]) & (g["home_conf"].notna() | g["away_conf"].notna())]
    g["kickoff"] = pd.to_datetime(g["kickoff"], utc=True)
    g["gameday"] = g["kickoff"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    start = pd.to_datetime((g["season"] - 1).astype(str) + "-11-01")
    g["week"] = ((g["gameday"] - start).dt.days // 7 + 1).clip(lower=1)
    g["game_type"] = "REG"                              # conference and national tournaments included
    g["played"] = (g["status"] == "final") & g["home_score"].gt(0) & g["away_score"].gt(0)
    g.loc[~g["played"], ["home_score", "away_score"]] = np.nan
    g["result"], g["total"] = g["home_score"] - g["away_score"], g["home_score"] + g["away_score"]
    g["location"] = np.where(g["neutral"].fillna(False).astype(bool), "Neutral", "Home")
    for side in ("home", "away"):                       # non-Division I teams play too few games here to rate alone
        g[f"{side}_rt"] = np.where(g[f"{side}_conf"].notna(), g[f"{side}_team"], "NON-D1")
    # a line far from any real basketball number is a data error
    g.loc[g["spread_line"].abs() > 60, "spread_line"] = np.nan
    g.loc[~g["total_line"].between(90, 220), "total_line"] = np.nan
    for c in ("home_spread_odds", "away_spread_odds", "over_odds", "under_odds"):
        g[c] = np.nan                                   # no juice in the history: priced at -110
    return g.sort_values(["gameday", "kickoff", "game_id"]).drop_duplicates("game_id").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ daily ratings
def daily_rating(g: pd.DataFrame, kind: str, hl: float, carry: float, alpha: float, state: dict | None = None,
                 keep_state: bool = False):
    """Pre-game predictions from one rating system, using only games from earlier days.

    Every past game's weight shrinks by the same factor each day, so the regression's sums can be carried forward and
    updated with the day's games instead of being rebuilt. `state` picks up where an earlier call stopped."""
    names = sorted(set(g["home_rt"]) | set(g["away_rt"]) | set(state["names"] if state else ()))
    ix = {t: i for i, t in enumerate(names)}
    n = len(names)
    h, a = g["home_rt"].map(ix).to_numpy(), g["away_rt"].map(ix).to_numpy()
    site = (g["location"] != "Neutral").to_numpy(float)
    one = np.ones(len(g))
    # each observation is a list of (column, value) pairs; columns after the teams are unpenalised (level, home edge)
    split = kind in ("eff", "shot")                     # offense and defense rated apart
    if split:
        p = 2 * n + 2
        obs = [([h, a + n, np.full(len(g), 2 * n), np.full(len(g), 2 * n + 1)], [one, -one, one, site / 2]),
               ([a, h + n, np.full(len(g), 2 * n), np.full(len(g), 2 * n + 1)], [one, -one, one, -site / 2])]
        poss = g[["home_poss", "away_poss"]].mean(axis=1, skipna=False)
        ys = [100 * g[f"{s}_score" if kind == "eff" else f"{s}_shot"] / poss for s in ("home", "away")]
    else:
        p = n + 1
        additive = kind in ("tempo", "res_total", "mkt_total")
        obs = [([h, a, np.full(len(g), n)], [one, one if additive else -one, one if additive else site])]
        ys = [{"tempo": g[["home_poss", "away_poss"]].mean(axis=1, skipna=False) * 40 / g.get("home_min", 40),
               "res": g["result"].clip(-35, 35), "res_total": g["total"], "mkt": g["spread_line"],
               "mkt_total": g["total_line"]}[kind]]
    ys = [np.asarray(y, float) for y in ys]
    ok = g["played"].to_numpy() & ~np.isnan(np.column_stack(ys)).any(axis=1)
    A, b = np.zeros((p, p)), np.zeros(p)
    seen, last_day, last_season = 0, None, None
    if state:
        at = np.array([ix[t] for t in state["names"]])
        at = np.r_[at, at + n, [2 * n, 2 * n + 1]] if split else np.r_[at, [n]]
        A[np.ix_(at, at)], b[at] = state["A"], state["b"]
        seen, last_day, last_season = int(state["seen"]), np.datetime64(str(state["day"])), int(state["season"])
    pen = np.full(p, float(alpha))
    pen[(2 * n if split else n):] = 1e-3
    out = np.full((len(g), len(obs)), np.nan)
    days = g["gameday"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, days[1:] != days[:-1], True])
    seasons = g["season"].to_numpy()
    for i0, i1 in zip(bounds[:-1], bounds[1:]):
        day, season = days[i0], seasons[i0]
        if last_day is not None:
            f = carry if season != last_season else 0.5 ** ((day - last_day) / np.timedelta64(1, "D") / hl)
            A *= f
            b *= f
        if seen >= 300:
            M = A.copy()
            M[np.diag_indices(p)] += pen
            x = cho_solve(cho_factor(M, overwrite_a=True, check_finite=False), b, check_finite=False)
            for k, (cols, vals) in enumerate(obs):
                out[i0:i1, k] = sum(x[c[i0:i1]] * v[i0:i1] for c, v in zip(cols, vals))
        r = np.arange(i0, i1)[ok[i0:i1]]
        for (cols, vals), y in zip(obs, ys):
            for c1, v1 in zip(cols, vals):
                np.add.at(b, c1[r], v1[r] * y[r])
                for c2, v2 in zip(cols, vals):
                    np.add.at(A, (c1[r], c2[r]), v1[r] * v2[r])
        seen += len(r)
        last_day, last_season = day, season
    cols = [f"{kind}_home", f"{kind}_away"] if split else [kind]
    df = pd.DataFrame(out, columns=cols, index=g.index)
    if not keep_state:
        return df
    return df, {"names": np.array(names, dtype=str), "A": A, "b": b, "seen": seen, "day": str(last_day)[:10], "season": last_season}


def _rate(job):
    """Ratings for every game. Finished seasons never change, so they are kept on disk and only this season is redone."""
    g, kind, params, cached = job
    if not cached:
        return daily_rating(g, kind, *params)
    now = int(g["season"].max())
    past, cur = g[g["season"] < now], g[g["season"] == now]
    key = f"{kind}_{now - 1}_" + "_".join(map(str, params)) + f"_{len(past)}"
    f, fs = CACHE / f"{key}.parquet", CACHE / f"{key}.npz"
    if f.exists() and fs.exists():
        old, state = pd.read_parquet(f).set_index(past.index), dict(np.load(fs))
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        old, state = daily_rating(past, kind, *params, keep_state=True)
        old.to_parquet(f)
        np.savez(fs, **state)
    return pd.concat([old, daily_rating(cur, kind, *params, state=state)])


def _start(job):
    x, kind, hl, state = job
    return daily_rating(x, kind, hl, 1.0, 1e-6, state=state)[kind]


def _roster_ratings(g: pd.DataFrame, ex, cached: bool) -> pd.DataFrame:
    """The STARTS ratings, one job per season. Finished seasons are kept on disk like the other ratings."""
    now, out = int(g["season"].max()), {}
    for name, (kind, worth, hl) in STARTS.items():
        past = g[(g["season"] < now) & (g["season"] >= cbb_roster.FIRST)]
        f = CACHE / f"{name}_{now - 1}_{worth}_{hl}_{len(past)}.parquet"
        kept = cached and f.exists()
        states = cbb_roster.start_states(g, worth)
        new = list(ex.map(_start, [(x, kind, hl, states[s]) for s, x in g.groupby("season") if s in states and (s == now or not kept)]))
        old = [pd.read_parquet(f)[name].set_axis(past.index)] if kept else new[:-1]
        if cached and not kept:
            pd.concat(old).rename(name).to_frame().to_parquet(f)
        out[name] = pd.concat(old + new[-1:])
    return pd.DataFrame(out).reindex(g.index)


def build_features(g: pd.DataFrame, cached: bool = True) -> pd.DataFrame:
    need = ["gameday", "season", "home_rt", "away_rt", "location", "played", "home_score", "away_score", "home_poss",
            "away_poss", "home_shot", "away_shot", "home_min", "result", "total", "spread_line", "total_line"]
    with ProcessPoolExecutor(min(6, max(2, (os.cpu_count() or 4) - 2))) as ex:
        parts = list(ex.map(_rate, [(g[need], k, v, cached) for k, v in RATINGS.items()]))
        parts.append(_roster_ratings(g[need], ex, cached))
    g = pd.concat([g] + parts, axis=1)
    # last check for swapped lines: far from what both teams' other lines say, and much closer with the sign flipped
    swapped = ((g["spread_line"] - g["mkt"]).abs() - (-g["spread_line"] - g["mkt"]).abs()) > 10
    g.loc[swapped, ["spread_line", "open_spread", "home_moneyline", "away_moneyline"]] = np.nan
    for k in ("eff", "shot"):
        g[f"{k}_margin"] = (g[f"{k}_home"] - g[f"{k}_away"]) * g["tempo"] / 100
        g[f"{k}_total"] = (g[f"{k}_home"] + g[f"{k}_away"]) * g["tempo"] / 100
    g = g.rename(columns={"tempo": "tempo_prior", "res": "res_prior", "res_total": "res_total_prior", "mkt": "mkt_prior",
                          "mkt_total": "mkt_total_prior"})
    g["ros"], g["ros_mkt"] = g["ros"].fillna(g["res_prior"]), g["ros_mkt"].fillna(g["mkt_prior"])     # the first season
    early = np.clip((6 - g["week"]) / 5, 0, 1)          # preseason knowledge matters most in November
    g["eff_early"], g["mkt_early"] = g["eff_margin"] * early, g["mkt_prior"] * early
    g["ros_early"], g["ros_mkt_early"] = g["ros"] * early, g["ros_mkt"] * early
    g["eff_total_early"] = (g["eff_total"] - g["mkt_total_prior"]) * early
    g["is_neutral"] = (g["location"] == "Neutral").astype(int)
    long = pd.concat([pd.DataFrame({"i": g.index, "side": s, "season": g["season"], "day": g["gameday"], "team": g[f"{s}_team"]})
                      for s in ("home", "away")]).sort_values("day")
    long["rest"] = long.groupby(["team", "season"])["day"].diff().dt.days.fillna(7).clip(1, 7)
    rest = long.pivot(index="i", columns="side", values="rest").reindex(g.index)
    g["rest_diff"], g["rest_min"] = rest["home"] - rest["away"], rest.min(axis=1)
    return g


def load(refresh: bool = False) -> pd.DataFrame:
    return build_features(load_games(refresh))


# ------------------------------------------------------------------------------------------------ backtest
KEEP = ["game_id", "season", "week", "gameday", "season_type", "home_team", "away_team", "home_score", "away_score", "result", "total",
        "spread_line", "open_spread", "total_line", "open_total", "home_moneyline", "away_moneyline", "fund_margin",
        "fund_total", "mkt_margin", "mkt_total", "fair_margin", "fair_total", "p_home_win_raw", "p_home_win", "su_pick",
        "ats_pick", "ats_prob_np", "ats_ev", "tot_pick", "tot_prob_np", "tot_ev", "ml_pick", "ml_ev", "value_ats", "value_tot", "value_ml",
        "mo_su_pick", "mo_su_prob", "mo_ats_pick", "mo_ats_prob_np", "mo_tot_pick", "mo_tot_prob_np", "beta_margin",
        "beta_total", "su_out", "ats_out", "tot_out", "ml_out", "mo_su_out", "mo_ats_out", "mo_tot_out", "ats_profit", "tot_profit", "ml_profit"]


def _season(job):
    g, features, s = job
    return walk_forward(g, features, first_test_season=s, verbose=False)


def backtest(games: pd.DataFrame, last_season: int, features: dict | None = None) -> pd.DataFrame:
    """Walk-forward predictions and graded picks for FIRST_TEST_SEASON..last_season (one process per season)."""
    features = features or FEATURES
    cols = list(dict.fromkeys(["game_id", "season", "week", "gameday", "kickoff", "season_type", "game_type", "played", "home_team", "away_team",
                               "home_score", "away_score", "result", "total", "spread_line", "open_spread", "total_line",
                               "open_total", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds",
                               "over_odds", "under_odds"] + features["margin"] + features["total"]))
    g = games.loc[games["season"] <= last_season, cols]
    seasons = [s for s in sorted(g["season"].unique()) if s >= FIRST_TEST_SEASON]
    with ProcessPoolExecutor(min(6, max(2, (os.cpu_count() or 4) - 2))) as ex:
        oos = pd.concat(list(ex.map(_season, [(g[g["season"] <= s], features, s) for s in seasons])), ignore_index=True)
    oos = oos.dropna(subset=["spread_line", "total_line"])
    priced, _ = bt.price_walk_forward(g, oos, TOTAL_KIND)
    return bt.grade(priced)


def judge(d: pd.DataFrame) -> dict:
    """The rule set before testing (EXPERIMENTS.md 2026-12-30), on the holdout seasons: is each market good enough to bet?"""
    h = d[(d["season"] >= HOLDOUT) & (d["season"] < cbb_data.current_season())]
    out = {}
    for m, y, fair, line in (("ats", "result", "fair_margin", "spread_line"), ("tot", "total", "fair_total", "total_line")):
        gap = float((h[y] - h[fair]).abs().mean() - (h[y] - h[line]).abs().mean())
        r = bt.record(h[f"{m}_out"], BREAKEVEN_110)
        out[m] = {"error_vs_line": gap, "W": r["W"], "L": r["L"], "win_pct": r["win_pct"],
                  "bettable": bool(gap <= 0 and r["win_pct"] > BREAKEVEN_110)}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bt.LOG.clear()
    games = load()
    d = backtest(games, cbb_data.current_season())
    bt.say(f"college basketball: {len(d)} out-of-sample games with lines ({d.season.min()}-{d.season.max()}; "
           f"settings chosen on {FIRST_TEST_SEASON}-{HOLDOUT - 1}, holdout from {HOLDOUT})")
    bt.accuracy_section(d)
    info = bt.info_section(d)
    bt.winprob_section(d)
    bt.records_section(d)
    bt.value_section(d)
    bt.calibration_section(d)
    rule = judge(d)
    bt.header(f"HOLDOUT RULE ({HOLDOUT}-{cbb_data.current_season() - 1})")
    for m, name in (("ats", "spread"), ("tot", "total")):
        r = rule[m]
        bt.say(f"  {name}: published number {r['error_vs_line']:+.3f} pts vs the closing line, picks {r['W']}-{r['L']} "
               f"({r['win_pct']:.1%}) -> {'PASS' if r['bettable'] else 'not good enough to bet'}")
    recs = {"su": bt.record(d.su_out), "ats": bt.record(d.ats_out, BREAKEVEN_110), "tot": bt.record(d.tot_out, BREAKEVEN_110),
            "mo_su": bt.record(d.mo_su_out), "mo_ats": bt.record(d.mo_ats_out, BREAKEVEN_110), "mo_tot": bt.record(d.mo_tot_out, BREAKEVEN_110)}
    verdict = (f"College basketball backtest {d.season.min()}-{d.season.max()}: winners {recs['su']['win_pct']:.1%}, "
               f"spread {recs['ats']['W']}-{recs['ats']['L']} ({recs['ats']['win_pct']:.1%}), totals {recs['tot']['W']}-{recs['tot']['L']} "
               f"({recs['tot']['win_pct']:.1%}). Model-vs-closing-line information: margin t={info['margin']['t']:.1f}, total t={info['total']['t']:.1f}.")
    bt.say("\n" + verdict)
    summary = {"test_start": int(d.season.min()), "test_end": int(d.season.max()), "games": int(len(d)), "rule": rule,
               "records": {k: {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()} for k, v in recs.items()},
               "info_margin": info["margin"], "info_total": info["total"], "verdict": verdict}
    (OUT / "backtest_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    d[[c for c in KEEP if c in d]].to_parquet(OUT / "oos_predictions.parquet", index=False)
    (OUT / "backtest_report.txt").write_text("\n".join(bt.LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
