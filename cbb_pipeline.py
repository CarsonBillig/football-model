"""College basketball daily pipeline: grade -> train -> predict the next day of games -> log picks.

    python update_model.py --cbb-only      # basketball only, then rebuild the site (what the daily run uses)

Sportsbooks post college basketball lines on the day of the game, so this is worth running every day there are games.
Each run shows one day: today's games, or the next day's once today's have all tipped off.
API use per run: about 3 CollegeBasketballData calls (shared 1,000 a month with football) and one ESPN scoreboard.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

import cbb_data
import cbb_model
import espn
import grade
import ledger
import matchup_stats
import snapshots
from margin_dist import ScoreDist
from model import fit_models, predict_models, usable
from pricing import add_model_only, add_tested_hit_rates, estimate_beta, fair_view, fit_hit_rates, fit_platt, picks

OUT = cbb_model.OUT
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"
LOGO = "https://a.espncdn.com/i/teamlogos/ncaa/500/{}.png"
LIVE = {"spread_line": "cur_spread", "home_spread_odds": "cur_home_spread_odds", "away_spread_odds": "cur_away_spread_odds",
        "total_line": "cur_total", "over_odds": "cur_over_odds", "under_odds": "cur_under_odds",
        "home_moneyline": "cur_home_ml", "away_moneyline": "cur_away_ml", "open_spread": "open_spread", "open_total": "open_total"}


def train(games: pd.DataFrame) -> dict:
    f = OUT / "oos_predictions.parquet"
    if not f.exists():
        raise RuntimeError("output/cbb/oos_predictions.parquet missing - run `python cbb_model.py` (the basketball backtest) first.")
    tr = usable(games)
    models = fit_models(tr, cbb_model.FEATURES)
    lined = tr.dropna(subset=["spread_line", "total_line"])
    mdist = ScoreDist("margin").fit(lined["result"], lined["spread_line"])
    tdist = ScoreDist(cbb_model.TOTAL_KIND).fit(lined["total"], lined["total_line"])
    oos = pd.read_parquet(f)
    cols = ["game_id", "result", "total", "fund_margin", "fund_total", "mkt_margin", "mkt_total", "p_home_win_raw"]
    ev, live = oos[cols], ledger.load(ledger.CBB_LEDGER)
    live = live[live["su_out"].notna()]
    if not live.empty:
        live = live.assign(result=live["home_score"] - live["away_score"], total=live["home_score"] + live["away_score"])
        ev = pd.concat([ev[~ev["game_id"].isin(live["game_id"])], live[cols].astype(float)], ignore_index=True)
    bm = estimate_beta(ev["result"], ev["mkt_margin"], ev["fund_margin"])
    btt = estimate_beta(ev["total"], ev["mkt_total"], ev["fund_total"])
    dec = ev[(ev["result"] != 0) & ev["p_home_win_raw"].notna()]
    summary = json.loads((OUT / "backtest_summary.json").read_text())
    last = tr.iloc[-1]
    meta = {"margin_dist": mdist.to_dict(), "total_dist": tdist.to_dict(), "beta_margin": bm["beta"], "beta_total": btt["beta"],
            "beta_detail": {"margin": bm, "total": btt}, "win_calib": fit_platt(dec["p_home_win_raw"], dec["result"] > 0),
            "live_games_in_evidence": int(len(live)), "mo_hit_rates": fit_hit_rates(oos), "training_games": int(len(tr)),
            "trained_through": last["gameday"].strftime("%b %d, %Y").replace(" 0", " "),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "verdict": summary["verdict"],
            "rule": summary["rule"], "backtest_records": summary["records"],
            "backtest_span": f"{summary['test_start']}-{summary['test_end']}"}
    joblib.dump({"models": models, "features": cbb_model.FEATURES}, OUT / "models.joblib")
    (OUT / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"Basketball: trained on {len(tr)} games; beta margin {bm['beta']:.3f} (t={bm['t']:.1f}), total {btt['beta']:.3f} (t={btt['t']:.1f})")
    return meta


def add_live_lines(wk: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """DraftKings' current and opening lines, tip times, TV, ranks and logos from ESPN's scoreboard for that day."""
    js = espn._get(SCOREBOARD, dates=day.strftime("%Y%m%d"), groups=50, limit=400)
    b = espn.board(js)
    if b.empty:
        print("  (ESPN's scoreboard is unavailable: using CollegeBasketballData's lines)")
        return wk
    ranks = {(ev["id"], t["homeAway"]): (t.get("curatedRank") or {}).get("current") for ev in js["events"]
             for t in ev["competitions"][0]["competitors"]}
    b = b.drop_duplicates("espn_id").set_index("espn_id").reindex(wk["espn_id"].astype(str))
    b.index = wk.index
    out = wk.copy()
    out["kickoff"] = pd.to_datetime(b["kickoff"], utc=True).fillna(out["kickoff"])       # ESPN has the latest tip time
    for col, live in LIVE.items():
        out[col] = b[live].astype(float).fillna(out[col].astype(float))
    for c in ("tv", "home_logo", "away_logo", "home_color", "away_color", "home_alt_color", "away_alt_color", "home_record", "away_record"):
        out[c] = b[c]
    for s in ("home", "away"):
        r = [ranks.get((e, s)) for e in wk["espn_id"].astype(str)]
        out[f"{s}_rank"] = [x if x and x <= 25 else np.nan for x in r]
    return out


def predict(games: pd.DataFrame, meta: dict) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    up = games[~games["played"] & (games["kickoff"] > now)]
    if up.empty:
        print("No upcoming college basketball games.")
        return up
    day = up["gameday"].min()
    wk = games[games["gameday"] == day].reset_index(drop=True)
    season, week = int(wk["season"].iloc[0]), int(wk["week"].iloc[0])
    wk = add_live_lines(wk, day)
    logged = wk["game_id"].isin(ledger.load(ledger.CBB_LEDGER)["game_id"])
    if (wk["spread_line"].notna() | logged).any():       # games no sportsbook prices (mostly non-Division I opponents)
        wk = wk[wk["spread_line"].notna() | logged].reset_index(drop=True)

    bundle = joblib.load(OUT / "models.joblib")
    mdist, tdist = ScoreDist.from_dict(meta["margin_dist"]), ScoreDist.from_dict(meta["total_dist"])
    calib = tuple(meta["win_calib"])
    wk = pd.concat([wk, predict_models(bundle["models"], wk, bundle["features"])], axis=1)
    wk = picks(fair_view(wk, mdist, tdist, meta["beta_margin"], meta["beta_total"], win_calib=calib))
    wk = add_model_only(wk, mdist, tdist, win_calib=calib)
    wk = add_tested_hit_rates(wk, meta["mo_hit_rates"])
    for m in ("ats", "tot", "ml"):                       # a market that failed the holdout rule never flags a bet
        if not meta["rule"].get(m, {}).get("bettable"):
            wk[f"value_{m}"], wk[f"{m}_stake"] = False, 0.0
    wk = matchup_stats.add_cbb(wk, cbb_data.table("box", season), games)

    info = cbb_data.teams(season).drop_duplicates("team").set_index("team")
    for s in ("home", "away"):
        t = wk[f"{s}_team"]
        wk[f"{s}_name"] = t
        wk[f"{s}_abbr"] = t.map(info["abbr"]).fillna(t.str[:4].str.upper())
        logo = t.map(info["espn_id"]).map(lambda i: LOGO.format(int(i)), na_action="ignore")
        wk[f"{s}_logo"] = wk[f"{s}_logo"].fillna(logo) if f"{s}_logo" in wk else logo      # when ESPN's board is down
    wk["city"] = wk["city"].str.cat(wk["state"], sep=", ")
    wk = wk.rename(columns={"spread_line": "spread", "home_moneyline": "home_ml", "away_moneyline": "away_ml"})
    wk["logged_at"] = now.isoformat(timespec="seconds")
    wk["kickoff"] = wk["kickoff"].astype(str)
    todo = wk[wk["spread"].notna() & ~wk["played"] & (pd.to_datetime(wk["kickoff"], utc=True) > now)]
    n = ledger.record(todo, now, ledger.CBB_LEDGER)
    snapshots.save(todo, OUT / "line_snapshots.csv", now)
    extra = ["espn_id", "tv", "venue", "city", "played", "home_name", "away_name", "home_abbr", "away_abbr", "home_logo", "away_logo",
             "home_color", "away_color", "home_alt_color", "away_alt_color", "home_record", "away_record", "home_rank",
             "away_rank", "matchup_stats", "p_home_cover", "p_spread_push", "p_over", "p_total_push"]
    keep = [c for c in ledger.COLUMNS if c in wk] + [c for c in extra if c in wk]
    (OUT / f"week_{season}_{week:02d}.json").write_text(wk[keep].to_json(orient="records", indent=1))
    (OUT / "current.json").write_text(json.dumps({"season": season, "week": week, "day": day.strftime("%Y-%m-%d")}))
    print(f"College basketball {day:%a %b %d}: {len(wk)} games ({int(wk['spread'].notna().sum())} with lines), {n} picks logged")
    return wk


def run() -> pd.DataFrame:
    games = cbb_model.load(refresh=True)
    grade.main(ledger.CBB_LEDGER, games[["game_id", "home_score", "away_score", "spread_line", "total_line", "played"]], "College basketball")
    return predict(games, train(games))


if __name__ == "__main__":
    run()
