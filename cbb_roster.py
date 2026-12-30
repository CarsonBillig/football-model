"""College basketball: how strong each team should be before its first game, from who is on the roster.

Most players now change teams: 60% of last season's minutes came back in 2015-16, 26% in 2026-27. So each season starts
from a preseason strength instead of last year's rating. A ridge regression, fitted on earlier seasons only, predicts a
team's final rating from its last two ratings, the players who return, the transfers it brought in (weighted by minutes,
valued by win shares and by how good their old team was), the minutes left to fill, and its recruits.
Two daily ratings then start each season from those strengths: one learns from results, one from the closing spreads.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import cbb_data

FIRST = cbb_data.FIRST_SEASON + 1                       # the first season with a season before it
INPUTS = ["last", "last_x_returning", "before_last", "returning", "incoming", "returning_quality", "incoming_quality",
          "incoming_level", "to_fill", "recruits", "five_stars"]


def season_rating(x: pd.DataFrame, alpha: float = 1.0) -> tuple[pd.Series, float]:
    """One season's team ratings from its final margins, and its home edge."""
    x = x[x["played"]]
    teams = sorted(set(x["home_rt"]) | set(x["away_rt"]))
    ix, n, r = {t: i for i, t in enumerate(teams)}, len(teams), np.arange(len(x))
    X = np.zeros((len(x), n + 1))
    X[r, x["home_rt"].map(ix)] += 1
    X[r, x["away_rt"].map(ix)] -= 1
    X[:, n] = x["location"] != "Neutral"
    pen = np.diag(np.r_[np.full(n, alpha), 1e-3])
    b = np.linalg.solve(X.T @ X + pen, X.T @ x["result"].clip(-35, 35).to_numpy(float))
    return pd.Series(b[:n], index=teams), float(b[n])


def _players(ratings: dict, floor: dict, last_season: int) -> pd.DataFrame:
    """Every player's season: share of the team's minutes, win shares against his teammates', and the team's rating."""
    p = pd.concat([cbb_data.people("players", s) for s in range(cbb_data.FIRST_SEASON, last_season + 1)], ignore_index=True)
    p = p.sort_values("minutes").drop_duplicates(["season", "player_id"], keep="last")
    team = [p["season"], p["team"]]
    p["share"] = p["minutes"] / p["minutes"].groupby(team).transform("sum")
    p["ws"] = p["ws40"].clip(-.3, .5).fillna(0) * p["minutes"] / (p["minutes"] + 200)      # few minutes: not much is known
    p["quality"] = p["ws"] - (p["ws"] * p["share"]).groupby(team).transform("sum")
    p["level"] = [ratings[s][0].get(t, floor[s]) for s, t in zip(p["season"], p["team"])]
    return p


def team_table(g: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """One row per team and season: the inputs known before the season, and `y`, how strong it turned out to be."""
    now = int(g["season"].max())
    ratings = {int(s): season_rating(x) for s, x in g.groupby("season") if x["played"].any()}
    floor = {s: r[0].get("NON-D1", -20.0) for s, r in ratings.items()}
    players, out = _players(ratings, floor, now - 1), []
    for s in range(FIRST, now + 1):
        ros = cbb_data.people("roster", s).drop_duplicates(["team", "player_id"])
        # what each player did last season, or the season before if he sat out
        past = players[players["season"].isin([s - 1, s - 2])].sort_values("season").drop_duplicates("player_id", keep="last")
        x = ros.merge(past[["player_id", "team", "share", "quality", "level"]].rename(columns={"team": "old"}), on="player_id")
        same, new = x[x["team"] == x["old"]], x[x["team"] != x["old"]]
        teams = sorted(ros["team"].unique())
        add = lambda d, v: v.groupby(d["team"]).sum().reindex(teams).fillna(0)
        z = pd.DataFrame(index=pd.Index(teams, name="team"))
        z["last"] = ratings[s - 1][0].reindex(teams).fillna(floor[s - 1] * .6)            # new to Division I
        z["before_last"] = ratings.get(s - 2, ratings[s - 1])[0].reindex(teams).fillna(z["last"])
        z["returning"], z["incoming"] = add(same, same["share"]).clip(upper=1), add(new, new["share"]).clip(upper=1.2)
        z["last_x_returning"] = z["last"] * z["returning"]
        z["returning_quality"], z["incoming_quality"] = add(same, same["share"] * same["quality"]), add(new, new["share"] * new["quality"])
        z["incoming_level"] = add(new, new["share"] * new["level"])
        z["to_fill"] = (1 - z["returning"] - z["incoming"]).clip(lower=0)
        c = cbb_data.people("recruits", s - 1)
        z["recruits"], z["five_stars"] = add(c, (c["rating"] - .8).clip(lower=0)), add(c, (c["stars"] == 5).astype(int))
        z["y"] = ratings[s][0].reindex(teams) if s in ratings else np.nan
        out.append(z.assign(season=s).reset_index())
    return pd.concat(out, ignore_index=True), ratings, floor


def preseason(t: pd.DataFrame, alpha: float = 10.0) -> pd.Series:
    """Each row's preseason strength, from a ridge regression fitted on earlier seasons only."""
    out = pd.Series(np.nan, index=t.index)
    for s in sorted(t["season"].unique()):
        now, tr = t[t["season"] == s], t[(t["season"] < s) & t["y"].notna()]
        if tr.empty:
            out[now.index] = .6 * now["last"]
            continue
        mu, sd = tr[INPUTS].mean(), tr[INPUTS].std().replace(0, 1)
        X, y = ((tr[INPUTS] - mu) / sd).to_numpy(), tr["y"].to_numpy()
        b = np.linalg.solve(X.T @ X + alpha * np.eye(len(INPUTS)), X.T @ (y - y.mean()))
        out[now.index] = y.mean() + ((now[INPUTS] - mu) / sd).to_numpy() @ b
    return out


def start_states(g: pd.DataFrame, games_worth: float) -> dict:
    """{season: where a daily rating starts}: the preseason strengths, counted like `games_worth` earlier games."""
    t, ratings, floor = team_table(g)
    t["strength"] = preseason(t)
    out = {}
    for s, x in g[g["season"] >= FIRST].groupby("season"):
        pre = t[t["season"] == s].set_index("team")["strength"]
        names = sorted(set(x["home_rt"]) | set(x["away_rt"]))
        w = np.r_[np.full(len(names), float(games_worth)), 200.0]
        no_roster = (.6 * ratings[s - 1][0].drop("NON-D1", errors="ignore")).reindex(names).fillna(floor[s - 1])
        start = np.r_[pre.reindex(names).fillna(no_roster).to_numpy(), ratings[s - 1][1]]
        out[int(s)] = {"names": np.array(names), "A": np.diag(w), "b": w * start, "seen": 300,
                       "day": str(x["gameday"].min())[:10], "season": int(s)}
    return out
