"""College basketball data: games, team box scores and betting lines (CollegeBasketballData.com), cached per season.

The free API key is the same one college football uses (cfbd_key.txt) and both sports share its 1,000 calls a month, so
finished seasons are downloaded once and each run only re-fetches the last few days (about 3 calls). Seasons are named
by the year they end: 2027 = the 2026-27 season. Spreads are HOME-favored-positive like everywhere else in this project.

    python cbb_data.py              # download anything missing and show coverage
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import cfb_client

BASE = "https://api.collegebasketballdata.com"
CACHE = Path("cache/cbb")
FIRST_SEASON = 2014
BOOKS = ["Draft Kings", "ESPN BET", "Caesars", "Bovada", "consensus", "teamrankings", "numberfire"]
CHUNK = {"/games": 40, "/lines": 40, "/games/teams": 14}     # days per call: the API returns at most 3,000 rows


def current_season() -> int:
    t = pd.Timestamp.now(tz="America/New_York")
    return t.year + (t.month >= 10)


def get(path: str, **params):
    for attempt in range(4):
        r = requests.get(BASE + path, params=params, timeout=90,
                         headers={"Authorization": f"Bearer {cfb_client.api_key()}", "Accept": "application/json"})
        if r.status_code == 200:
            return r.json()
        if r.status_code in (401, 403, 429):
            raise RuntimeError(f"CollegeBasketballData refused the request ({r.status_code}): {r.text[:120]}")
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def _windows(start: pd.Timestamp, end: pd.Timestamp, days: int):
    while start <= end:
        stop = min(start + pd.Timedelta(days=days), end + pd.Timedelta(days=1))
        yield start.strftime("%Y-%m-%dT00:00:00Z"), (stop - pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        start = stop


def _pull(path: str, season: int, start=None, end=None) -> list[dict]:
    start, end = pd.Timestamp(start or f"{season - 1}-11-01"), pd.Timestamp(end or f"{season}-04-15")
    out = []
    for a, b in _windows(start, end, CHUNK[path]):
        rows = get(path, season=season, startDateRange=a, endDateRange=b)
        if len(rows) >= 3000:                         # hit the row limit: split the window so nothing is lost
            mid = pd.Timestamp(a[:10]) + (pd.Timestamp(b[:10]) - pd.Timestamp(a[:10])) / 2
            rows = _pull(path, season, a[:10], mid.normalize()) + _pull(path, season, mid.normalize() + pd.Timedelta(days=1), b[:10])
        out += rows
    return out


# ---------------------------------------------------------------------------------------- one table per endpoint
def _games_rows(rows):
    keep = {"id": "game_id", "sourceId": "espn_id", "season": "season", "seasonType": "season_type", "tournament": "tournament",
            "startDate": "kickoff", "startTimeTbd": "tbd", "neutralSite": "neutral", "conferenceGame": "conference_game",
            "status": "status", "homeTeam": "home_team", "awayTeam": "away_team", "homeConference": "home_conf",
            "awayConference": "away_conf", "homePoints": "home_score", "awayPoints": "away_score", "venue": "venue",
            "city": "city", "state": "state"}
    d = pd.DataFrame(rows).reindex(columns=list(keep)).rename(columns=keep)
    for c in ("espn_id", "tournament"):
        d[c] = d[c].astype("string")
    return d


def _box_rows(rows):
    out = []
    for r in rows:
        s = r.get("teamStats") or {}
        if not s.get("possessions"):
            continue
        g = lambda k, f: (s.get(k) or {}).get(f)
        out.append({"game_id": r["gameId"], "team": r["team"], "minutes": r.get("gameMinutes"), "poss": s["possessions"],
                    "pts": g("points", "total"), "fga": g("fieldGoals", "attempted"), "fgm": g("fieldGoals", "made"),
                    "tpa": g("threePointFieldGoals", "attempted"), "tpm": g("threePointFieldGoals", "made"),
                    "fta": g("freeThrows", "attempted"), "ftm": g("freeThrows", "made"), "to": g("turnovers", "total"),
                    "oreb": g("rebounds", "offensive"), "dreb": g("rebounds", "defensive"), "ast": s.get("assists"),
                    "stl": s.get("steals"), "blk": s.get("blocks")})
    return pd.DataFrame(out)


def _agreed(ls, key, tol):
    """The preferred book's number, checked against the other books: some archived lines have home and away swapped.
    Two books that contradict each other settle nothing, so the number is dropped."""
    v = [float(l[key]) for l in ls if l.get(key) is not None]
    if not v:
        return np.nan
    if abs(v[0] - np.median(v)) <= tol:
        return v[0]
    return float(np.median(v)) if len(v) >= 3 else np.nan


def _line_rows(rows):
    out = []
    for r in rows:
        ls = sorted(r.get("lines") or [], key=lambda l: BOOKS.index(l["provider"]) if l["provider"] in BOOKS else 99)
        if not ls:
            continue
        ml = next((l for l in ls if l.get("homeMoneyline") is not None and l.get("awayMoneyline") is not None), {})
        spread, h, a = -_agreed(ls, "spread", 2.5), ml.get("homeMoneyline"), ml.get("awayMoneyline")
        # a clear moneyline favorite getting 2+ points means one of the two is swapped: trust neither
        if h is not None and abs(h - a) > 60 and abs(spread) >= 2 and (h < a) != (spread > 0):
            spread, h, a = np.nan, None, None
        out.append({"game_id": r["gameId"], "spread_line": spread, "open_spread": -_agreed(ls, "spreadOpen", 4),
                    "total_line": _agreed(ls, "overUnder", 4), "open_total": _agreed(ls, "overUnderOpen", 6),
                    "home_moneyline": h, "away_moneyline": a, "book": ls[0]["provider"], "books": len(ls)})
    d = pd.DataFrame(out)
    return d.astype({"home_moneyline": float, "away_moneyline": float}) if len(d) else d


TABLES = {"games": ("/games", _games_rows, ["game_id"]), "box": ("/games/teams", _box_rows, ["game_id", "team"]),
          "lines": ("/lines", _line_rows, ["game_id"])}


def table(name: str, season: int, refresh: bool = False) -> pd.DataFrame:
    """A season's table from the cache. refresh=True re-fetches the days since the last run (and a week ahead)."""
    path, shape, key = TABLES[name]
    f = CACHE / f"{name}_{season}.parquet"
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    if not old.empty and not refresh:
        return old
    CACHE.mkdir(parents=True, exist_ok=True)
    if old.empty:
        new = shape(_pull(path, season))
    else:
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        last = pd.Timestamp(f.stat().st_mtime, unit="s").normalize()
        new = shape(_pull(path, season, min(last, today) - pd.Timedelta(days=4), today + pd.Timedelta(days=7)))
        new = pd.concat([old, new], ignore_index=True) if not new.empty else old
    if new.empty:
        return new
    new = new.drop_duplicates(key, keep="last").reset_index(drop=True)
    new.to_parquet(f)
    return new


def teams(season: int) -> pd.DataFrame:
    f = CACHE / f"teams_{season}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(get("/teams", season=season))
    keep = {"sourceId": "espn_id", "school": "team", "mascot": "mascot", "abbreviation": "abbr", "primaryColor": "color",
            "secondaryColor": "alt_color", "conference": "conference"}
    d = d.reindex(columns=list(keep)).rename(columns=keep)
    d.to_parquet(f)
    return d


def _people_rows(name: str, season: int, rows: list[dict]) -> pd.DataFrame:
    if name == "players":
        d = pd.DataFrame([(season, r["team"], r["athleteId"], r["minutes"], (r.get("winShares") or {}).get("totalPer40")) for r in rows],
                         columns=["season", "team", "player_id", "minutes", "ws40"])
        return d.astype({"minutes": float, "ws40": float})
    if name == "roster":                               # Division I teams only: the others have no conference here
        return pd.DataFrame([(t["team"], p["id"]) for t in rows if t.get("conference") for p in t["players"]], columns=["team", "player_id"])
    return pd.DataFrame([(r["committedTo"]["name"], r["stars"], r["rating"]) for r in rows if r.get("committedTo")],
                        columns=["team", "stars", "rating"])


PEOPLE = {"players": ("/stats/player/season", "season"), "roster": ("/teams/roster", "season"), "recruits": ("/recruiting/players", "year")}


def people(name: str, season: int) -> pd.DataFrame:
    """Player seasons, rosters or recruits: one call each, kept for good. The current rosters are renewed every two weeks."""
    f = CACHE / f"{name}_{season}.parquet"
    old = name == "roster" and season == current_season() and f.exists() and time.time() - f.stat().st_mtime > 14 * 86400
    if f.exists() and not old:
        return pd.read_parquet(f)
    path, key = PEOPLE[name]
    try:
        d = _people_rows(name, season, get(path, **{key: season}))
    except (requests.RequestException, RuntimeError):
        if not old:
            raise
        return pd.read_parquet(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f)
    return d


if __name__ == "__main__":
    t = time.time()
    jobs = [(n, s) for s in range(FIRST_SEASON, current_season() + 1) for n in TABLES]
    with ThreadPoolExecutor(4) as ex:                  # a few at a time, to be polite
        done = dict(zip(jobs, ex.map(lambda j: table(*j), jobs)))
    for s in range(FIRST_SEASON, current_season() + 1):
        g, b, l = (done[(n, s)] for n in ("games", "box", "lines"))
        print(s, "games", len(g), "box rows", len(b), "lined", len(l), "openers", 0 if l.empty else int(l["open_spread"].notna().sum()))
    print(get("/info")["remainingCalls"], "API calls left this month;", round(time.time() - t), "s")
