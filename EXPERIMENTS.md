# Model experiments (football)

Every idea tested, with the result and the decision, so nothing failed gets tried again by accident (see CLAUDE.md).
"Holdout" means seasons the model never trained on. Records are against the spread unless noted.

| Date | Idea | Result | Decision |
|---|---|---|---|
| 2026-10-01 | NFL: injury report (regular starters out, by unit) | every-game spread picks 51.5% -> 52.5%; value spread bets 54.3% -> 56.3% (139-108) | shipped |
| 2026-10-01 | NFL: wind and cold for totals | model-only totals error 13.434 -> 13.399; market-adjusted totals unchanged | shipped |
| 2026-10-01 | College: returning QB production, transfer portal talent, incoming QB | picks 3+ pts off the open 53.8% -> 54.7% | shipped |
| 2026-10-01 | NFL: retune rating half-lives and season carry-over | about 0.004 pts better on 2018-22, totals worse on 2023+ | not shipped |
| 2026-10-05 | NFL totals: run/pass mix, turnovers | holdout totals error 13.193 -> 13.199 / 13.194 | not shipped |
| 2026-10-05 | College: new head coach (early season) | margin error 16.642 -> 16.628; picks 3+ off the open 54.7% -> 54.8% | shipped |
| 2026-10-06 | NFL: success rate split into passing and rushing | holdout error 12.970 -> 12.970 / 12.973 | not shipped |
| 2026-10-13 | College: rate each FCS team individually (all teams, all games) | FCS error better, FBS games slightly worse | not shipped |
| 2026-10-13 | College: individual FCS ratings, only for games involving an FCS team | holdout FCS error vs Vegas +2.53 -> +1.68; FBS unchanged; ATS vs close 50.1% -> 51.0% | shipped |
| 2026-10-13 | College: incoming transfers' production at their previous school (early season) | holdout weeks 1-6 error vs Vegas +1.48 -> +1.28; holdout ATS 51.1% -> 51.8%; 2021-23 slightly worse | shipped |
| 2026-10-13 | Market bias: fade the team that beat last week's line by 14+ more | college 49.7% / 51.5%; NFL 50.4% (2016-23) / 55.1% (2024-26) | no edge (fails the discovery years) |
| 2026-10-13 | Market bias: bet against brand-name teams | college 47.2% / 52.3%; NFL 46.1% / 49.0% | no edge |
| 2026-10-21 | NFL: inexperienced QBs start from backup level (ramp over 500 dropbacks) | holdout QB-change error 14.188 -> 14.093, but holdout ATS 49.8% -> 49.3% and tuning-years error slightly worse | not shipped |
| 2026-10-21 | NFL player props (pass/rush/rec yards, receptions) vs ESPN BET / DraftKings lines 2024-26 | book lines more accurate than our projections in every market; passing yards looked good on 2024 but failed 2025-26 (open +1.3% on 217 bets, later -8.5% on 179); top 3 per game about break-even (858 bets, -1.1% / +0.8%); rushing unders passed (561 bets, 55.8%) but all unders, tracking a market-wide trend (unders hit 50.7% / 54.7% / 58.3% in 2024/25/26); requiring our projection below the line: 57.1% on 317 bets in 2025-26 | rushing unders shipped as a labeled paper trade only |
| 2026-10-21 | Props: every game's top 3 rushing unders, labeled pick (projection below line) or lean (at/above) | 2025-26: picks 57.3% on 309 bets (+7.9%), leans 55.0% on 320 (+4.0%); both about 51% in 2024; covers every game with usable lines | shipped as the paper trade, confidence shown per prop |
| 2026-11-04 | Line moved 2+ pts against our side since the open (skip those picks) | NFL: those picks 47.2% (2024, 36 games) and 43.7% (2025-26, 71); dropping them 48.6% -> 50.0% on 2025-26. College: 44.5% (2021-23) but 51.0% (2024-26) | NFL: use as guidance when giving picks (small sample, no site flag); college: no edge |
| 2026-11-04 | College: do picks do better in low-attention games (weeknight non-power-conference, FCS)? | low-attention 50.4% vs 50.5% (2016-23), 48.4% vs 52.6% (2024-26) | no edge |
| 2026-11-04 | College: rest days, bye weeks, away travel distance, time zones crossed | holdout 2024-26 error vs Vegas +0.830 -> +0.813, ATS 51.7% -> 51.8%; 2016-23 error +0.774 -> +0.769; full backtest ATS vs close 50.8% -> 51.0%, model-vs-close information t 1.9 -> 2.1 | shipped |
| 2026-11-04 | NFL: turnover luck (fumbles lost vs the league's 43.7% recovery share; INTs vs 19.3% of defended passes) | holdout 2023+ error vs Vegas +0.338 -> +0.338 (fumbles) / +0.345 (fumbles + INTs); 2018-22 slightly worse | not shipped (market and ratings already discount it) |
| 2026-11-04 | College: havoc rate (TFLs, sacks, forced fumbles, INTs, breakups per play; API data usable from 2016) | holdout 2024-26 error vs Vegas +0.813 -> +0.813; 2016-23 +0.769 -> +0.774 | not shipped |
| 2026-11-04 | NFL: special teams, net EPA on punts and kickoffs (field goals and extra points too noisy: all special teams made 2018-22 slightly worse) | passed the preset test: holdout 2023+ error vs Vegas +0.338 -> +0.320, model-only ATS 49.2% -> 49.6%; 2018-22 +0.169 -> +0.159. But the site's market-adjusted picks got worse on the same games: 2018-22 691-587 (54.1%) -> 675-603 (52.8%), 2023+ 453-459 (49.7%) -> 450-462 (49.3%) | not shipped (no gain in the picks we bet) |
| 2026-11-04 | Gameday betting: which posted picks still win at the gameday (closing) line? Subsets: line moved our way, unchanged, moved against; model-only number still 3+ (college) / 2+ (NFL) off the gameday line | college backtest, every pick 50.4% (2021-23) / 51.6% (2024-26); best subset (line moved our way) 51.4% / 52.8%; model still 3+ off 49.7% / 51.2%. NFL backtest 54.7% (2024) / 43.9% (2025-26), no subset holds up. Live 2026 first-posted picks graded at the close: college 123-102 (54.7%), NFL 29-27 (51.8%) | no gameday filter found; a bigger gameday disagreement does not mean a better pick |
| 2026-11-04 | College: detect QB changes from passing box scores (last game started by someone other than the season's main QB; plain and weighted by the main QB's share of attempts) | 2,418 of 11,260 games had a change on one side. Holdout 2024-26 error vs Vegas +0.808 -> +0.805 / +0.804, but model-only ATS 51.8% -> 51.7% / 51.6% and site picks 1214-1113 -> 1210-1117 / 1212-1115; 2016-23 error worse (+0.729 -> +0.732 / +0.731). Seen afterwards, not a preset test: our picks in QB-change games went 896-924 (49.2%) vs about 51.5% in the rest | not shipped; box scores cached in cache/cfb/passers_* |
| 2026-12-14 | Is the live weekly pipeline broken? (live vs backtest predictions for the same 2026 college games) | weeks 5-9, 291 games: model margins correlate 0.993, average gap 1.0 pt; live picks 140-143 (49.5%) vs backtest 146-140 (51.0%) on the same games | no bug: the gap is the model |
| 2026-12-14 | NFL: skip weeks 17-18 (teams resting starters)? | backtest site picks 60-46 (56.6%) in 2018-22, 49-47 (51.0%) in 2023-25 | no skip needed |
| 2026-12-15 | College: post picks for bowls and the playoff? (preset rule: error vs Vegas within 0.5 pts of the regular-season gap in both periods, spread picks at least 50%) | 400 bowls: spread 204-191 (51.6%), winners 64.8% (75.9% in the regular season), totals 198-200. Error vs Vegas +1.13 vs +0.73 regular (2016-23, passes), +1.59 vs +0.60 (2024-25, 92 games, fails); spread 45-45 in 2024-25 | not shipped as regular picks; at the user's request shown on the site labeled "not tested well enough to bet", no value bets, own record in output/cfb/bowl_ledger.csv |
| 2026-12-30 | College totals: wind above 10 mph and degrees below 40F (the NFL's two inputs; Open-Meteo history for 10,421 outdoor games). Preset rule: error lower in both periods, and site total picks no worse in 2016-23 and better in 2024-26 | 2016-23: error vs Vegas +0.253 -> +0.216, site picks 3056-3102 (49.6%) -> 3106-3052 (50.4%). 2024-26: error +0.190 -> +0.194, picks 1336-1290 (50.9%) -> 1330-1296 (50.6%). The 3-point rule at the close, 2021-25: 603-524 (53.5%) -> 632-543 (53.8%) | not shipped (fails 2024-26). Caveat: the archive's wind runs about 1 mph lighter from 2024, so its method may have changed; a retest needs one consistent source and 2027 games. Cached in cache/cfb/weather_history.parquet |
| 2026-12-30 | College basketball, first version: daily team ratings (efficiency, luck-adjusted efficiency, pace, results, past lines), rest, neutral courts. Preset rule: settings chosen on 2016-2021 only, holdout 2022-2026 run once; bets switched on per market only if the published number is no worse than the closing line and picks win more than 52.4% | holdout, 27,481 games: spread picks 14,078-13,327 (51.4%), published number +0.005 pts vs the closing line; totals 13,935-13,502 (50.8%), -0.000 pts. Winners 73%. 2026-27 to Dec 29: spread 1,097-1,187 (48.0%), totals 1,161-1,123 (50.8%) | fails for both markets: shown on the site as "not tested well enough to bet", no value bets |
| 2026-12-30 | College basketball, extras tried on 2016-2021: stronger luck adjustment, a 20-day form rating, team-specific home edges | form lowered model error (spread +0.173 -> +0.169, totals +0.134 -> +0.125) but not the pick record (50.9% -> 50.8%, 51.6% -> 51.6%); the others changed nothing | not shipped |

## Queued

- College: skip picks in games where a team just changed quarterbacks (found after the fact at 49.2%;
  judge only on games after 2026-11-04, with the cached box scores)
- College totals, the 3-point rule (written 2026-12-30; judge only on the 2027 regular season onward). When the model's
  total is 3+ points from the opening total, take the model's side. Found by looking back, so the past record is not
  proof: 2021-25 at the opener 625-507 (55.2%), the same games at the closing line 603-524 (53.5%). 2026 openers look
  posted before the previous week's games (line moves follow last week's totals, correlation 0.32 vs about 0 before),
  so 2026 at the opener is not counted. Paper trade. Pass = above 52.4% at the closing line on at least 150 bets, and
  positive average CLV from the first line we log. The threshold stays at 3; an opener counts as bettable only if our
  own snapshot shows it.
- College basketball: who is on the roster (rule written 2026-12-30, before testing). Why: model error vs the line in
  November grew from +0.38 pts (2022-23) to +0.85 (2026-27) while the share of last season's minutes that returned fell
  from 60% to 26%. Idea: a preseason strength for each team from last season's rating, returning players, transfers
  (valued by minutes, win shares and their old team's level) and recruits, fitted only on earlier seasons, used as the
  starting point of a results rating and of a market rating. Pick the version and settings on 2016-2021 only. Then one
  run on 2022 to Dec 29, 2026. Ship only if, in both periods, (a) the model's own spread error in November-December is
  lower (paired t above 2 in the later period), (b) the site's market-adjusted spread picks win no less often than now on
  the same games, and (c) the published number's error is not higher. The later seasons were already used once for the
  first version, so even a pass does not switch bets on: only picks logged live from the change on can do that.
  Chosen on 2016-2021, before the later seasons were run: both roster ratings added to the current inputs (start worth 7
  games with a 120-day half-life for results, 0.7 games and 15 days for spreads). There the error vs the line went from
  +0.318 to +0.091 pts in November-December and +0.173 to +0.082 overall; site picks 50.8% to 51.4%.
