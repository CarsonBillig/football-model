"""One command, every week, for both sports:

    python update_model.py              # NFL + college + basketball: grade -> retrain -> predict -> rebuild docs/index.html
    python update_model.py --cbb-only   # college basketball only (today's games), then rebuild the site; run it on game days
    python update_model.py --backtest   # also rerun the walk-forward backtests first (several minutes; do this monthly)
    python update_model.py --nfl-only   # skip college (e.g. if the CollegeFootballData key is missing)

Run it any time before kickoff; re-running refreshes picks for games that haven't started and locks the rest.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import backtest
import grade
import predict
import site_builder
import train_final


def basketball(run_backtest=False):
    import cbb_model
    import cbb_pipeline
    if run_backtest or not (cbb_model.OUT / "oos_predictions.parquet").exists():
        print("\n### College basketball backtest"); cbb_model.main()
    print("\n### College basketball: grade, train, predict")
    cbb_pipeline.run()


def main(run_backtest=False, season=None, week=None, college=True):
    if run_backtest or not Path("output/oos_predictions.csv").exists():
        print("\n### NFL backtest"); backtest.main()
    print("\n### NFL: grading pick history"); grade.main()
    print("\n### NFL: training (all completed games + graded picks)"); train_final.main()
    print("\n### NFL: predicting"); predict.run(season, week, build_site=False)
    if college:
        import cfb_model
        import cfb_pipeline
        if run_backtest or not Path("output/cfb/oos_predictions.csv").exists():
            print("\n### College backtest"); cfb_model.main()
        print("\n### College: grade, train, predict"); cfb_pipeline.run()
    print("\n### NFL player props (experiment, paper trade)")
    try:
        import json
        import props_live
        cur = json.loads(Path("output/current.json").read_text())
        props_live.run(cur["season"], cur["week"])
    except Exception as e:                       # the experiment must never stop the weekly picks
        print(f"  (prop experiment skipped: {e})")
    if college:
        try:
            basketball(run_backtest)
        except Exception as e:                   # a basketball problem must never stop the football picks
            print(f"  (basketball skipped: {e})")
    print("\n### website"); print(f"site: {site_builder.build().resolve()}")
    import sheets_export
    print(f"pick history for Google Sheets: {sheets_export.export().resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--nfl-only", action="store_true")
    ap.add_argument("--cbb-only", action="store_true")
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    a = ap.parse_args()
    if a.cbb_only:
        basketball(a.backtest)
        print(f"\nsite: {site_builder.build().resolve()}")
    else:
        main(a.backtest, a.season, a.week, not a.nfl_only)
