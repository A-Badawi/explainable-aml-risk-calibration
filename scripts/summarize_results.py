"""Validate and summarize the saved final result table; standard library only."""
import csv
from pathlib import Path
from math import isclose

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "final_dnn_realistic_test_calibration_results.csv"

def main():
    with TABLE.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    baseline = rows[0]
    for row in rows:
        tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
        n = tn + fp + fn + tp
        assert n == 997402 and tp + fn == 1247
        assert int(row["alerts"]) == fp + tp
        for key, actual in (
            ("recall", tp / (tp + fn)),
            ("precision", tp / (tp + fp)),
            ("alert_rate", (tp + fp) / n),
        ):
            assert isclose(float(row[key]), actual, abs_tol=0.00000051)
        brier_drop = 100 * (1 - float(row["brier_score"]) / float(baseline["brier_score"]))
        loss_drop = 100 * (1 - float(row["log_loss"]) / float(baseline["log_loss"]))
        print(f'{row["model"]}: recall={float(row["recall"]):.2%}, '
              f'precision={float(row["precision"]):.2%}, alerts={fp + tp:,}, '
              f'Brier reduction={brier_drop:.2f}%, log-loss reduction={loss_drop:.2f}%')

if __name__ == "__main__":
    main()
