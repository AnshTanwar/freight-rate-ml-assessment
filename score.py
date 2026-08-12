"""
score.py — Validates submission files and produces the December prediction chart.

Usage:
    python score.py --predictions validation_predictions.csv \
                    --december-predictions december-chart-inputs.csv
"""

import argparse, sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

def validate_predictions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert "load_id"        in df.columns, "Missing column: load_id"
    assert "predicted_rate" in df.columns, "Missing column: predicted_rate"
    assert df["load_id"].nunique() == len(df), "Duplicate load_ids found"
    assert df["predicted_rate"].notna().all(), "NaN values in predicted_rate"
    assert (df["predicted_rate"] > 0).all(), f"Non-positive rates found: {(df['predicted_rate']<=0).sum()}"
    print(f"  ✓ {path}: {len(df):,} rows  "
          f"mean=${df['predicted_rate'].mean():.2f}  "
          f"std=${df['predicted_rate'].std():.2f}  "
          f"range=[${df['predicted_rate'].min():.2f}, ${df['predicted_rate'].max():.2f}]")
    return df


def validate_december(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    assert "predicted_rate" in df.columns, "Missing column: predicted_rate"
    assert df["predicted_rate"].notna().all(), "NaN values in predicted_rate"
    assert len(df) == 31, f"Expected 31 rows (all December days), got {len(df)}"
    assert (df["date"].dt.month == 12).all(), "Not all dates are in December"
    assert (df["date"].dt.year == 2025).all(), "Not all dates are in 2025"
    assert (df["predicted_rate"] > 0).all(), "Non-positive rates found"
    print(f"  ✓ {path}: {len(df)} rows  "
          f"mean=${df['predicted_rate'].mean():.2f}  "
          f"range=[${df['predicted_rate'].min():.2f}, ${df['predicted_rate'].max():.2f}]")
    return df


def make_december_chart(dec_df: pd.DataFrame, out_dir: Path) -> Path:
    """Produce the December daily rate chart for the Lexington→Fort Wayne route."""
    fig, ax = plt.subplots(figsize=(14, 6))

    dates = pd.to_datetime(dec_df["date"])
    rates = dec_df["predicted_rate"].values

    # Weekend shading
    for _, row in dec_df.iterrows():
        d = pd.to_datetime(row["date"])
        if d.dayofweek >= 5:
            ax.axvspan(d - pd.Timedelta("0.4d"), d + pd.Timedelta("0.4d"),
                       alpha=0.07, color="grey", linewidth=0)

    # Main prediction line
    ax.plot(dates, rates, "o-", color="#1565C0", linewidth=2.5,
            markersize=7, markerfacecolor="white", markeredgewidth=2,
            label="Predicted daily rate", zorder=5)

    # Confidence band (±5%)
    ax.fill_between(dates, rates * 0.95, rates * 1.05,
                    alpha=0.15, color="#1565C0", label="±5% band")

    # Annotate min and max
    idx_min = np.argmin(rates); idx_max = np.argmax(rates)
    ax.annotate(f"${rates[idx_min]:.0f}",
                xy=(dates.iloc[idx_min], rates[idx_min]),
                xytext=(0, -22), textcoords="offset points",
                ha="center", fontsize=9, color="#E53935",
                arrowprops=dict(arrowstyle="-", color="#E53935", lw=1.2))
    ax.annotate(f"${rates[idx_max]:.0f}",
                xy=(dates.iloc[idx_max], rates[idx_max]),
                xytext=(0, +14), textcoords="offset points",
                ha="center", fontsize=9, color="#2E7D32",
                arrowprops=dict(arrowstyle="-", color="#2E7D32", lw=1.2))

    # Formatting
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    plt.xticks(rotation=30, ha="right", fontsize=9)

    pickup   = dec_df["pickup"].iloc[0]   if "pickup"   in dec_df.columns else "Lexington"
    delivery = dec_df["delivery"].iloc[0] if "delivery" in dec_df.columns else "Fort Wayne"
    equip    = dec_df["equipment"].iloc[0] if "equipment" in dec_df.columns else "Dry Van"
    distance = dec_df["distance"].iloc[0]  if "distance"  in dec_df.columns else 360

    ax.set_title(
        f"{pickup} → {delivery}  |  {equip}  |  {distance:.0f} miles\n"
        f"December 2025 Daily Rate Predictions",
        fontsize=13, fontweight="bold", pad=14
    )
    ax.set_ylabel("Predicted Rate ($)", fontsize=11)
    ax.set_xlabel("")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_ylim(rates.min() * 0.93, rates.max() * 1.07)

    # Stats box
    stats_txt = (f"Mean:   ${rates.mean():.0f}\n"
                 f"Min:    ${rates.min():.0f}\n"
                 f"Max:    ${rates.max():.0f}\n"
                 f"Spread: ${rates.max()-rates.min():.0f}")
    ax.text(0.02, 0.97, stats_txt, transform=ax.transAxes,
            fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#9E9E9E", alpha=0.9))

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "candidate_december.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Validate and score freight rate predictions.")
    parser.add_argument("--predictions",         required=True,
                        help="Path to validation_predictions.csv")
    parser.add_argument("--december-predictions", required=True,
                        help="Path to december-chart-inputs.csv (with predicted_rate filled)")
    args = parser.parse_args()

    print("\n=== Validating submission files ===")
    try:
        pred_df = validate_predictions(args.predictions)
    except Exception as e:
        print(f"  ✗ FAILED validating {args.predictions}: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        dec_df = validate_december(args.december_predictions)
    except Exception as e:
        print(f"  ✗ FAILED validating {args.december_predictions}: {e}", file=sys.stderr)
        sys.exit(1)

    print("\n=== Generating December chart ===")
    out_path = make_december_chart(dec_df, Path("scorer_results"))
    print(f"  ✓ Chart saved: {out_path}")

    print("\n=== Summary ===")
    print(f"  Validation predictions : {len(pred_df):,} loads  ✓")
    print(f"  December predictions   : {len(dec_df)} days   ✓")
    print(f"  Chart                  : {out_path}  ✓")
    print("\nAll checks passed. Ready to submit.\n")


if __name__ == "__main__":
    main()
