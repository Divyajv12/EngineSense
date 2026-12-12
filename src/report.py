import argparse
from datetime import datetime
from pathlib import Path

from src.data_loader import load_cmapss_file
from src.alerts import score_incoming_data


def generate_health_report(
    input_file="data/test_FD001.txt",
    data_dir="data",
    reports_dir="reports",
    period="daily",
):
    incoming_df = load_cmapss_file(input_file)
    summary_df, alerts_df = score_incoming_data(incoming_df, data_dir=data_dir, reports_dir=reports_dir)

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "fleet_health_report.csv"
    html_path = out_dir / "fleet_health_report.html"
    summary_df.to_csv(csv_path, index=False)

    counts = summary_df["status"].value_counts().to_dict()
    n_crit = counts.get("CRITICAL", 0)
    n_warn = counts.get("WARNING", 0)
    n_norm = counts.get("NORMAL", 0)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    alerts_table_html = (
        alerts_df[["engine_id", "cycle", "status", "failure_prob", "pred_rul", "message"]].to_html(
            index=False, border=1
        )
        if not alerts_df.empty
        else "<p>No active alerts.</p>"
    )
    fleet_table_html = summary_df.to_html(index=False, border=1)

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>EngineSense {period.title()} Health Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; }}
    h1, h2 {{ margin-bottom: 8px; }}
    .summary {{ background: #f4f6f8; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #ccc; padding: 6px 8px; text-align: left; }}
    th {{ background: #eaeef2; }}
  </style>
</head>
<body>
  <h1>EngineSense - {period.title()} Fleet Health Report</h1>
  <p>Generated: {timestamp} | Source: {input_file}</p>

  <div class="summary">
    <strong>Total Engines Monitored:</strong> {len(summary_df)} &nbsp;|&nbsp;
    <strong>CRITICAL:</strong> {n_crit} &nbsp;|&nbsp;
    <strong>WARNING:</strong> {n_warn} &nbsp;|&nbsp;
    <strong>NORMAL:</strong> {n_norm}
  </div>

  <h2>Active Maintenance Alerts ({len(alerts_df)})</h2>
  {alerts_table_html}

  <h2>Full Engine Status Summary</h2>
  {fleet_table_html}
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")

    print(f"Saved {period} CSV report:  {csv_path}")
    print(f"Saved {period} HTML report: {html_path}")
    return csv_path, html_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate EngineSense fleet health report.")
    parser.add_argument("--input", default="data/test_FD001.txt", help="Path to incoming sensor data")
    parser.add_argument("--period", default="daily", choices=["daily", "weekly"], help="Report schedule label")
    args = parser.parse_args()
    generate_health_report(input_file=args.input, period=args.period)
