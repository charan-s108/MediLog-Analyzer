"""
main.py
-------
MediLog Analyzer — Command Line Interface

Usage:
    python main.py --records 500 --output reports/
    python main.py --input data/my_logs.csv --contamination 0.10
    python main.py --records 300 --format pdf
    python main.py --records 300 --format html
    python main.py --records 300 --format both   (default)
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).parent / "src"))

from medilog import LogParser, AnomalyDetector, ReportGenerator, generate_logs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="medilog",
        description="MediLog Analyzer — Medical device log anomaly detection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Generate 500 mock logs, run analysis
  python main.py --records 1000           # Use 1000 mock records
  python main.py --input data/logs.csv    # Analyze your own CSV
  python main.py --contamination 0.10     # Expect ~10% anomalies
  python main.py --format pdf             # PDF report only
        """,
    )
    parser.add_argument(
        "--input", "-i", type=str, default=None,
        help="Path to a CSV log file. If omitted, mock data is generated.",
    )
    parser.add_argument(
        "--records", "-n", type=int, default=500,
        help="Number of mock records to generate (ignored if --input is set). Default: 500",
    )
    parser.add_argument(
        "--contamination", "-c", type=float, default=0.08,
        help="Expected anomaly fraction for Isolation Forest (0.01–0.49). Default: 0.08",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="reports",
        help="Output directory for reports. Default: reports/",
    )
    parser.add_argument(
        "--format", "-f", choices=["pdf", "html", "both"], default="both",
        help="Report output format. Default: both",
    )
    parser.add_argument(
        "--save-csv", action="store_true",
        help="Save generated mock data to data/generated_logs.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("\n╔══════════════════════════════════════╗")
    print("║        MediLog Analyzer v1.0         ║")
    print("║  Medical Device Log Anomaly Detector ║")
    print("╚══════════════════════════════════════╝\n")

    # ── Step 1: Load or generate data ────────────────────────────────
    parser = LogParser()

    if args.input:
        print(f"[1/4] 📂 Loading logs from: {args.input}")
        df = parser.from_csv(args.input)
    else:
        print(f"[1/4] 🔧 Generating {args.records} mock medical device records...")
        raw = generate_logs(n_records=args.records)
        df  = parser.from_dataframe(raw)

        if args.save_csv:
            csv_path = Path("data") / "generated_logs.csv"
            csv_path.parent.mkdir(exist_ok=True)
            raw.to_csv(csv_path, index=False)
            print(f"      💾 Mock data saved to: {csv_path}")

    if parser.parse_errors:
        for warn in parser.parse_errors:
            print(f"      ⚠️  {warn}")

    print(f"      ✅ Loaded {len(df):,} valid records.")

    # ── Step 2: Detect anomalies ──────────────────────────────────────
    print(f"\n[2/4] 🔍 Running Isolation Forest (contamination={args.contamination})...")
    detector = AnomalyDetector(contamination=args.contamination)
    result   = detector.detect(df)

    print(f"      ✅ Detected {result.anomaly_count} anomalies "
          f"({result.anomaly_rate * 100:.1f}% of records).")

    if result.per_device_stats:
        print("      📊 Breakdown by device:")
        for dev, cnt in sorted(result.per_device_stats.items(), key=lambda x: -x[1]):
            print(f"         • {dev:<20} {cnt} anomalies")

    # ── Step 3: Generate reports ──────────────────────────────────────
    print(f"\n[3/4] 📄 Generating {args.format.upper()} report(s) → {args.output}/")
    gen = ReportGenerator(output_dir=args.output)
    fname = f"medilog_report_{__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if args.format in ("pdf", "both"):
        pdf_path = gen.to_pdf(result, filename=fname)
        print(f"      ✅ PDF  → {pdf_path}")

    if args.format in ("html", "both"):
        html_path = gen.to_html(result, filename=fname)
        print(f"      ✅ HTML → {html_path}")

    # ── Step 4: Done ──────────────────────────────────────────────────
    print("\n[4/4] ✅ Analysis complete!\n")


if __name__ == "__main__":
    main()
