# 🏥 **MediLog Analyzer** — Medical Device Log Anomaly Detection

> **Patient Log Monitoring & Anomaly Detection for Medical Devices**

[![CI](https://github.com/charan-s108/medilog-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/charan-s108/medilog-analyzer/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Coverage](https://img.shields.io/badge/coverage-98%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 🎯 **What is this project?**

MediLog Analyzer is a **Python CLI tool** that ingests, parses and analyzes medical device logs to detect anomalous readings using machine learning. It generates automated **PDF and HTML diagnostic reports** — built with a focus on clean code, testability, and a real-world software development lifecycle.

🔍 **Anomaly Detection** — Isolation Forest (scikit-learn) identifies statistically unusual device readings  
📊 **PDF Reports** — Professional diagnostic reports via ReportLab  
🌐 **HTML Reports** — Interactive web reports with responsive design  
🧪 **Mock Data Generator** — Simulates 5 device types: ECG Monitor, Infusion Pump, Ventilator, Pulse Oximeter, BP Monitor  
✅ **High Test Coverage** — 48 unit + integration tests, 98% coverage via pytest  
🔧 **Clean CLI** — Full argparse interface with sensible defaults  
📁 **CSV Support** — Analyze your own log files

---

## 🤖 **Anomaly Detection Model**

MediLog Analyzer uses **Isolation Forest**, an unsupervised machine learning algorithm from scikit-learn, for detecting anomalies in medical device logs.

### Why Isolation Forest?

| Reason | Explanation |
|---|---|
| **Unsupervised Learning** | No need for labeled training data — perfect for real-world logs where anomalies are rare and unlabeled |
| **High-Dimensional Data** | Efficiently handles multivariate data (timestamp, device type, metric values) without feature engineering |
| **Outlier Sensitivity** | Designed specifically for anomaly detection, isolating outliers by randomly partitioning data |
| **Scalability** | Linear time complexity O(n) — processes thousands of log entries quickly |
| **No Assumptions** | Doesn't assume normal distribution of data, unlike statistical methods |
| **Contamination Parameter** | Allows tuning expected anomaly rate (0.01–0.49) for different medical scenarios |

### How It Works

1. **Random Partitioning** — Algorithm builds isolation trees by randomly selecting features and split values
2. **Path Length** — Anomalies require fewer splits to isolate (shorter path lengths)
3. **Scoring** — Anomalies get scores closer to 1, normal points closer to 0
4. **Thresholding** — Points above contamination threshold are flagged as anomalies

This approach is ideal for medical device monitoring where anomalies are sparse and critical to detect early.

---

## 🏗️ **Project Structure**

```
medilog-analyzer/
├── src/
│   └── medilog/
│       ├── __init__.py          # Public API exports
│       ├── data_generator.py    # Mock medical device log generation
│       ├── parser.py            # CSV/DataFrame ingestion & validation
│       ├── detector.py          # Isolation Forest anomaly detection
│       └── reporter.py          # PDF & HTML report generation
├── tests/
│   ├── __init__.py
│   └── test_medilog.py          # 48 unit + integration tests
├── data/                        # Input CSV files (gitignored if generated)
├── reports/                     # Generated PDF/HTML output
├── docs/                        # Additional documentation
├── main.py                      # CLI entrypoint
├── requirements.txt
├── pytest.ini
└── .github/
    └── workflows/
        └── ci.yml               # GitHub Actions CI (Python 3.10–3.12)
```

---

## ⚡ **Tech Stack**

| Tool | Purpose |
|---|---|
| **Python 3.10+** | Core language |
| **scikit-learn** | Isolation Forest anomaly detection |
| **pandas** | Data ingestion, manipulation, analysis |
| **ReportLab** | PDF report generation |
| **pytest + pytest-cov** | Unit & integration testing, coverage |
| **GitHub Actions** | CI across Python 3.10, 3.11, 3.12 |

---

## 🚀 **Quick Start**

### 1. Clone the repository

```bash
git clone https://github.com/charan-s108/medilog-analyzer.git
cd medilog-analyzer
```

### 2. Set up environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the analyzer

```bash
# Analyze 500 mock records and generate both PDF + HTML reports
python main.py

# Quick demo with 100 records, HTML only
python main.py --records 100 --format html
```

---

## 🖥️ **Usage**

```
python main.py [OPTIONS]

Options:
  -i, --input FILE          Path to a CSV log file (skips mock generation)
  -n, --records INT         Number of mock records to generate (default: 500)
  -c, --contamination FLOAT Expected anomaly fraction, 0.01–0.49 (default: 0.08)
  -o, --output DIR          Output directory for reports (default: reports/)
  -f, --format              Report format: pdf | html | both (default: both)
      --save-csv            Save generated mock data to data/generated_logs.csv
```

### Examples

```bash
# Generate 1000 mock records with 10% expected anomaly rate
python main.py --records 1000 --contamination 0.10

# Analyze your own CSV file
python main.py --input data/my_device_logs.csv --format pdf

# Generate data, save it, and produce both reports
python main.py --records 500 --save-csv --format both

# Minimal run — just HTML, 200 records
python main.py -n 200 -f html
```

### CSV Input Format

If supplying your own log file via `--input`, the CSV must have these columns:

| Column | Type | Example |
|---|---|---|
| `timestamp` | datetime string | `2025-01-15 08:32:11` |
| `device_id` | string | `ECG-001` |
| `device_type` | string | `ECG_MONITOR` |
| `metric_name` | string | `heart_rate` |
| `metric_value` | float | `98.5` |
| `status` | string | `OK` |

---

## 📄 **Sample Output**

```
╔══════════════════════════════════════╗
║        MediLog Analyzer v1.0         ║
║  Medical Device Log Anomaly Detector ║
╚══════════════════════════════════════╝

[1/4] 🔧 Generating 500 mock medical device records...
      ✅ Loaded 500 valid records.

[2/4] 🔍 Running Isolation Forest (contamination=0.08)...
      ✅ Detected 40 anomalies (8.0% of records).
      📊 Breakdown by device:
         • ECG_MONITOR         10 anomalies
         • INFUSION_PUMP        9 anomalies
         • VENTILATOR           8 anomalies
         • BP_MONITOR           7 anomalies
         • PULSE_OXIMETER       6 anomalies

[3/4] 📄 Generating BOTH report(s) → reports/
      ✅ PDF  → reports/medilog_report_20250115_083211.pdf
      ✅ HTML → reports/medilog_report_20250115_083211.html

[4/4] ✅ Analysis complete!
```

---

## 🧪 **Running Tests**

```bash
# Run all tests with coverage report
pytest

# Run with verbose output
pytest -v

# Run a specific test class
pytest tests/test_medilog.py::TestAnomalyDetector -v

# Run only integration tests
pytest tests/test_medilog.py::TestIntegration -v
```

**Coverage summary:**

```
Name                            Stmts   Miss  Cover
---------------------------------------------------
src/medilog/__init__.py             7      0   100%
src/medilog/data_generator.py      37      0   100%
src/medilog/detector.py            47      1    98%
src/medilog/parser.py              44      2    95%
src/medilog/reporter.py            90      2    98%
---------------------------------------------------
TOTAL                             225      5    98%
```

---

## 🏗️ **Architecture**

```
         ┌─────────────────┐
         │   main.py (CLI) │
         └────────┬────────┘
                  │
       ┌──────────▼──────────┐
       │   data_generator.py │  ← generates mock logs
       └──────────┬──────────┘
                  │  DataFrame
       ┌──────────▼──────────┐
       │     parser.py       │  ← validates & cleans
       └──────────┬──────────┘
                  │  clean DataFrame
       ┌──────────▼──────────┐
       │     detector.py     │  ← Isolation Forest
       └──────────┬──────────┘
                  │  DetectionResult
       ┌──────────▼──────────┐
       │     reporter.py     │  ← PDF + HTML output
       └─────────────────────┘
```

---

## 📜 **License**

MIT © [Charan S](https://github.com/charan-s108)

---

## 👨‍💻 **Author**

**Charan**  
🔗 [GitHub](https://github.com/charan-s108) | 💼 [LinkedIn](https://linkedin.com/in/charan-s108) | 📧 charansrinivas108@gmail.com

---

### 🎉 **Built with ❤️ for the Healthcare & Cybersecurity Community**

[![Made with](https://img.shields.io/badge/Made%20wit-Python%20%2B%20scikit--learn%20%2B%20pandas-blue?style=flat-square)](https://github.com/charan-s108/medilog-analyzer)

⭐ If this helped you, consider giving it a star!
