"""Download IBM's Telco Customer Churn sample data (Apache-2.0) for the real-data check.

Saved to data/external/telco_customer_churn.csv (not committed).
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def download(dest: Path = Path(__file__).resolve().parent / "external" / "telco_customer_churn.csv") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urlretrieve(URL, dest)
    return dest


if __name__ == "__main__":
    print(download())
