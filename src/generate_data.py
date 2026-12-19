import csv
import math
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def generate_server_power_data(n_points: int = 50, seed: int = 42):
    """
    توليد 50 قراءة لاستهلاك طاقة سيرفر P(t) بوحدة kW كل دقيقة (dt = 1 min)
    مع ضوضاء خفيفة (~2%)، قيمة ناقصة عند t=12، وقراءة بخطأ معروف 4% عند t=25.
    """
    random.seed(seed)
    raw_rows = []
    clean_rows = []

    for t in range(n_points):
        # نموذج أساسي واقعي لاستهلاك طاقة سيرفر (kW)
        true_power = 2.0 + 0.04 * t + 0.35 * math.sin(t / 5.0)
        noise = random.gauss(0, 0.02 * true_power)
        measured = round(true_power + noise, 4)

        status = "observed"
        raw_val = measured

        # قيمة ناقصة واحدة للعضو B (Interpolation)
        if t == 12:
            raw_val = ""
            status = "missing"
        # قراءة بخطأ معروف 4% لاختبار العضو A (ضمن التفاوت 5%)
        elif t == 25:
            raw_val = round(true_power * 1.04, 4)
            status = "known_4pct_error"

        raw_rows.append([t, raw_val, round(true_power, 4), "kW", status])
        clean_rows.append(
            [
                t,
                "" if t == 12 else raw_val,
                round(true_power, 4),
                "kW",
                "flagged_missing" if t == 12 else status,
            ]
        )

    header = ["time_min", "power_kw", "true_power_kw", "unit", "status"]

    with open(DATA_DIR / "raw_data.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(raw_rows)

    with open(DATA_DIR / "data.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(clean_rows)

    print(f"Generated {n_points} rows in {DATA_DIR / 'raw_data.csv'} and data.csv")


if __name__ == "__main__":
    generate_server_power_data()
