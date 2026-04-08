from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import mean


@dataclass
class SegmentationConfig:
    n_customers: int = 1200
    random_state: int = 42
    n_clusters: int = 4


OUTPUT_DIR = Path("outputs")


def generate_dataset(config: SegmentationConfig) -> list[dict[str, str | float]]:
    """Create synthetic transaction rows with lifecycle behavior."""
    random.seed(config.random_state)
    end_date = date(2026, 4, 1)
    rows: list[dict[str, str | float]] = []

    for idx in range(1, config.n_customers + 1):
        customer_id = f"CUST-{idx:05d}"
        behavior = random.choices(
            ["loyal", "regular", "at_risk", "new"],
            weights=[0.2, 0.45, 0.25, 0.1],
            k=1,
        )[0]

        if behavior == "loyal":
            n_purchases = random.randint(8, 20)
            recency_days = [random.randint(1, 45) for _ in range(n_purchases)]
            amounts = [max(5.0, random.gauss(180, 30)) for _ in range(n_purchases)]
        elif behavior == "regular":
            n_purchases = random.randint(4, 12)
            recency_days = [random.randint(15, 120) for _ in range(n_purchases)]
            amounts = [max(5.0, random.gauss(95, 25)) for _ in range(n_purchases)]
        elif behavior == "at_risk":
            n_purchases = random.randint(2, 7)
            recency_days = [random.randint(90, 365) for _ in range(n_purchases)]
            amounts = [max(5.0, random.gauss(65, 20)) for _ in range(n_purchases)]
        else:
            n_purchases = random.randint(1, 3)
            recency_days = [random.randint(1, 60) for _ in range(n_purchases)]
            amounts = [max(5.0, random.gauss(45, 12)) for _ in range(n_purchases)]

        for days_back, amount in zip(recency_days, amounts):
            purchase_date = end_date - timedelta(days=days_back)
            rows.append(
                {
                    "customer_id": customer_id,
                    "purchase_date": purchase_date.isoformat(),
                    "amount": round(amount, 2),
                }
            )

    rows.sort(key=lambda x: (str(x["customer_id"]), str(x["purchase_date"])))
    return rows


def compute_rfm(transactions: list[dict[str, str | float]], snapshot: date) -> list[dict[str, float | str | int]]:
    grouped: dict[str, dict[str, object]] = defaultdict(
        lambda: {"last_purchase": date(1900, 1, 1), "frequency": 0, "monetary": 0.0}
    )

    for row in transactions:
        customer = str(row["customer_id"])
        purchase_date = date.fromisoformat(str(row["purchase_date"]))
        amount = float(row["amount"])
        grouped[customer]["last_purchase"] = max(grouped[customer]["last_purchase"], purchase_date)  # type: ignore[arg-type]
        grouped[customer]["frequency"] = int(grouped[customer]["frequency"]) + 1
        grouped[customer]["monetary"] = float(grouped[customer]["monetary"]) + amount

    rfm: list[dict[str, float | str | int]] = []
    for customer, stats in grouped.items():
        recency = (snapshot - stats["last_purchase"]).days  # type: ignore[operator]
        rfm.append(
            {
                "customer_id": customer,
                "recency": recency,
                "frequency": int(stats["frequency"]),
                "monetary": round(float(stats["monetary"]), 2),
            }
        )

    rfm.sort(key=lambda x: str(x["customer_id"]))
    return rfm


def standardize(values: list[list[float]]) -> list[list[float]]:
    cols = list(zip(*values))
    means = [mean(col) for col in cols]
    stds = []
    for col, col_mean in zip(cols, means):
        variance = sum((x - col_mean) ** 2 for x in col) / max(1, (len(col) - 1))
        stds.append(math.sqrt(variance) if variance > 0 else 1.0)

    return [[(row[i] - means[i]) / stds[i] for i in range(len(row))] for row in values]


def euclidean(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def kmeans(features: list[list[float]], n_clusters: int, seed: int, max_iter: int = 100) -> tuple[list[int], list[list[float]]]:
    random.seed(seed)
    centroids = [features[i][:] for i in random.sample(range(len(features)), n_clusters)]

    labels = [0] * len(features)
    for _ in range(max_iter):
        changed = False

        for i, point in enumerate(features):
            distances = [euclidean(point, centroid) for centroid in centroids]
            new_label = distances.index(min(distances))
            if new_label != labels[i]:
                labels[i] = new_label
                changed = True

        clusters: list[list[list[float]]] = [[] for _ in range(n_clusters)]
        for label, point in zip(labels, features):
            clusters[label].append(point)

        for idx in range(n_clusters):
            if clusters[idx]:
                centroids[idx] = [mean(dim) for dim in zip(*clusters[idx])]

        if not changed:
            break

    return labels, centroids


def label_segments(rfm: list[dict[str, float | str | int]], centroids: list[list[float]]) -> dict[int, str]:
    cluster_stats = defaultdict(list)
    for row in rfm:
        cluster = int(row["cluster"])
        cluster_stats[cluster].append(row)

    ranking = []
    for cluster, rows in cluster_stats.items():
        avg_recency = mean(float(r["recency"]) for r in rows)
        avg_frequency = mean(float(r["frequency"]) for r in rows)
        avg_monetary = mean(float(r["monetary"]) for r in rows)
        score = (avg_monetary * 0.45) + (avg_frequency * 0.35) - (avg_recency * 0.20)
        ranking.append((cluster, score))

    ranking.sort(key=lambda x: x[1], reverse=True)
    names = ["High Value Loyal", "Growth Potential", "Recent Low Spend", "Churn Risk"]
    return {cluster: names[min(i, len(names) - 1)] for i, (cluster, _) in enumerate(ranking)}


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_insights(rfm: list[dict[str, float | str | int]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, float | str | int]]] = defaultdict(list)
    for row in rfm:
        grouped[str(row["segment"])].append(row)

    insights = []
    for segment, rows in grouped.items():
        insights.append(
            {
                "segment": segment,
                "customers": len(rows),
                "avg_recency": round(mean(float(r["recency"]) for r in rows), 2),
                "avg_frequency": round(mean(float(r["frequency"]) for r in rows), 2),
                "avg_monetary": round(mean(float(r["monetary"]) for r in rows), 2),
            }
        )

    insights.sort(key=lambda x: float(x["avg_monetary"]), reverse=True)
    return insights


def save_svg_scatter(rfm: list[dict[str, float | str | int]], path: Path) -> None:
    width, height, pad = 920, 620, 60
    max_recency = max(float(r["recency"]) for r in rfm)
    max_monetary = max(float(r["monetary"]) for r in rfm)

    colors = {
        "High Value Loyal": "#1b9e77",
        "Growth Potential": "#7570b3",
        "Recent Low Spend": "#d95f02",
        "Churn Risk": "#e7298a",
    }

    def sx(recency: float) -> float:
        return pad + (recency / max_recency) * (width - 2 * pad)

    def sy(monetary: float) -> float:
        return height - pad - (monetary / max_monetary) * (height - 2 * pad)

    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="30" font-size="22" text-anchor="middle" font-family="Arial">Customer Segments: Recency vs Monetary</text>',
        f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#333"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#333"/>',
        f'<text x="{width/2}" y="{height-15}" font-size="14" text-anchor="middle" font-family="Arial">Recency (days since last purchase)</text>',
        f'<text x="20" y="{height/2}" font-size="14" text-anchor="middle" transform="rotate(-90 20 {height/2})" font-family="Arial">Monetary (total spend)</text>',
    ]

    for row in rfm:
        color = colors.get(str(row["segment"]), "#555")
        pieces.append(
            f'<circle cx="{sx(float(row["recency"])):.2f}" cy="{sy(float(row["monetary"])):.2f}" r="3.5" fill="{color}" fill-opacity="0.65"/>'
        )

    legend_x, legend_y = width - 250, 65
    for i, (label, color) in enumerate(colors.items()):
        y = legend_y + i * 24
        pieces.append(f'<rect x="{legend_x}" y="{y}" width="14" height="14" fill="{color}"/>')
        pieces.append(f'<text x="{legend_x + 22}" y="{y + 12}" font-size="13" font-family="Arial">{label}</text>')

    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")


def main() -> None:
    config = SegmentationConfig()
    OUTPUT_DIR.mkdir(exist_ok=True)

    transactions = generate_dataset(config)
    write_csv(OUTPUT_DIR / "transactions.csv", transactions, ["customer_id", "purchase_date", "amount"])

    snapshot = date(2026, 4, 2)
    rfm = compute_rfm(transactions, snapshot)

    features = [[float(r["recency"]), float(r["frequency"]), float(r["monetary"])] for r in rfm]
    scaled = standardize(features)
    labels, centroids = kmeans(scaled, config.n_clusters, config.random_state)

    for row, cluster in zip(rfm, labels):
        row["cluster"] = cluster

    cluster_to_segment = label_segments(rfm, centroids)
    for row in rfm:
        row["segment"] = cluster_to_segment[int(row["cluster"])]

    write_csv(
        OUTPUT_DIR / "rfm_segments.csv",
        rfm,
        ["customer_id", "recency", "frequency", "monetary", "cluster", "segment"],
    )

    insights = build_insights(rfm)
    write_csv(
        OUTPUT_DIR / "segment_insights.csv",
        insights,
        ["segment", "customers", "avg_recency", "avg_frequency", "avg_monetary"],
    )

    save_svg_scatter(rfm, OUTPUT_DIR / "clusters_recency_monetary.svg")

    print("=== Segment Overview ===")
    for row in insights:
        print(
            f"{row['segment']}: customers={row['customers']}, avg_recency={row['avg_recency']}, "
            f"avg_frequency={row['avg_frequency']}, avg_monetary={row['avg_monetary']}"
        )
    print("\nArtifacts saved in ./outputs")


if __name__ == "__main__":
    main()
