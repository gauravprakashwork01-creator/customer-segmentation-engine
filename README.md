# Customer Segmentation Engine (RFM + K-Means)

This project demonstrates CRM and lifecycle analytics with a fully self-contained Python pipeline:
- **RFM segmentation** (Recency, Frequency, Monetary)
- **K-means clustering**
- **Business-friendly segment labels**
- **Cluster visualization + actionable insights**

## What it builds

The script generates a synthetic transactions dataset with:
- `customer_id`
- `purchase_date`
- `amount`

Then it:
1. Computes RFM metrics per customer.
2. Standardizes RFM features.
3. Performs K-means clustering.
4. Labels lifecycle segments (e.g., high value, churn risk).
5. Exports insights and a cluster visualization.

## Run

```bash
python3 segmentation.py
```

## Output files

The pipeline writes artifacts to `outputs/`:
- `transactions.csv` – synthetic transactional dataset
- `rfm_segments.csv` – customer-level RFM + cluster + segment label
- `segment_insights.csv` – aggregated KPI summary by segment
- `clusters_recency_monetary.svg` – visualization of customer clusters

## Example business implications

- **High Value Loyal**: protect these customers with VIP perks, referrals, and early access.
- **Growth Potential**: increase order value with bundles and personalized cross-sell.
- **Recent Low Spend**: improve onboarding and encourage second purchase with low-friction nudges.
- **Churn Risk**: trigger win-back campaigns, urgency-based offers, and proactive retention outreach.

Use these labels to drive CRM lifecycle journeys, budget allocation, and retention strategy.
