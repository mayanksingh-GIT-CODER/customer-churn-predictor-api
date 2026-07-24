"""Generate deterministic, non-personal D2C transactions for a smoke test."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
end = pd.Timestamp("2026-06-30", tz="UTC")
rows: list[dict[str, object]] = []
for customer_number in range(800):
    customer_id = f"C{customer_number:05d}"
    active = rng.random() > 0.38
    count = int(rng.integers(2, 14))
    last_offset = int(rng.integers(0, 70) if active else rng.integers(100, 360))
    last_date = end - pd.Timedelta(days=last_offset)
    for order_number in range(count):
        date = last_date - pd.Timedelta(days=int(rng.integers(0, 500)))
        rows.append(
            {
                "customer_id": customer_id,
                "order_id": f"O{customer_number:05d}-{order_number:03d}",
                "order_date": date.isoformat(),
                "amount": round(float(rng.lognormal(6.5, 0.65)), 2),
                "region": rng.choice(["North", "South", "East", "West"]),
            }
        )
frame = pd.DataFrame(rows).sort_values("order_date")
output = Path("data/raw/transactions.csv")
output.parent.mkdir(parents=True, exist_ok=True)
frame.to_csv(output, index=False)
print(f"Wrote {len(frame)} synthetic orders to {output}")
