# Findings (generated automatically by `python -m src.analysis`)

Data: 01.01.2023 to 03.12.2026, 34,368 hours of day-ahead prices (DE-LU).

## 1. When is electricity cheapest?
- On weekdays the cheapest hour is on average **13:00** (68.3 EUR/MWh), the most expensive is **19:00** (154.5 EUR/MWh).
- Weekends are on average 29.9 EUR/MWh cheaper than weekdays.

## 2. Solar and wind push prices down
| renewable_share | hours | avg_price | pct_negative |
|---|---|---|---|
| 1) < 25% | 9317 | 140.4 | 0.0 |
| 2) 25-50% | 11594 | 110.62 | 0.0 |
| 3) 50-75% | 8269 | 76.09 | 1.0 |
| 4) >= 75% | 5155 | 17.92 | 33.1 |

## 3. Negative prices
- 1,793 of 34,368 hours (5.2%) had a negative price.

| year | hours | avg_price | min_price | max_price | negative_hours |
|---|---|---|---|---|---|
| 2023 | 8760 | 95.18 | -500.0 | 524.27 | 301 |
| 2024 | 8784 | 78.51 | -135.45 | 936.28 | 457 |
| 2025 | 8760 | 89.32 | -250.32 | 583.4 | 573 |
| 2026 | 8064 | 126.78 | -499.0 | 936.87 | 462 |

## Charts
![Price by hour](figures/price_by_hour.png)
![Price vs renewables](figures/price_vs_renewables.png)
![Negative hours](figures/negative_hours.png)
![Heatmap](figures/heatmap_hour_month.png)