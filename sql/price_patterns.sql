-- Step 2: SQL analysis of German day-ahead prices (EUR/MWh)
--
-- Tables used:
--   hourly    (view)  one row per hour: ts_utc, price, load, solar, ...
--   calendar  (table) one row per hour: ts_utc + German local date/hour/weekday/month
--                     (filled by src/sql_queries.py so summer/winter time is correct)
--
-- Each query starts with a "-- name:" line so the Python script can find it.


-- name: avg_price_by_hour
-- Which hours of the day are cheapest on average?
SELECT c.local_hour                                  AS hour,
       COUNT(*)                                      AS hours,
       ROUND(AVG(h.price), 2)                        AS avg_price
FROM hourly AS h
JOIN calendar AS c ON c.ts_utc = h.ts_utc
WHERE h.price IS NOT NULL
GROUP BY c.local_hour
ORDER BY c.local_hour;


-- name: avg_price_by_weekday
-- Are weekends cheaper? (weekday_nr: 0 = Monday ... 6 = Sunday)
SELECT c.weekday_nr,
       c.weekday,
       COUNT(*)                                      AS hours,
       ROUND(AVG(h.price), 2)                        AS avg_price
FROM hourly AS h
JOIN calendar AS c ON c.ts_utc = h.ts_utc
WHERE h.price IS NOT NULL
GROUP BY c.weekday_nr, c.weekday
ORDER BY c.weekday_nr;


-- name: avg_price_by_month
-- Average price for every month in the data (e.g. 2024-06)
SELECT c.year_month,
       COUNT(*)                                      AS hours,
       ROUND(AVG(h.price), 2)                        AS avg_price,
       ROUND(MIN(h.price), 2)                        AS min_price,
       ROUND(MAX(h.price), 2)                        AS max_price
FROM hourly AS h
JOIN calendar AS c ON c.ts_utc = h.ts_utc
WHERE h.price IS NOT NULL
GROUP BY c.year_month
ORDER BY c.year_month;


-- name: negative_hours_by_month
-- How many hours per month had a negative price?
-- (CASE gives 1 for a negative hour and 0 otherwise, SUM counts them)
SELECT c.year_month,
       SUM(CASE WHEN h.price < 0 THEN 1 ELSE 0 END)  AS negative_hours,
       ROUND(MIN(h.price), 2)                        AS lowest_price
FROM hourly AS h
JOIN calendar AS c ON c.ts_utc = h.ts_utc
WHERE h.price IS NOT NULL
GROUP BY c.year_month
ORDER BY c.year_month;
