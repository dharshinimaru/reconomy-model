-- Queries A1-A9 from 'Seasonal Tool Inventory Planning for Seattle REconomy' (MATH 381, Autumn 2026)
-- Run in BigQuery Studio on the se-data-integration.research_public dataset.

-- A1. Busiest tool types(used to choose which tools to model)
SELECT group_name, location, peak_simultaneous_usage, peak_date
FROM `se-data-integration.research_public.peak_usage_by_type`
ORDER BY peak_simultaneous_usage DESC
LIMIT 50;

-- A2. Monthly demand profile(to check whether a tool is seasonal). Note that this query averages only the days present in the view, so its averages are higher than ours, which include zero days.
SELECT
  group_name,
  location,
  EXTRACT(MONTH FROM date) AS month,
  ROUND(AVG(simultaneous_count), 1) AS avg_out,
  APPROX_QUANTILES(simultaneous_count, 100)[OFFSET(80)] AS p80_out,
  MAX(simultaneous_count) AS max_out
FROM `se-data-integration.research_public.simultaneous_usage_daily`
WHERE grouping_method = 'type'
  AND group_name IN ('Extension Cords', 'Folding Chairs', 'Garden Tools')
  AND date >= DATE_SUB(CURRENT_DATE(), INTERVAL 12 MONTH)
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;

-- A3. Growth by year(to check whether last year's numbers still apply)
SELECT
  group_name,
  location,
  EXTRACT(YEAR FROM date) AS year,
  ROUND(AVG(simultaneous_count), 1) AS avg_out
FROM `se-data-integration.research_public.simultaneous_usage_daily`
WHERE grouping_method = 'type'
  AND group_name IN ('Extension Cords', 'Folding Chairs', 'Garden Tools')
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;

-- A4. Usable copies per library(the model's C; output in Table 1)
SELECT
  item_type,
  home_location,
  COUNT(*) AS total,
  COUNTIF(
    LOWER(TRIM(COALESCE(status, ''))) NOT IN
      ('missing', 'removed', 'thrown', 'disabled',
       'in maintenance', 'on hold', 'in-house use')
    AND NOT COALESCE(is_disabled, FALSE)
    AND NOT COALESCE(is_not_fixable, FALSE)
  ) AS usable
FROM `se-data-integration.research_public.inventory`
WHERE item_type IN ('Extension Cords', 'Folding Chairs', 'Garden Tools')
GROUP BY 1, 2
ORDER BY 1, 2;

-- A5. Daily demand export(the input to `tool_model.py`; sample rows in Table A1)
SELECT date, group_name, location, simultaneous_count
FROM `se-data-integration.research_public.simultaneous_usage_daily`
WHERE grouping_method = 'type'
  AND group_name IN ('Extension Cords', 'Folding Chairs', 'Garden Tools')
ORDER BY group_name, location, date;

-- A6. Raw loans for one item(for the raw-loan rebuild)
SELECT l.loan_id, l.membership_id, l.item_id, i.name AS item_name,
       l.checked_out, l.checked_in
FROM `se-data-integration.research_public.loans` l
JOIN `se-data-integration.research_public.inventory` i
  ON l.item_id = i.item_id
WHERE i.name = 'Chair, Folding, Metal (STL)';

-- A7. Inventory check list(items not inventoried since 2023)
SELECT item_id, name, item_type, home_location, status
FROM `se-data-integration.research_public.inventory`
WHERE TRIM(status) = 'I-23'
ORDER BY home_location, item_type, name;

-- A8. Loans export(input to the request-level model)
SELECT l.loan_id, l.membership_id, l.item_id, i.name AS item_name, i.location,
       i.categories AS category, l.checked_out, l.checked_in
FROM `se-data-integration.research_public.loans` l
JOIN `se-data-integration.research_public.inventory` i
  ON l.item_id = i.item_id;

-- A9. Waitlist export(holds, input to the request-level model)
SELECT w.hold_id, w.member_id, w.status, w.location, w.held_item_id,
       COALESCE(i.name, REGEXP_REPLACE(w.tool, r'\s*#\d+$', '')) AS item_name,
       w.category, w.created_at, w.updated_at, w.hold_expiration_at
FROM `se-data-integration.research_public.waitlist_holds` w
LEFT JOIN `se-data-integration.research_public.inventory` i
  ON w.held_item_id = i.item_id;
