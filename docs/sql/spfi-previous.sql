-- Bind cutoff as an aware datetime. Substitute only a validated integer snapshot_id.
-- One exact curve and edition, latest eligible observation on the previous session.
WITH args AS (
    SELECT $cutoff::TIMESTAMPTZ AS cutoff,
           ($cutoff::TIMESTAMPTZ AT TIME ZONE 'Europe/Moscow')::DATE AS today
), days AS (
    SELECT calendar_day, is_trading_day
    FROM spfi_lab.spfi_sessions AT (VERSION => {snapshot_id}), args
    WHERE calendar_version = $calendar_version AND known_at < cutoff AND calendar_day < today
), previous AS (
    SELECT max(calendar_day) FILTER (WHERE is_trading_day) AS trade_day FROM days
), eligible AS (
    SELECT r.* FROM (SELECT * FROM spfi_lab.spfi_releases AT (VERSION => {snapshot_id})) r, args, previous
    WHERE r.session_date = trade_day AND r.curveid = $curveid AND r.edition = $edition
      AND (SELECT count(DISTINCT calendar_day) FROM days WHERE calendar_day >= trade_day)
          = today - trade_day
      AND (SELECT count(*) FROM days WHERE calendar_day >= trade_day) = today - trade_day
      AND r.observed_at <= r.published_at AND r.published_at <= r.first_received_at
      AND r.first_received_at < cutoff
), chosen AS (
    SELECT * FROM eligible
    QUALIFY dense_rank() OVER (ORDER BY observed_at DESC, published_at DESC) = 1
), points AS (
    SELECT n.* FROM (SELECT * FROM spfi_lab.spfi_nodes AT (VERSION => {snapshot_id})) n
    JOIN chosen USING (release_id)
)
SELECT {snapshot_id} AS snapshot_id, r.*, n.* EXCLUDE (release_id),
       CASE r.unit WHEN 'Fraction' THEN n.rate_raw * 100
                   WHEN 'Percentage' THEN n.rate_raw END AS rate_pct
FROM chosen r JOIN points n USING (release_id)
WHERE (SELECT count(*) FROM chosen) = 1 AND r.qc_status = 'verified'
  AND r.unit IN ('Fraction', 'Percentage')
  AND r.expected_nodes = (SELECT count(*) FROM points)
  AND r.expected_nodes = (SELECT count(DISTINCT tenor) FROM points)
ORDER BY n.tenor;
