-- Eine Zeitreihe je Gruppe: bereinigte Historie + 14 Prognosetage.
-- Ausreißer werden als fehlend behandelt (verbrauch_kwh = NULL), nicht geschätzt.
-- Die Wetterprognose wird über die Region der Gruppe zugeordnet.

CREATE OR REPLACE TABLE modell_input AS
WITH gruppen AS (
    SELECT DISTINCT gruppe_id, energietraeger, region FROM verbrauch_raw
)
SELECT
    datum, gruppe_id, energietraeger, region, temperatur_c, wochenende, feiertag,
    CASE WHEN ausreisser THEN NULL ELSE verbrauch_kwh END AS verbrauch_kwh,
    false AS ist_prognose
FROM verbrauch_geprueft

UNION ALL

SELECT
    w.datum, g.gruppe_id, g.energietraeger, g.region, w.temperatur_c, w.wochenende, w.feiertag,
    NULL AS verbrauch_kwh,
    true AS ist_prognose
FROM wetter_prognose AS w
JOIN gruppen AS g USING (region)

ORDER BY gruppe_id, datum;
