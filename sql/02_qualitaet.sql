-- Ausreißer temperaturbereinigt erkennen.
-- 1. Je Gruppe ein einfaches Temperaturmodell: Verbrauch ≈ a + b · Heizgradtage.
-- 2. Rest = Verbrauch − Modellwert; robuste Streuung des Rests (MAD, skaliert mit 1,4826)
--    je Gruppe und Wochenende/Werktag.
-- 3. Ausreißer: Rest weicht um mehr als 5 MAD vom typischen Rest ab.
-- Kalibriert wird nur mit Daten bis zum ersten Backtest-Start (kalibrierung_bis), damit kein
-- Testzeitraum die Bereinigung beeinflusst. Ein kalter Tag ist so kein Ausreißer, ein
-- Messfehler schon.
-- Erwartet: SET VARIABLE heizgrenze_c, kalibrierung_bis, ausreisser_schwelle

CREATE OR REPLACE TABLE verbrauch_geprueft AS
WITH basis AS (
    SELECT *, greatest(getvariable('heizgrenze_c') - temperatur_c, 0) AS heizgradtage
    FROM verbrauch_raw
),
kalibrierung AS (
    SELECT * FROM basis WHERE datum <= getvariable('kalibrierung_bis')
),
temperaturmodell AS (
    SELECT
        gruppe_id,
        regr_intercept(verbrauch_kwh, heizgradtage) AS grundlast,
        regr_slope(verbrauch_kwh, heizgradtage)     AS je_heizgradtag
    FROM kalibrierung
    GROUP BY gruppe_id
),
rest AS (
    SELECT b.*, b.verbrauch_kwh - (m.grundlast + m.je_heizgradtag * b.heizgradtage) AS rest
    FROM basis AS b
    JOIN temperaturmodell AS m USING (gruppe_id)
),
typischer_rest AS (
    SELECT gruppe_id, wochenende, median(rest) AS rest_median
    FROM rest
    WHERE datum <= getvariable('kalibrierung_bis')
    GROUP BY gruppe_id, wochenende
),
streuung AS (
    SELECT r.gruppe_id, r.wochenende, t.rest_median, 1.4826 * median(abs(r.rest - t.rest_median)) AS mad
    FROM rest AS r
    JOIN typischer_rest AS t USING (gruppe_id, wochenende)
    WHERE r.datum <= getvariable('kalibrierung_bis')
    GROUP BY r.gruppe_id, r.wochenende, t.rest_median
)
SELECT
    r.datum, r.gruppe_id, r.energietraeger, r.region, r.temperatur_c, r.wochenende, r.feiertag,
    r.verbrauch_kwh,
    r.verbrauch_kwh IS NULL AS fehlt,
    coalesce(abs(r.rest - s.rest_median) > getvariable('ausreisser_schwelle') * s.mad, false) AS ausreisser
FROM rest AS r
JOIN streuung AS s USING (gruppe_id, wochenende);

-- Qualitätsbericht je Gruppe
CREATE OR REPLACE VIEW qualitaetsbericht AS
SELECT
    gruppe_id,
    any_value(energietraeger)                             AS energietraeger,
    any_value(region)                                     AS region,
    count(*)                                              AS tage,
    min(datum)                                            AS von,
    max(datum)                                            AS bis,
    count(*) FILTER (fehlt)                               AS fehlende_werte,
    count(*) FILTER (ausreisser)                          AS ausreisser,
    count(*) - count(DISTINCT datum)                      AS duplikate,
    (max(datum) - min(datum) + 1) - count(DISTINCT datum) AS kalenderluecken
FROM verbrauch_geprueft
GROUP BY gruppe_id
ORDER BY gruppe_id;
