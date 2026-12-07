-- Rohdaten typisiert laden. Erwartet: SET VARIABLE data_dir = '<pfad>';

CREATE OR REPLACE TABLE verbrauch_raw AS
SELECT
    CAST(datum AS DATE)                AS datum,
    gruppe_id,
    energietraeger,
    region,
    CAST(temperatur_c AS DOUBLE)       AS temperatur_c,
    CAST(wochenende AS INTEGER)        AS wochenende,
    CAST(feiertag_beispiel AS INTEGER) AS feiertag,
    CAST(verbrauch_kwh AS DOUBLE)      AS verbrauch_kwh
FROM read_csv(getvariable('data_dir') || '/tagesverbrauch_historie.csv', header = true);

CREATE OR REPLACE TABLE wetter_prognose AS
SELECT
    CAST(datum AS DATE)                   AS datum,
    region,
    CAST(temperatur_prognose_c AS DOUBLE) AS temperatur_c,
    CAST(wochenende AS INTEGER)           AS wochenende,
    CAST(feiertag_beispiel AS INTEGER)    AS feiertag
FROM read_csv(getvariable('data_dir') || '/wetterprognose_14_tage.csv', header = true);
