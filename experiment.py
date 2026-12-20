"""Повторяемая оценка на последовательных периодах и выгрузка панели."""
import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from app import CONFIG, PARAMETERS, DATA
from processing import load_catalog, prepare_events, write_csv
from spatial import prepare, day, components, intensity, observed, magnitude_fit, scores

OUT = Path(__file__).parent / "results"
NAMES = ["Последний период", "Исторический фон", "Фон и недавние толчки", "С поправкой на границы плит"]


def plate_distance(grid):
    """Расстояние до ближайшей точки линии PB2002 с шагом около 0,05 градуса."""
    plate = load_catalog(DATA / "boundaries.json")
    points = []
    for feature in plate["features"]:
        line = feature["geometry"]["coordinates"]
        for a, b in zip(line, line[1:]):
            if abs(a[0] - b[0]) > 180:
                continue
            if max(a[0], b[0]) < 115 or min(a[0], b[0]) > 180:
                continue
            if max(a[1], b[1]) < 20 or min(a[1], b[1]) > 80:
                continue
            steps = math.ceil(max(abs(a[0]-b[0]), abs(a[1]-b[1])) / 0.05)
            points.extend(np.linspace(a, b, steps+1))
    lon, lat = np.radians(np.array(points).T)
    distances = []
    for x, y in zip(np.radians(grid["lon"]), np.radians(grid["lat"])):
        hav = np.sin((lat-y)/2)**2 + np.cos(lat)*np.cos(y)*np.sin((lon-x)/2)**2
        distances.append(12742 * np.arcsin(np.sqrt(hav.min())))
    return np.array(distances)


def run():
    OUT.mkdir(exist_ok=True)
    records, quality, _ = prepare_events(load_catalog(DATA / "usgs.json"), CONFIG)
    cache = prepare(records, CONFIG)
    distance = plate_distance(cache["grid"])
    near = distance <= 100
    write_csv(OUT / "cells.csv", [dict(cell=i, distance_km=float(x)) for i,x in enumerate(distance)])
    test = date.fromisoformat(CONFIG["validation_end"])
    end = date.fromisoformat(CONFIG["test_end"])
    dates = [test + timedelta(days=i*28) for i in range(-26,(end-test).days//28)]
    history = cache["times"] < day(CONFIG["validation_start"])
    cell_counts = np.bincount(cache["cells"][history], minlength=len(distance))
    time = cache["times"]
    start = int(cache["start"])
    daily = np.bincount(np.floor(time[history]).astype(int)-start,
                        minlength=int(day(CONFIG["validation_start"]))-start)
    weeks = daily.reshape(-1,7).sum(axis=1)
    q1,q3 = np.quantile(weeks,[.25,.75])
    limit = q3 + 1.5*(q3-q1)
    months = np.array([(date.fromordinal(date.fromisoformat(CONFIG["start"]).toordinal()+i)).month
                       for i in range(len(daily))])
    stats = dict(quality=quality, training=int(history.sum()), near_cells=int(near.sum()),
                 near_count=int(cell_counts[near].sum()), far_count=int(cell_counts[~near].sum()),
                 weeks=len(weeks), zero=int((weeks==0).sum()), mean=float(weeks.mean()),
                 median=float(np.median(weeks)), maximum=int(weeks.max()), upper=float(limit),
                 unusual=int((weeks>limit).sum()), trend=float(np.polyfit(np.arange(len(weeks)),weeks,1)[0]*52),
                 weekdays=daily.reshape(-1,7).mean(axis=0).tolist(),
                 months=[float(daily[months==m].mean()) for m in range(1,13)])
    rows = []
    summaries = []
    for horizon in [7,14,28]:
        for origin in dates:
            cut = day(origin.isoformat())
            prior = observed(cache,cut-horizon,horizon).sum(axis=1)
            truth = observed(cache,cut,horizon)
            background,recent = components(cache,cut,horizon,7)
            dynamic = intensity(background,recent,PARAMETERS)
            corrected = dynamic * np.where(near,1.25,1)
            corrected *= dynamic.sum()/corrected.sum()
            forecasts = [prior, background[50],dynamic,corrected]
            b = magnitude_fit(records,cut,4.5)
            prev7 = int(observed(cache,cut-7,7).sum())
            prev28 = int(observed(cache,cut-28,28).sum())
            for index, forecast in enumerate(forecasts):
                n = float(forecast.sum())
                prob = -np.expm1(-forecast)
                actual = truth.sum(axis=1)
                error = float(actual.sum()-n)
                rows.append(dict(start=origin.isoformat(), horizon=horizon, model=index,
                                 split="test" if origin>=test else "validation", month=origin.month,
                                 previous7=prev7, previous28=prev28, observed=int(actual.sum()),
                                 expected=n, residual=error, abs_error=abs(error),
                                 brier=float(np.mean((prob-(actual>0))**2)),
                                 near_actual=int(actual[near].sum()),near_expected=float(forecast[near].sum())))
        for index,name in enumerate(NAMES):
            subset = [r for r in rows if r["model"]==index and r["horizon"]==horizon]
            val = [r for r in subset if r["split"]=="validation"]
            test_rows = [r for r in subset if r["split"]=="test"]
            radius = float(np.quantile([r["abs_error"] for r in val],.9,method="higher"))
            for r in test_rows:
                r["low"] = max(0,r["expected"]-radius)
                r["high"] = r["expected"]+radius
            err=np.array([r["residual"] for r in test_rows])
            summaries.append(dict(model=index,name=name,horizon=horizon,
                                  mae=float(abs(err).mean()), bias=float(err.mean()),
                                  rmse=float(np.sqrt((err**2).mean())),
                                  median_abs=float(np.median(abs(err))),
                                  lag1=float(np.corrcoef(err[:-1],err[1:])[0,1]),
                                  radius=radius, covered=int((abs(err)<=radius).sum()),
                                  brier=float(np.mean([r["brier"] for r in test_rows])),
                                  valid_mae=float(np.mean([r["abs_error"] for r in val])),
                                  valid_brier=float(np.mean([r["brier"] for r in val]))))
    tests=[r for r in rows if r["split"]=="test"]
    # Срез для дашборда DataLens. Одна строка соответствует периоду в 28 суток.
    export = OUT / "seismic_28days.csv"
    temporary = export.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Начало периода", "Факт", "Прогноз", "Абсолютная ошибка"])
        for row in tests:
            if row["model"] == 2 and row["horizon"] == 28:
                writer.writerow([
                    row["start"], row["observed"],
                    round(row["expected"], 2), round(row["abs_error"], 2)
                ])
    temporary.replace(export)
    write_csv(OUT/"test.csv",tests)
    write_csv(OUT/"validation.csv",[r for r in rows if r["split"]=="validation"])
    write_csv(OUT/"metrics.csv",summaries)
    (OUT/"eda.json").write_text(json.dumps(stats,indent=2))
    page=(Path(__file__).parent/"panel.template").read_text(encoding="utf-8")
    page=page.replace("DATA_HERE",json.dumps([tests,summaries,stats],ensure_ascii=False))
    (OUT/"panel.html").write_text(page,encoding="utf-8")
    from environment import run as run_weather
    run_weather()
    print(stats)
    for result in summaries:
        print(result["horizon"],result["model"],*[round(result[k],6) for k in ("mae","brier","valid_mae","valid_brier","radius","covered","median_abs","bias","lag1")])
    print([(r["start"],r["observed"],round(r["expected"],1)) for r in tests if r["model"]==2 and r["horizon"]==28])


if __name__ == "__main__":
    run()
