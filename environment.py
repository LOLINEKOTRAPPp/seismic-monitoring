"""Проверка добавочной ценности метеоданных для прогноза по региону."""
import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from app import CONFIG, PARAMETERS, DATA
from processing import load_catalog, prepare_events, write_csv
from spatial import components, day, intensity, observed, prepare


OUT = Path(__file__).parent / "results"
LENGTH = 28
DELAY = 7
REGULARIZATION = 10
MODELS = {
    "calendar": ["sin", "cos"],
    "rain": ["sin", "cos", "precipitation"],
    "temp_model": ["sin", "cos", "temperature"],
    "both": ["sin", "cos", "precipitation", "temperature"],
}


def weather():
    source = DATA / "era5.json"
    provenance = json.loads((DATA / "era5_source.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != provenance["sha256"]:
        raise ValueError("Хеш архива ERA5 отличается от паспорта источника")
    stations = json.loads(source.read_text())
    start = date.fromisoformat(CONFIG["start"])
    stop = date.fromisoformat(CONFIG["end"])
    days = [(start + timedelta(days=i)).isoformat() for i in range((stop-start).days)]
    values = []
    summaries = []
    for station in stations:
        daily = station["daily"]
        if daily["time"] != days or station["utc_offset_seconds"] != 0:
            raise ValueError("Нарушена календарная сетка UTC")
        rain = np.array(daily["precipitation_sum"], dtype=float)
        temp = np.array(daily["temperature_2m_mean"], dtype=float)
        x = np.column_stack((rain, temp))
        if x.shape != (len(days), 2) or not np.isfinite(x).all() or rain.min() < 0:
            raise ValueError("Некорректный погодный ряд")
        values.append(x)
        summaries.append(dict(lat=station["latitude"], lon=station["longitude"],
                              days=len(days), rain_mm_day=float(rain.mean()),
                              temp_c=float(temp.mean()), dry_days=int((rain==0).sum())))
    if len(values) != 4:
        raise ValueError("Ожидалось четыре погодных ряда")
    return np.array(values), summaries


def make_rows(cache, series, delay=DELAY):
    start = date.fromisoformat(CONFIG["start"])
    valid = date.fromisoformat(CONFIG["validation_start"])
    test = date.fromisoformat(CONFIG["validation_end"])
    extra = date.fromisoformat(CONFIG["test_end"])
    end = date.fromisoformat(CONFIG["end"])
    rows = []
    origin = valid - timedelta(days=LENGTH * 91)
    while origin + timedelta(days=LENGTH) <= end:
        right = (origin-start).days - delay
        left = right - LENGTH
        if left < 0:
            raise ValueError("Недостаточно метеоданных до даты расчёта")
        interval = series[:, left:right, :]
        cut = day(origin.isoformat())
        background, recent = components(cache, cut, LENGTH, PARAMETERS["tau_days"])
        estimate = float(intensity(background, recent, PARAMETERS).sum())
        actual = int(observed(cache, cut, LENGTH).sum())
        angle = 2*np.pi*(origin.timetuple().tm_yday-1)/365.25
        if origin < valid:
            split = "train"
        elif origin < test:
            split = "validation"
        elif origin < extra:
            split = "test"
        else:
            split = "extension"
        rows.append(dict(start=origin.isoformat(), part=split,
                         weather_from=(start+timedelta(days=left)).isoformat(),
                         weather_through=(start+timedelta(days=right-1)).isoformat(),
                         precipitation=float(interval[:, :, 0].sum(axis=1).mean()),
                         temperature=float(interval[:, :, 1].mean()), sin=float(np.sin(angle)),
                         cos=float(np.cos(angle)), actual=actual, base=estimate))
        origin += timedelta(days=LENGTH)
    return rows


def fit(rows):
    train = np.array([r["part"] == "train" for r in rows])
    residuals = np.array([r["actual"]-r["base"] for r in rows])[train]
    parameters = {}
    for model, names in MODELS.items():
        x = np.array([[r[k] for k in names] for r in rows])
        mean, sd = x[train].mean(axis=0), x[train].std(axis=0)
        if (sd <= 0).any():
            raise ValueError("Постоянный признак")
        z = (x-mean)/sd
        gram = z[train].T @ z[train] + np.eye(len(names))*REGULARIZATION
        beta = np.linalg.solve(gram, z[train].T @ (residuals-residuals.mean()))
        correction = residuals.mean()+z @ beta
        for row, adjustment in zip(rows, correction):
            row[model] = max(0.0, row["base"]+float(adjustment))
        parameters[model] = dict(names=names, mean=mean.tolist(), sd=sd.tolist(),
                                 coefficients=beta.tolist(), intercept=float(residuals.mean()))
    return parameters


def metrics(rows):
    result = []
    for part in ["validation", "test", "extension"]:
        block = [r for r in rows if r["part"] == part]
        actual = np.array([r["actual"] for r in block])
        for method in ["base", *MODELS]:
            error = np.array([r[method] for r in block])-actual
            result.append(dict(part=part, model=method, windows=len(block),
                               actual=int(actual.sum()), mae=float(np.abs(error).mean()),
                               rmse=float(np.sqrt((error**2).mean())),
                               median=float(np.median(np.abs(error))),
                               bias=float(error.mean())))
    return result


def run():
    OUT.mkdir(exist_ok=True)
    series, summary = weather()
    events, _, _ = prepare_events(load_catalog(DATA / "usgs.json"), CONFIG)
    cache = prepare(events, CONFIG)
    rows = make_rows(cache, series)
    parameters = fit(rows)
    scores = metrics(rows)
    write_csv(OUT/"eco_points.csv", summary)
    write_csv(OUT/"eco_windows.csv", rows)
    write_csv(OUT/"eco_metrics.csv", scores)
    (OUT/"eco_parameters.json").write_text(json.dumps(parameters, indent=2))
    sensitivity = []
    for lag in (7, 14, 28):
        sample = rows if lag == DELAY else make_rows(cache, series, lag)
        if sample is not rows:
            fit(sample)
        for record in metrics(sample):
            if record["model"] in ("calendar", "both"):
                sensitivity.append(dict(lag=lag, **record))
    write_csv(OUT/"eco_delays.csv", sensitivity)
    baseline = {}
    with (OUT/"test.csv").open(encoding="utf-8") as file:
        for record in csv.DictReader(file):
            if record["horizon"] == "28" and record["model"] == "2":
                baseline[record["start"]] = record
    test = [r for r in rows if r["part"]=="test"]
    assert len(test) == len(baseline) == 13
    for row in test:
        ref = baseline[row["start"]]
        assert int(ref["observed"]) == row["actual"]
        assert abs(float(ref["expected"])-row["base"]) < 1e-8
    train = [r for r in rows if r["part"] == "train"]
    bounds = [fn(r[key] for r in train)
              for key in ("precipitation", "temperature") for fn in (min, max)]
    validation_errors = [abs(r["both"] - r["actual"]) for r in rows
                         if r["part"] == "validation"]
    radius = float(np.quantile(validation_errors, .9, method="higher"))
    demo = [r for r in rows if r["part"] in ("test", "extension")]
    data = json.dumps([demo, bounds, parameters["both"], radius], allow_nan=False)
    template = (OUT.parent/"environment.template").read_text(encoding="utf-8")
    (OUT/"environment.html").write_text(template.replace("DATA_HERE", data), encoding="utf-8")
    print("radius", radius)
    for record in scores:
        print(record["part"], record["model"], record["windows"],
              record["actual"], round(record["mae"], 4), round(record["rmse"], 4))


if __name__ == "__main__":
    run()
