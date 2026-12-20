"""Пространственно-временной прогноз на сетке и временная проверка."""
import math
from datetime import datetime, timezone
import numpy as np


def day(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() / 86400


def make_grid(config):
    s, n, w, e = config["bounds"]
    step = config["grid_step"]
    lat = np.arange(s, n, step) + step / 2
    lon = np.arange(w, e, step) + step / 2
    x, y = np.meshgrid(lon, lat)
    area = (6371 ** 2 * np.radians(step)
            * (np.sin(np.radians(y + step/2))
               - np.sin(np.radians(y - step/2))))
    return dict(lon=x.ravel(), lat=y.ravel(), area=area.ravel(),
                shape=x.shape, step=step, bounds=config["bounds"])


def locate(events, grid):
    s, n, w, e = grid["bounds"]
    cols = grid["shape"][1]
    x = np.array([event["longitude"] for event in events])
    y = np.array([event["latitude"] for event in events])
    j = np.minimum(((x-w)/grid["step"]).astype(int), cols-1)
    i = np.minimum(((y-s)/grid["step"]).astype(int), grid["shape"][0]-1)
    return i * cols + j


def kernel(events, grid, bandwidth):
    lon = np.radians([event["longitude"] for event in events])[:, None]
    lat = np.radians([event["latitude"] for event in events])[:, None]
    gx, gy = np.radians(grid["lon"]), np.radians(grid["lat"])
    a = (np.sin((lat-gy)/2)**2
         + np.cos(lat)*np.cos(gy)*np.sin((lon-gx)/2)**2)
    distance = 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    weights = np.exp(-0.5 * (distance/bandwidth)**2) * grid["area"]
    return weights / weights.sum(axis=1, keepdims=True)


def magnitude_fit(events, cutoff, mc):
    values = [e["magnitude"]-mc+0.05 for e in events
              if e["time"].timestamp()/86400 < cutoff]
    # Экспоненциальный хвост, поправка на округление 0.1.
    b = math.log10(math.e) / float(np.mean(values))
    return b


def magnitude_bins(b):
    tail5 = 10 ** (-b * 0.5)
    tail6 = 10 ** (-b * 1.5)
    return np.array([1-tail5, tail5-tail6, tail6])


def prepare(events, config):
    grid = make_grid(config)
    times = np.array([e["time"].timestamp()/86400 for e in events])
    cells = locate(events, grid)
    mags = np.array([e["magnitude"] for e in events])
    bins = np.digitize(mags, [5, 6])
    return dict(grid=grid, times=times, cells=cells, bins=bins,
                kernels={h: kernel(events, grid, h) for h in [50, 100, 200]},
                events=events, mags=mags, start=day(config["start"]))


def components(cache, cutoff, horizon, tau):
    past = cache["times"] < cutoff
    elapsed = cutoff-cache["start"]
    if not past.any() or elapsed <= 0:
        raise ValueError("Для прогноза нужны предшествующие события")
    area = cache["grid"]["area"]
    prior = area/area.sum()
    # Фон обучается только по событиям до начала прогноза.
    background = {}
    for bw in [50, 100, 200]:
        rate = cache["kernels"][bw][past].sum(axis=0) * horizon/elapsed
        background[bw] = 0.99*rate + 0.01*rate.sum()*prior
    recent = {}
    if tau:
        ages = cutoff-cache["times"][past]
        temporal = np.exp(-ages/tau) * (-np.expm1(-horizon/tau))
        for bw in [50, 100]:
            recent[bw] = temporal @ cache["kernels"][bw][past]
    return background, recent


def intensity(background, recent, params):
    if params["model"] == "background":
        return background[params["bandwidth_km"]]
    w = params["weight"]
    return np.maximum((1-w)*background[params["bandwidth_km"]] + w*recent[params["bandwidth_km"]], 1e-12)


def observed(cache, cutoff, horizon):
    mask = (cache["times"] >= cutoff) & (cache["times"] < cutoff+horizon)
    n = len(cache["grid"]["lon"])
    result = np.zeros((n, 3), dtype=int)
    np.add.at(result, (cache["cells"][mask], cache["bins"][mask]), 1)
    return result


def scores(lam, b, actual):
    joint = np.maximum(lam[:, None]*magnitude_bins(b), 1e-12)
    factorial = sum(math.lgamma(int(n)+1) for n in actual.ravel())
    loglik = float((actual*np.log(joint)-joint).sum()-factorial)
    counts = actual.sum(axis=1)
    spatial = float((counts*np.log(lam/lam.sum())).sum())
    p = -np.expm1(-lam)
    brier = float(np.mean((p-(counts>0))**2))
    top = np.argsort(lam)[-math.ceil(len(lam)*0.1):]
    return dict(loglik=loglik, spatial_loglik=spatial,
                events=int(counts.sum()), predicted=float(lam.sum()),
                abs_count_error=abs(float(lam.sum())-int(counts.sum())),
                brier=brier, brier_m6=float(np.mean(
                    (-np.expm1(-lam*10**(-1.5*b))-(actual[:,2]>0))**2)),
                top_events=int(counts[top].sum()))


def candidates():
    result = [dict(model="background", tau_days=0, weight=0, bandwidth_km=bw)
              for bw in [50, 100, 200]]
    for tau in [7, 30, 90]:
        for bw in [50, 100]:
            for weight in [0.25, 0.5, 0.75]:
                result.append(dict(model="recent", tau_days=tau,
                                   bandwidth_km=bw, weight=weight))
    return result


def window_predictions(cache, cutoff, horizon, options):
    prepared = {tau: components(cache, cutoff, horizon, tau)
                for tau in {o["tau_days"] for o in options}}
    return [intensity(*prepared[o["tau_days"]], o) for o in options]


def evaluate(cache, options, start, end, horizon, mc):
    records = []
    for cutoff in np.arange(start, end-horizon+1, horizon):
        actual = observed(cache, cutoff, horizon)
        b = magnitude_fit(cache["events"], cutoff, mc)
        for index, lam in enumerate(window_predictions(cache, cutoff, horizon, options)):
            row = scores(lam, b, actual)
            mask = (cache["times"] >= cutoff) & (cache["times"] < cutoff+horizon)
            maximums = {}
            for cell, mag in zip(cache["cells"][mask], cache["mags"][mask]):
                maximums[cell] = max(maximums.get(cell, mag), mag)
            covered = 0
            for cell, mag in maximums.items():
                low = math.floor(maximum_quantile(lam[cell], b, 0.1, mc)*10)/10
                high = math.ceil(maximum_quantile(lam[cell], b, 0.9, mc)*10)/10
                covered += int(low <= mag <= high)
            row.update(max_covered=covered, active_cells=len(maximums),
                       m6_active_cells=int((actual[:,2]>0).sum()),
                       m6_events=int(actual[:,2].sum()))
            row.update(candidate=index, origin=datetime.fromtimestamp(
                cutoff*86400, timezone.utc).date().isoformat(), b=b)
            records.append(row)
    return records


def aggregate(records, index):
    part = [row for row in records if row["candidate"] == index]
    n = sum(row["events"] for row in part)
    return dict(windows=len(part), events=n,
                conditional_max_coverage=sum(r["max_covered"] for r in part)
                /sum(r["active_cells"] for r in part),
                active_cell_windows=sum(r["active_cells"] for r in part),
                m6_events=sum(r["m6_events"] for r in part),
                m6_active_cells=sum(r["m6_active_cells"] for r in part),
                loglik=sum(row["loglik"] for row in part),
                spatial_loglik_per_event=sum(row["spatial_loglik"] for row in part)/n,
                mae_count=float(np.mean([r["abs_count_error"] for r in part])),
                brier=float(np.mean([r["brier"] for r in part])),
                brier_m6=float(np.mean([r["brier_m6"] for r in part])),
                top10_event_fraction=sum(row["top_events"] for row in part)/n)


def fit_and_evaluate(cache, config):
    options = candidates()
    validation = evaluate(cache, options, day(config["validation_start"]),
                          day(config["validation_end"]), config["forecast_days"],
                          config["min_magnitude"])
    summaries = [dict(parameters=o, **aggregate(validation, i))
                 for i, o in enumerate(options)]
    winner = max(range(len(options)), key=lambda i: summaries[i]["loglik"])
    background = max(range(3), key=lambda i: summaries[i]["loglik"])
    dynamic = max(range(3, len(options)), key=lambda i: summaries[i]["loglik"])
    selected = options[winner]
    models = [options[background], options[dynamic]]
    test = evaluate(cache, models, day(config["validation_end"]),
                    day(config["test_end"]), config["forecast_days"],
                    config["min_magnitude"])
    a, b = aggregate(test, 0), aggregate(test, 1)
    return dict(selected=selected, background=options[background], dynamic=options[dynamic],
                validation=summaries, validation_winner=winner,
                test_background=a, test_dynamic=b,
                information_gain_per_event=(b["loglik"]-a["loglik"])/a["events"],
                validation_records=validation, test_records=test)


def maximum_quantile(lam, b, q, mc):
    if lam <= 1e-10:
        return None
    p0 = math.exp(-lam)
    survival = -math.log(p0+q*(-math.expm1(-lam)))/lam
    return mc-math.log10(survival)/b


def forecast_grid(cache, config, cutoff_text, params):
    cutoff = day(cutoff_text)
    horizon = config["forecast_days"]
    lam = window_predictions(cache, cutoff, horizon, [params])[0]
    b = magnitude_fit(cache["events"], cutoff, config["min_magnitude"])
    grid = cache["grid"]
    result = []
    for i, value in enumerate(lam):
        row = dict(cell=i, latitude=float(grid["lat"][i]),
                   longitude=float(grid["lon"][i]), area_km2=float(grid["area"][i]),
                   expected_count=float(value), p_any=float(-np.expm1(-value)))
        for m in [5, 6, 7]:
            row["p_m"+str(m)] = float(-np.expm1(-value*10**(-b*(m-4.5))))
        for q, label in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
            row["max_magnitude_"+label] = maximum_quantile(float(value), b, q, 4.5)
        result.append(row)
    return result, b
