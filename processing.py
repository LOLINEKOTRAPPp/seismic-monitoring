"""Загрузка GeoJSON и подготовка событий каталога USGS."""
import json
import csv
import math
import time
from http.client import HTTPException
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def load_catalog(path):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("type") != "FeatureCollection":
        raise ValueError("Ожидался GeoJSON FeatureCollection")
    if not isinstance(data.get("features"), list):
        raise ValueError("В каталоге нет списка features")
    return data


def download_catalog(config, path):
    south, north, west, east = config["bounds"]
    params = dict(format="geojson", starttime=config["start"],
                  endtime=config["end"], minmagnitude=config["min_magnitude"],
                  minlatitude=south, maxlatitude=north,
                  minlongitude=west, maxlongitude=east,
                  orderby="time-asc", limit=500)
    endpoint = "https://earthquake.usgs.gov/fdsnws/event/1/query?"
    features = []
    for offset in range(1, 20001, 500):
        url = endpoint + urlencode(dict(params, offset=offset))
        request = Request(url, headers={"User-Agent": "SeismicMonitoring/1.0"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    page = {"features": []} if response.status == 204 else json.load(response)
                    if not isinstance(page.get("features"), list):
                        raise ValueError("USGS вернул ответ без списка событий.")
                break
            except (OSError, HTTPException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        batch = page["features"]
        features.extend(batch)
        if len(batch) < 500:
            break
    else:
        raise ValueError("Достигнут лимит: разделите период загрузки")
    data = {"type": "FeatureCollection", "features": features}
    url = endpoint + urlencode(params)
    data["retrieval"] = {"url": url, "fetched_at":
                         datetime.now(timezone.utc).isoformat()}
    temporary = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def number(value):
    if isinstance(value, bool):
        raise ValueError("Логическое значение вместо числа")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Число не является конечным")
    return result


def prepare_events(data, config):
    start = datetime.fromisoformat(config["start"]).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(config["end"]).replace(tzinfo=timezone.utc)
    south, north, west, east = config["bounds"]
    quality = dict(received=len(data["features"]), invalid=0,
                   duplicates=0, filtered=0, accepted=0)
    versions, rejected = {}, []
    for index, feature in enumerate(data["features"]):
        try:
            props = feature["properties"]
            identifier = str(feature.get("id") or "")
            if not identifier:
                raise ValueError("Нет идентификатора")
            lon, lat, depth = map(number, feature["geometry"]["coordinates"])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("Координаты вне диапазона")
            timestamp = number(props["time"])
            moment = datetime.fromtimestamp(timestamp / 1000, timezone.utc)
            magnitude = number(props["mag"])
            updated = number(props.get("updated", timestamp))
            event = dict(id=identifier, time=moment, longitude=lon,
                         latitude=lat, depth=depth, magnitude=magnitude,
                         mag_type=props.get("magType"),
                         event_type=props.get("type"), updated=updated)
            if identifier in versions:
                quality["duplicates"] += 1
                if updated <= versions[identifier]["updated"]:
                    continue
            versions[identifier] = event
        except (KeyError, TypeError, ValueError, OverflowError, OSError) as error:
            quality["invalid"] += 1
            rejected.append(dict(row=index, reason=str(error)))
    events = []
    for event in versions.values():
        inside = (start <= event["time"] < end
                  and south <= event["latitude"] <= north
                  and west <= event["longitude"] <= east
                  and event["magnitude"] >= config["min_magnitude"]
                  and event["event_type"] == "earthquake")
        if inside:
            events.append(event)
        else:
            quality["filtered"] += 1
    events.sort(key=lambda event: (event["time"], event["id"]))
    quality["accepted"] = len(events)
    return events, quality, rejected


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


