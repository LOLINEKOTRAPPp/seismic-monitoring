"""Мониторинг сейсмической активности Камчатки и Курил."""
import argparse
import json
import math
import webbrowser
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer

import numpy as np

from geoviz import polygon_visible, polygons
from processing import download_catalog, load_catalog, prepare_events
from spatial import forecast_grid, prepare

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PARAMETERS = {"model": "recent", "bandwidth_km": 50, "tau_days": 7, "weight": 0.25}
ASSETS = {
    "/": ("index.html", "text/html"),
    "/map.js": ("map.js", "text/javascript"),
    "/ui.js": ("ui.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def settings():
    land = json.loads((DATA / "land.geojson").read_text(encoding="utf-8"))
    return {
        "start": CONFIG["start"],
        "default": CONFIG["end"],
        "first": CONFIG["validation_end"],
        "today": datetime.now(timezone.utc).date().isoformat(),
        "bounds": CONFIG["bounds"],
        "step": CONFIG["grid_step"],
        "horizon": CONFIG["forecast_days"],
        "land": [p for p in polygons(land) if polygon_visible(p, CONFIG["bounds"])],
    }


def load_source(source, cutoff, config):
    if source == "extended":
        data = load_catalog(DATA / "extended.json")
        if config["end"] > data["until"]:
            raise ValueError("Сначала обновите каталог до выбранной даты.")
        return data
    if source == "snapshot":
        if cutoff > date.fromisoformat(CONFIG["end"]):
            raise ValueError("Для этой даты выберите загрузку из USGS.")
        return load_catalog(DATA / "usgs.json")
    if source == "usgs":
        with TemporaryDirectory(prefix="seismic-usgs-") as folder:
            path = Path(folder) / "catalog.json"
            download_catalog(config, path)
            return load_catalog(path)
    raise ValueError("Выберите источник каталога.")


def calculate(request):
    if not isinstance(request, dict):
        raise ValueError("Ожидались параметры расчёта.")
    source = request.get("source")
    try:
        cutoff = date.fromisoformat(request.get("cutoff", ""))
    except (TypeError, ValueError) as error:
        raise ValueError("Укажите дату начала прогноза.") from error
    today = datetime.now(timezone.utc).date()
    if not date.fromisoformat(CONFIG["validation_end"]) <= cutoff <= today:
        first = date.fromisoformat(CONFIG["validation_end"]).strftime("%d.%m.%Y")
        raise ValueError(f"Допустимые даты: с {first} по сегодняшний день по UTC.")

    config = dict(CONFIG, end=cutoff.isoformat())
    events, quality, _ = prepare_events(load_source(source, cutoff, config), config)
    if not events:
        raise ValueError("В каталоге за выбранный период нет землетрясений.")
    cache = prepare(events, config)
    cells, b = forecast_grid(cache, config, config["end"], PARAMETERS)
    counts = np.bincount(cache["cells"], minlength=len(cells))
    for cell, count in zip(cells, counts):
        cell["observed_count"] = int(count)
        cell["density"] = int(count) * 10_000 / cell["area_km2"]
    expected = math.fsum(cell["expected_count"] for cell in cells)
    region = {
        key: -math.expm1(-expected * 10 ** (-b * (magnitude - 4.5)))
        for key, magnitude in (("p_any", 4.5), ("p_m5", 5), ("p_m6", 6), ("p_m7", 7))
    }
    end = cutoff + timedelta(days=config["forecast_days"])
    return dict(cutoff=config["end"], end=end.isoformat(), cells=cells,
                quality=quality, expected=expected, region=region, source=source)


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status, value):
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_body(status, "application/json", payload)

    def do_GET(self):
        if self.path == "/environment.html":
            self.send_body(200, "text/html", (ROOT / "results/environment.html").read_bytes())
        elif self.path == "/check":
            self.send_body(200, "text/html", (ROOT / "results/panel.html").read_bytes())
        elif self.path == "/settings":
            self.send_json(200, settings())
        elif self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            self.send_body(200, content_type, (ROOT / "web" / name).read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/forecast":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Ожидались параметры в формате JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 1024:
                raise ValueError("Некорректный размер запроса.")
            result = calculate(json.loads(self.rfile.read(length)))
        except (OSError, HTTPException):
            self.send_json(502, {
                "error": "Каталог недоступен. Попробуйте встроенный снимок."
            })
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
        else:
            self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Откройте {url}", flush=True)
        if not args.no_browser:
            Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
