"""Обновление локального снимка до начала заданных суток UTC."""
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from app import CONFIG, DATA
from processing import download_catalog, load_catalog, prepare_events


def merge(old, incoming):
    versions = {f["id"]: f for f in old["features"]}
    for event in incoming["features"]:
        previous = versions.get(event["id"])
        if previous is None or event["properties"]["updated"] > previous["properties"]["updated"]:
            versions[event["id"]] = event
    return sorted(versions.values(), key=lambda e: (e["properties"]["time"], e["id"]))


def update(end):
    path = DATA / "extended.json"
    previous = load_catalog(path if path.exists() else DATA / "usgs.json")
    start = previous.get("until", CONFIG["end"])
    if date.fromisoformat(end) > datetime.now(timezone.utc).date():
        raise ValueError("Будущая дата")
    if end <= start:
        return {"from":start, "until":end, "added":0, "status":"cached"}
    with TemporaryDirectory(dir=DATA) as directory:
        tmp = Path(directory)/"part.json"
        download_catalog(dict(CONFIG,start=start,end=end),tmp)
        part = load_catalog(tmp)
        events, quality, _ = prepare_events(part,dict(CONFIG,start=start,end=end))
        if quality["invalid"]:
            raise ValueError("Ошибочные поля в ответе USGS")
        ids = {e["id"] for e in events}
        part["features"] = [f for f in part["features"] if f["id"] in ids]
        combined = merge(previous,part)
        value = {"type":"FeatureCollection","features":combined,"until":end}
        tmp.write_text(json.dumps(value,ensure_ascii=False),encoding="utf-8")
        tmp.replace(path)
        return {"from":start,"until":end,"added":len(combined)-len(previous["features"]),"status":"ok"}


def main():
    report = {"utc":datetime.now(timezone.utc).isoformat()}
    try:
        until = sys.argv[1] if len(sys.argv)>1 else datetime.now(timezone.utc).date().isoformat()
        report.update(update(date.fromisoformat(until).isoformat()))
    except Exception as exc:
        report.update(status="error",error=str(exc))
        raise
    finally:
        with (DATA/"loads.jsonl").open("a",encoding="utf-8") as file:
            file.write(json.dumps(report,ensure_ascii=False)+"\n")
        print(report)


if __name__=="__main__":
    main()
