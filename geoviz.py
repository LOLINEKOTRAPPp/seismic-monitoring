"""Географические карты PNG и автономная HTML-карта."""
import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from spatial import locate
import numpy as np


def font(size):
    choices = [os.getenv("SEISMIC_FONT", ""),
               "/System/Library/Fonts/Supplemental/Arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for path in choices:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    raise FileNotFoundError("Укажите SEISMIC_FONT с путём к TTF со знаками кириллицы")


def color(value):
    stops = [(245, 249, 255), (135, 206, 210), (255, 217, 110), (210, 57, 45)]
    x = max(0, min(1, value))*3
    i = min(int(x), 2)
    return tuple(round(a+(b-a)*(x-i)) for a, b in zip(stops[i], stops[i+1]))


def polygons(land):
    for feature in land["features"]:
        geo = feature["geometry"]
        values = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
        for polygon in values:
            yield polygon[0]


def project(grid, lon, lat):
    s, n, w, e = grid["bounds"]
    return 130+1140*(lon-w)/(e-w), 160+1080*(n-lat)/(n-s)


def polygon_visible(polygon, bounds):
    s, n, w, e = bounds
    xs, ys = zip(*polygon)
    return max(xs)>=w and min(xs)<=e and max(ys)>=s and min(ys)<=n


def map_image(grid, values, land, title, legend, path, vmax=None, log=False,
              observations=(), footer=""):
    image = Image.new("RGB", (1400, 1450), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 25), title, font=font(36), fill="black")
    draw.text((60, 78), legend, font=font(28), fill="black")
    panel = Image.new("RGB", image.size, "#eff5fa")
    pd = ImageDraw.Draw(panel)
    visible = [p for p in polygons(land) if polygon_visible(p, grid["bounds"])]
    for polygon in visible:
        pd.polygon([project(grid, x, y) for x, y in polygon], fill="#dedcd1")
    top = float(max(values)) if vmax is None else vmax
    top = max(top, 1e-12)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for lon, lat, value in zip(grid["lon"], grid["lat"], values):
        a = project(grid, lon-grid["step"]/2, lat+grid["step"]/2)
        b = project(grid, lon+grid["step"]/2, lat-grid["step"]/2)
        t = math.log1p(value)/math.log1p(top) if log else value/top
        od.rectangle((*a, *b), fill=(*color(t), 175))
    panel = Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB")
    pd = ImageDraw.Draw(panel)
    for polygon in visible:
        pd.line([project(grid, x, y) for x, y in polygon], fill="#454545", width=2)
    image.paste(panel.crop((130, 160, 1271, 1241)), (130, 160))
    draw = ImageDraw.Draw(image)
    for lon in range(140, 176, 5):
        x, _ = project(grid, lon, 40)
        draw.line((x, 160, x, 1240), fill="#aab6c0", width=1)
        draw.text((x-25, 1250), str(lon)+"°", font=font(28), fill="black")
    for lat in range(40, 63, 4):
        _, y = project(grid, 140, lat)
        draw.line((130, y, 1270, y), fill="#aab6c0", width=1)
        draw.text((45, y-15), str(lat)+"°", font=font(28), fill="black")
    for event in observations:
        x, y = project(grid, event["longitude"], event["latitude"])
        radius = 4 if event["magnitude"] < 6 else 9
        draw.ellipse((x-radius,y-radius,x+radius,y+radius), outline="black", width=2)
    for i in range(500):
        t = i/499
        draw.line((330+i, 1320, 330+i, 1344), fill=color(t))
    for i in range(5):
        v = math.expm1(math.log1p(top)*i/4) if log else top*i/4
        draw.text((310+125*i, 1350), f"{v:.2f}", font=font(24), fill="black")
    draw.text((60, 1400), "Береговая линия Natural Earth 1:110m. "+footer,
              font=font(23), fill="black")
    image.save(path)


def maps(grid, history, rows, land, output, cutoff, prefix="", observed=(),
         forecast_only=False):
    if not forecast_only:
        counts = np.bincount(locate(history, grid), minlength=len(rows))
        density = counts / grid["area"] * 10000
        map_image(grid, density, land, "Историческая плотность землетрясений",
                  "Событий на 10 000 км² за весь период. Логарифмический цвет",
                  output/"history_heatmap.png", log=True)
        map_image(grid, [100*r["p_m6"] for r in rows], land,
                  "Вероятность события с M от 6 за 28 суток",
                  "Проценты в ячейке 1° × 1°. Магнитуда по каталогу",
                  output/"forecast_m6.png", footer="Начало прогноза "+cutoff)
    map_image(grid, [100*r["p_any"] for r in rows], land,
              "Вероятность события с M от 4,5 за 28 суток",
              "Проценты в ячейке 1° × 1°. Кружки обозначают последующие события"
              if observed else "Проценты в ячейке 1° × 1°. Сетка вероятностей модели",
              output/(prefix+"forecast_map.png"), vmax=100,
              observations=observed, footer="Начало прогноза "+cutoff)


def interactive_map(grid, rows, land, path, cutoff):
    lines = ["<!doctype html><html lang='ru'><meta charset='utf-8'>",
             "<title>Геопрогноз землетрясений</title><body>",
             "<h1>Геопрогноз на 28 суток с "+cutoff+"</h1>",
             "<p>Наведите курсор на ячейку. Числа относятся к модели и выбранному каталогу.</p>",
             "<p>Диапазон магнитуды максимального события условный, если событие произойдёт.</p>",
             "<select onchange=\"document.querySelectorAll('.layer').forEach(g => g.setAttribute('display', g.id === this.value ? 'inline' : 'none'))\">",
             "<option value='any'>M от 4,5</option><option value='m6'>M от 6</option></select>",
             "<svg width='100%' viewBox='0 0 1400 1450' xmlns='http://www.w3.org/2000/svg'>"]
    for key, field, maximum in [("any", "p_any", 100), ("m6", "p_m6", max(r["p_m6"] for r in rows)*100)]:
        lines.append(f"<g class='layer' id='{key}' display='{'inline' if key=='any' else 'none'}'>")
        for row in rows:
            x, y = project(grid, row["longitude"]-grid["step"]/2, row["latitude"]+grid["step"]/2)
            rgb = color(row[field]*100/max(maximum, 1e-12))
            low, high = row['max_magnitude_q10'], row['max_magnitude_q90']
            interval = f"{low:.1f} — {high:.1f}" if low is not None else "недостаточная интенсивность"
            tip = (f"Центр {row['latitude']:.1f} N {row['longitude']:.1f} E. "
                   f"P(M от 4,5) {row['p_any']:.2%}. P(M от 6) {row['p_m6']:.2%}. "
                   f"Ожидаемое число {row['expected_count']:.3f}. "
                   f"Условный максимум M: {interval}")
            lines.append(f"<rect x='{x}' y='{y}' width='{1140/grid['shape'][1]}' height='{1080/grid['shape'][0]}' fill='rgb{rgb}'><title>{tip}</title></rect>")
        for i in range(100):
            lines.append(f"<rect x='{330+5*i}' y='1320' width='6' height='24' fill='rgb{color(i/99)}'/>")
        lines.append(f"<text x='330' y='1390' font-size='30'>0 % — {maximum:.2f} %</text></g>")
    for polygon in polygons(land):
        if polygon_visible(polygon, grid["bounds"]):
            points = " ".join(f"{x:.1f},{y:.1f}" for x,y in [project(grid,*p) for p in polygon])
            lines.append(f"<polyline points='{points}' fill='none' stroke='#444' stroke-width='2' clip-path='url(#clip)'/>")
    lines.append("<defs><clipPath id='clip'><rect x='130' y='160' width='1140' height='1080'/></clipPath></defs>")
    lines.append("<text x='130' y='80' font-size='32'>Natural Earth 1:110m. Север сверху, восток справа</text></svg></body></html>")
    path.write_text("\n".join(lines), encoding="utf-8")


def comparison_plot(assessment, path):
    image = Image.new("RGB", (1400, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.text((50, 20), "Проверка на 2025 году. Ниже Brier и MAE лучше", font=font(34), fill="black")
    for i,(label,key) in enumerate([("MAE числа событий за 28 суток","mae_count"),
                                     ("Brier для события в ячейке","brier")]):
        a,b = assessment['test_background'][key], assessment['test_dynamic'][key]
        x=60+i*670
        draw.text((x,100),label,font=font(25),fill="black")
        for j,(value,name) in enumerate([(a,"Фон"),(b,"Фон и недавняя активность")]):
            y=200+j*135
            draw.rectangle((x,y,x+500*value/max(a,b),y+45),fill='#307a9b' if j==0 else '#c47732')
            draw.text((x,y+50),f"{name}: {value:.4f}",font=font(24),fill="black")
    draw.text((60,530),"Сравнение на одинаковых окнах. Общая магнитудная модель одинакова.",font=font(28),fill="black")
    image.save(path)
