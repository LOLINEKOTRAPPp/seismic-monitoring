import {createMap} from "./map.js"

const byId = id => document.getElementById(id)
const form = byId("request")
const source = byId("source")
const cutoff = byId("cutoff")
const run = byId("run")
const layer = byId("layer")
const status = byId("status")
const threshold = {p_any: "4,5", p_m5: "5", p_m6: "6", p_m7: "7"}

let settings
let draw
let result
let selected

const decimal = (value, digits = 0) => value.toLocaleString("ru-RU", {
  minimumFractionDigits: digits, maximumFractionDigits: digits
})
const shortDate = value => value.split("-").reverse().join(".")
const period = (start, end) => shortDate(start) + " – " + shortDate(end)
function percent(value) {
  if (value > 0 && value < 0.00005) return "< 0,01%"
  if (value < 1 && value > 0.99995) return "> 99,99%"
  return decimal(100 * value, 2) + "%"
}
const set = (id, text) => { byId(id).textContent = text }

function showStatus(text, isError = false) {
  status.textContent = text
  status.classList.toggle("error", isError)
}

function updateDateLimits() {
  cutoff.max = source.value === "snapshot" ? settings.default : settings.today
  if (cutoff.value > cutoff.max) cutoff.value = cutoff.max
}

function renderMap() {
  const key = layer.value
  const history = key === "density"
  const maximum = Math.max(...result.cells.map(cell => cell[key]), 1e-12)
  const cell = result.cells[selected]
  draw(result.cells, key, maximum, selected)

  set("map-title", history ? "Историческая плотность" : "Пространственный прогноз")
  const legend = history
    ? "Событий на 10 000 км² · логарифмическая шкала"
    : "Вероятность хотя бы одного события"
  set("legend-label", legend)
  set("scale-max", history ? decimal(maximum, 1) : percent(maximum))
  const half = settings.step / 2
  const latitude = (cell.latitude - half) + "–" + (cell.latitude + half) + "° с. ш."
  const longitude = (cell.longitude - half) + "–" + (cell.longitude + half) + "° в. д."
  set("coordinates", latitude + ", " + longitude)
  set("cell-label", history
    ? "Событий на 10 000 км²"
    : "Вероятность события от M " + threshold[key])
  set("cell-value", history ? decimal(cell.density, 1) : percent(cell[key]))
  set("observed", decimal(cell.observed_count))
  set("cell-expected", decimal(cell.expected_count, 2))
  const low = cell.max_magnitude_q10
  const high = cell.max_magnitude_q90
  set("range", low === null ? "—" : decimal(Math.floor(low * 10) / 10, 1)
    + "–" + decimal(Math.ceil(high * 10) / 10, 1))
  const regionalKey = history ? "p_any" : key
  set("region-label",
    "Вероятность события от M " + threshold[regionalKey] + " во всём регионе")
  set("region-value", percent(result.region[regionalKey]))
}

function showResult(data) {
  result = data
  selected = data.cells.reduce((best, cell) =>
    cell.p_any > best.p_any ? cell : best).cell
  set("accepted", decimal(data.quality.accepted))
  set("history", period(settings.start, data.cutoff))
  set("period", period(data.cutoff, data.end))
  set("forecast-days", settings.horizon + " суток · конечная дата не включена")
  set("expected", decimal(data.expected, 2))
  byId("results").hidden = false
  renderMap()
  showStatus(data.source === "snapshot"
    ? "Расчёт по сохранённому снимку"
    : data.source === "extended" ? "Дополненный снимок" : "Данные загружены из USGS")
}

form.addEventListener("submit", async event => {
  event.preventDefault()
  source.disabled = cutoff.disabled = run.disabled = true
  byId("results").hidden = true
  showStatus(source.value === "usgs"
    ? "Загружаем данные USGS и считаем прогноз…"
    : "Считаем прогноз по снимку…")
  try {
    const response = await fetch("/forecast", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source: source.value, cutoff: cutoff.value})
    })
    const data = await response.json()
    if (!response.ok) throw new Error(data.error)
    showResult(data)
  } catch (error) {
    const message = error instanceof TypeError
      ? "Связь с приложением прервалась."
      : error.message
    showStatus(message, true)
  } finally {
    source.disabled = cutoff.disabled = run.disabled = false
  }
})

source.addEventListener("change", updateDateLimits)
layer.addEventListener("change", renderMap)

async function initialize() {
  try {
    const response = await fetch("/settings")
    if (!response.ok) throw new Error()
    settings = await response.json()
    draw = createMap(settings, id => {
      selected = id
      renderMap()
    })
    cutoff.min = settings.first
    cutoff.value = settings.default
    updateDateLimits()
    source.disabled = cutoff.disabled = run.disabled = false
    form.requestSubmit()
  } catch {
    showStatus("Не удалось загрузить настройки приложения.", true)
  }
}

initialize()
