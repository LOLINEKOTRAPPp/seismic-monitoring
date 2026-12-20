const canvas = document.querySelector("#map")
const ctx = canvas.getContext("2d")
const frame = {x: 54, y: 17, width: 717, height: 378}
const palette = [[235, 243, 247], [149, 197, 205], [255, 206, 117], [182, 48, 41]]

function color(t) {
  const index = Math.min(2, Math.floor(t * 3))
  const part = t * 3 - index
  const rgb = palette[index].map((start, i) =>
    Math.round(start + part * (palette[index + 1][i] - start)))
  return "rgb(" + rgb.join(",") + ")"
}

function ticks(start, end, step) {
  const count = Math.floor((end - start) / step) + 1
  return Array.from({length: count}, (_, i) => start + i * step)
}

export function createMap(settings, onSelect) {
  const [south, north, west, east] = settings.bounds
  const rows = Math.round((north - south) / settings.step)
  const cols = Math.round((east - west) / settings.step)
  const x = lon => frame.x + frame.width * (lon - west) / (east - west)
  const y = lat => frame.y + frame.height * (north - lat) / (north - south)
  const cellW = frame.width / cols
  const cellH = frame.height / rows
  let chosen = null

  function coast() {
    ctx.beginPath()
    for (const ring of settings.land) {
      ring.forEach(([lon, lat], i) => {
        if (i === 0) ctx.moveTo(x(lon), y(lat))
        else ctx.lineTo(x(lon), y(lat))
      })
      ctx.closePath()
    }
    ctx.fillStyle = "rgba(30, 68, 53, 0.09)"
    ctx.fill()
    ctx.strokeStyle = "#4c6864"
    ctx.lineWidth = 1.2
    ctx.stroke()
  }

  function coordinates() {
    ctx.font = "13px system-ui"
    ctx.fillStyle = "#44605d"
    ctx.strokeStyle = "rgba(35, 77, 76, 0.2)"
    ctx.lineWidth = 1
    ctx.textAlign = "center"
    for (const lon of ticks(west, east, 5)) {
      ctx.beginPath()
      ctx.moveTo(x(lon), frame.y)
      ctx.lineTo(x(lon), y(south))
      ctx.stroke()
      ctx.fillText(lon + "°", x(lon), y(south) + 20)
    }
    ctx.textAlign = "right"
    for (const lat of ticks(south, north, 4)) {
      ctx.beginPath()
      ctx.moveTo(frame.x, y(lat))
      ctx.lineTo(x(east), y(lat))
      ctx.stroke()
      ctx.fillText(lat + "°", frame.x - 8, y(lat) + 4)
    }
    ctx.textAlign = "center"
    ctx.font = "600 13px system-ui"
    ctx.fillText("Камчатка", x(163), y(57.4))
    ctx.fillText("Курильские о-ва", x(148.6), y(48.9))
    ctx.fillText("Тихий океан", x(165), y(45.8))
  }

  function draw(cells, layer, maximum, selected) {
    chosen = selected
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.save()
    ctx.beginPath()
    ctx.rect(frame.x, frame.y, frame.width, frame.height)
    ctx.clip()
    const half = settings.step / 2
    for (const cell of cells) {
      const fraction = layer === "density"
        ? Math.log1p(cell.density) / Math.log1p(maximum)
        : cell[layer] / maximum
      ctx.fillStyle = color(fraction)
      ctx.fillRect(x(cell.longitude - half), y(cell.latitude + half), cellW + 0.4, cellH + 0.4)
    }
    coast()
    ctx.restore()
    coordinates()
    const cell = cells[selected]
    const left = x(cell.longitude - half)
    const top = y(cell.latitude + half)
    ctx.strokeStyle = "#fff"
    ctx.lineWidth = 4
    ctx.strokeRect(left, top, cellW, cellH)
    ctx.strokeStyle = "#162d29"
    ctx.lineWidth = 2
    ctx.strokeRect(left, top, cellW, cellH)
  }

  canvas.addEventListener("click", event => {
    const rect = canvas.getBoundingClientRect()
    const px = (event.clientX - rect.left) * canvas.width / rect.width
    const py = (event.clientY - rect.top) * canvas.height / rect.height
    const col = Math.floor((px - frame.x) / cellW)
    const row = Math.floor((py - frame.y) / cellH)
    if (col >= 0 && col < cols && row >= 0 && row < rows) {
      onSelect((rows - 1 - row) * cols + col)
    }
  })

  canvas.addEventListener("keydown", event => {
    const moves = {ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}
    const move = moves[event.key]
    if (chosen === null || !move) return
    event.preventDefault()
    const row = Math.max(0, Math.min(rows - 1, Math.floor(chosen / cols) + move[0]))
    const col = Math.max(0, Math.min(cols - 1, chosen % cols + move[1]))
    onSelect(row * cols + col)
  })

  return draw
}
