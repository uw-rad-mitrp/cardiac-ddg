// Small D3 chart helpers. D3 is loaded as the global `d3` from vendor/d3.min.js.
/* global d3 */

const MARGIN = { top: 16, right: 16, bottom: 44, left: 54 };

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/**
 * Line chart with optional shaded x-bands, vertical lines, top ticks and point markers.
 * series: [{values: [{x, y}], color, width, label}]  (y may be NaN to break the line)
 * Hovering shows a crosshair and the nearest value of each labelled series.
 */
export function lineChart(container, spec) {
  const width = Math.max(320, container.clientWidth || 720);
  const height = spec.height ?? 220;
  const innerW = width - MARGIN.left - MARGIN.right;
  const innerH = height - MARGIN.top - MARGIN.bottom;
  const x = d3.scaleLinear().domain(spec.xDomain).range([0, innerW]);
  const y = (spec.yLog ? d3.scaleLog() : d3.scaleLinear()).domain(spec.yDomain).range([innerH, 0]);
  if (!spec.yLog) y.nice(5);

  d3.select(container).selectAll("*").remove();
  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${width} ${height}`).attr("role", "img").attr("aria-label", spec.ariaLabel ?? "");
  const g = svg.append("g").attr("transform", `translate(${MARGIN.left},${MARGIN.top})`);
  const clipId = `clip-${Math.random().toString(36).slice(2)}`;
  g.append("clipPath").attr("id", clipId).append("rect").attr("width", innerW).attr("height", innerH);

  for (const band of spec.bands ?? []) {
    g.append("rect").attr("x", x(band.x0)).attr("width", Math.max(0, x(band.x1) - x(band.x0)))
      .attr("y", 0).attr("height", innerH).attr("fill", css(band.color));
  }
  const yAxis = d3.axisLeft(y).ticks(5, spec.yLog ? "~e" : undefined).tickSize(-innerW).tickPadding(8);
  g.append("g").call(yAxis).call((sel) => {
    sel.select(".domain").remove();
    sel.selectAll("line").attr("stroke", css("--grid"));
  });
  g.append("g").attr("transform", `translate(0,${innerH})`)
    .call(d3.axisBottom(x).ticks(Math.min(10, Math.floor(innerW / 70))).tickSizeOuter(0).tickPadding(6))
    .call((sel) => {
      sel.select(".domain").attr("stroke", css("--rule"));
      sel.selectAll("line").attr("stroke", css("--rule"));
    });
  svg.append("text").attr("x", MARGIN.left + innerW / 2).attr("y", height - 6)
    .attr("text-anchor", "middle").text(spec.xLabel ?? "");
  svg.append("text").attr("transform", `translate(13,${MARGIN.top + innerH / 2}) rotate(-90)`)
    .attr("text-anchor", "middle").text(spec.yLabel ?? "");

  const plot = g.append("g").attr("clip-path", `url(#${clipId})`);
  for (const v of spec.vlines ?? []) {
    plot.append("g").selectAll("line").data(v.xs.filter((d) => d >= spec.xDomain[0] && d <= spec.xDomain[1]))
      .join("line").attr("x1", x).attr("x2", x).attr("y1", v.top ? 0 : 0).attr("y2", v.top ? 10 : innerH)
      .attr("stroke", css(v.color)).attr("stroke-width", v.width ?? 1.2);
  }
  const line = d3.line().defined((d) => Number.isFinite(d.y) && (!spec.yLog || d.y > 0))
    .x((d) => x(d.x)).y((d) => y(d.y));
  for (const s of spec.series) {
    plot.append("path").attr("d", line(s.values)).attr("fill", "none")
      .attr("stroke", css(s.color)).attr("stroke-width", s.width ?? 1.6)
      .attr("stroke-opacity", s.opacity ?? 1).attr("stroke-linejoin", "round");
  }
  for (const p of spec.points ?? []) {
    plot.append("g").selectAll("circle").data(p.values).join("circle")
      .attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.y)).attr("r", p.hollow ? 3.4 : 4)
      .attr("fill", css(p.hollow ? "--surface" : p.color))
      .attr("stroke", css(p.hollow ? p.color : "--surface")).attr("stroke-width", p.hollow ? 1.8 : 1.5);
  }

  // hover: crosshair and readout of the labelled series
  const labelled = spec.series.filter((s) => s.label);
  if (labelled.length === 0) return;
  const cross = g.append("line").attr("y1", 0).attr("y2", innerH).attr("stroke", css("--muted"))
    .attr("stroke-dasharray", "3 3").style("display", "none");
  const readout = g.append("text").attr("class", "readout").attr("x", innerW).attr("y", -3)
    .attr("text-anchor", "end");
  const bisect = d3.bisector((d) => d.x).center;
  g.append("rect").attr("width", innerW).attr("height", innerH).attr("fill", "transparent")
    .on("pointermove", (event) => {
      const xv = x.invert(d3.pointer(event)[0]);
      cross.style("display", null).attr("x1", x(xv)).attr("x2", x(xv));
      const parts = labelled.map((s) => {
        const d = s.values[bisect(s.values, xv)];
        return `${s.label} ${d && Number.isFinite(d.y) ? spec.format(d.y) : "n/a"}`;
      });
      readout.text(`${spec.xFormat(xv)}   ${parts.join("   ")}`);
    })
    .on("pointerleave", () => { cross.style("display", "none"); readout.text(""); });
}

let lut = null;
function colourTable() {
  if (!lut) {
    lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const c = d3.rgb(d3.interpolateMagma(i / 255));
      lut.set([c.r, c.g, c.b], i * 3);
    }
  }
  return lut;
}

/**
 * Draw a small scalar image, scaled up with smoothing, on a canvas.
 * outline: optional list of voxel indices to outline (drawn as unsmoothed squares).
 */
export function drawImage(canvas, values, ny, nx, vmax, outline = null) {
  const table = colourTable();
  const small = new OffscreenCanvas(nx, ny);
  const image = new ImageData(nx, ny);
  for (let v = 0; v < ny * nx; v++) {
    const i = Math.max(0, Math.min(255, Math.round((255 * values[v]) / vmax))) * 3;
    image.data.set([table[i], table[i + 1], table[i + 2], 255], v * 4);
  }
  small.getContext("2d").putImageData(image, 0, 0);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
  if (outline) {
    const sx = canvas.width / nx, sy = canvas.height / ny;
    ctx.strokeStyle = "#7fd1ff";
    ctx.lineWidth = 1;
    for (const v of outline) {
      ctx.strokeRect((v % nx) * sx + 0.5, Math.floor(v / nx) * sy + 0.5, sx - 1, sy - 1);
    }
  }
}
