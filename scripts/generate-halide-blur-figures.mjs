import sharp from "sharp";

const dir = new URL("../src/assets/images/", import.meta.url);
const P = {
  bg: "#ffffff",
  ink: "#17263b",
  muted: "#607086",
  grid: "#b8c4d4",
  blue: "#dcecff",
  blueLine: "#2864c5",
  purple: "#eee2ff",
  purpleLine: "#7950b5",
  teal: "#d3f4eb",
  orange: "#ffda9e",
  orangeLine: "#bf6500",
};

const I = [
  [1, 2, 3, 4],
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
];
const clamp = n => Math.max(0, Math.min(3, n));
const H = I.map(row => row.map((_, x) => row[clamp(x - 1)] + row[x] + row[clamp(x + 1)]));
const O = H.map((row, y) => row.map((_, x) => H[clamp(y - 1)][x] + H[y][x] + H[clamp(y + 1)][x]));
if (H[0][1] !== 6 || H[1][1] !== 18 || H[2][1] !== 30 || O[1][1] !== 54) throw new Error("Blur values differ from the article");

function text(x, y, value, size = 24, color = P.ink, weight = 500, anchor = "start") {
  return `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}" font-family="Arial, Helvetica, sans-serif" font-size="${size}" font-weight="${weight}">${value}</text>`;
}
function box(x, y, w, h, fill, stroke = "none", sw = 1, radius = 0) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${radius}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
}
function line(x1, y1, x2, y2, stroke = P.muted, width = 2) {
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}" stroke-linecap="round" marker-end="url(#arrow)"/>`;
}
function svg(w, h, items) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
  <defs>
    <pattern id="hatchA" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="9" height="9" fill="${P.blue}"/><line x1="0" y1="0" x2="0" y2="9" stroke="${P.blueLine}" stroke-width="2" opacity="0.5"/></pattern>
    <pattern id="hatchB" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="9" height="9" fill="${P.purple}"/><line x1="0" y1="0" x2="0" y2="9" stroke="${P.purpleLine}" stroke-width="2" opacity="0.5"/></pattern>
    <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="none" stroke="${P.muted}" stroke-width="1.4"/></marker>
  </defs>${box(0, 0, w, h, P.bg)}${items.join("\n")}</svg>`;
}
async function save(name, w, h, parts) {
  await sharp(Buffer.from(svg(w, h, parts))).png().toFile(new URL(name, dir).pathname);
}

// Draw fills first, then one grid on top. Selection outlines are inset, so
// adjacent highlighted cells never double the border on their top or left.
function grid(parts, x, y, values, cell, opts = {}) {
  const { fill = () => P.bg, outline = () => null, numbers = () => true, tile = null } = opts;
  for (let row = 0; row < 4; row++) for (let col = 0; col < 4; col++) {
    const cx = x + col * cell, cy = y + row * cell;
    parts.push(box(cx, cy, cell, cell, fill(row, col)));
    if (numbers(row, col)) parts.push(text(cx + cell / 2, cy + cell * 0.68, values[row][col], cell * 0.4, P.ink, 600, "middle"));
  }
  for (let k = 0; k <= 4; k++) {
    const a = x + k * cell, b = y + k * cell;
    parts.push(`<line x1="${a}" y1="${y}" x2="${a}" y2="${y + 4 * cell}" stroke="${P.grid}" stroke-width="1.3"/>`);
    parts.push(`<line x1="${x}" y1="${b}" x2="${x + 4 * cell}" y2="${b}" stroke="${P.grid}" stroke-width="1.3"/>`);
  }
  if (tile) {
    const [start, end, color] = tile;
    parts.push(box(x + 2, y + start * cell + 2, 4 * cell - 4, (end - start + 1) * cell - 4, "none", color, 3));
  }
  for (let row = 0; row < 4; row++) for (let col = 0; col < 4; col++) {
    const color = outline(row, col);
    if (color) parts.push(box(x + col * cell + 3, y + row * cell + 3, cell - 6, cell - 6, "none", color, 2));
  }
}

function gridLabel(parts, x, y, label) { parts.push(text(x, y - 12, label, 21, P.ink, 700)); }
function legend(parts, x, y, items) {
  let at = x;
  for (const [label, color, hatched = false] of items) {
    parts.push(box(at, y - 18, 24, 24, hatched ? `url(#${color})` : color, P.grid, 1));
    parts.push(text(at + 33, y + 1, label, 20, P.muted));
    at += 33 + label.length * 12 + 24;
  }
}

// The numerical example supplies the values used by every smaller timeline.
{
  const p = [text(60, 65, "I  →  H  →  O", 40, P.ink, 700), text(60, 101, "4 × 4 · clamp-to-edge · no normalization", 21, P.muted)];
  const xs = [105, 650, 1195], y = 220, c = 70;
  for (const [x, name] of xs.map((x, i) => [x, ["I", "H", "O"][i]])) gridLabel(p, x, y, name);
  grid(p, xs[0], y, I, c, { fill: (r, col) => r < 3 && col < 3 ? P.blue : P.bg, outline: (r, col) => r < 3 && col < 3 ? P.blueLine : null });
  grid(p, xs[1], y, H, c, { fill: (r, col) => r < 3 && col === 1 ? P.teal : P.bg, outline: (r, col) => r < 3 && col === 1 ? P.blueLine : null });
  grid(p, xs[2], y, O, c, { fill: (r, col) => r === 1 && col === 1 ? P.orange : P.bg, outline: (r, col) => r === 1 && col === 1 ? P.orangeLine : null });
  p.push(line(430, 360, 600, 360)); p.push(line(975, 360, 1145, 360));
  p.push(text(60, 590, "O(2,2) = 6 + 18 + 30 = 54", 30, P.ink, 700));
  await save("halide-blur-4x4.png", 1600, 640, p);
}

const deps = row => [...new Set([clamp(row - 1), row, clamp(row + 1)])];

// Breadth first: one complete H matrix is produced and stored before any O.
{
  const p = [text(55, 66, "Breadth first", 39, P.ink, 700)];
  const x0 = 225, gap = 280, c = 48, Hx = 605, yH = 170, yO = 485;
  p.push(text(Hx + 2 * c, 125, "H", 26, P.blueLine, 700, "middle"));
  grid(p, Hx, yH, H, c, { fill: () => P.blue, tile: [0, 3, P.blueLine] });
  for (let lane = 0; lane < 4; lane++) {
    const x = x0 + lane * gap;
    p.push(text(x + 2 * c, 716, `O${lane + 1}`, 26, P.ink, 700, "middle"));
    grid(p, x, yO, O, c, {
      fill: (r, col) => r === lane && col === 1 ? P.orange : P.bg,
      outline: (r, col) => r === lane && col === 1 ? P.orangeLine : null,
      numbers: (r, col) => r === lane && col === 1,
    });
    p.push(line(Hx + 26 + lane * 48, yH + 4 * c + 12, x + 2 * c, yO - 18));
  }
  p.push(text(55, yH + 110, "t0  H", 25, P.blueLine, 700));
  p.push(text(55, yO + 110, "t1  O", 25, P.orangeLine, 700));
  legend(p, 225, 762, [["computed once", P.blue], ["output", P.orange]]);
  await save("halide-blur-breadth-first-matrix.png", 1400, 805, p);
}

// Total fusion: columns are independent output lanes; rows are time steps.
{
  const p = [text(55, 66, "Total fusion", 39, P.ink, 700)];
  const x0 = 225, gap = 280, c = 48, yH = 170, yO = 485;
  for (let lane = 0; lane < 4; lane++) {
    const x = x0 + lane * gap, d = deps(lane);
    p.push(text(x + 2 * c, 125, `O${lane + 1}`, 26, P.ink, 700, "middle"));
    grid(p, x, yH, H, c, { fill: (r, col) => col === 1 && d.includes(r) ? P.blue : P.bg, outline: (r, col) => col === 1 && d.includes(r) ? P.blueLine : null, numbers: (r, col) => col === 1 && d.includes(r) });
    grid(p, x, yO, O, c, { fill: (r, col) => r === lane && col === 1 ? P.orange : P.bg, outline: (r, col) => r === lane && col === 1 ? P.orangeLine : null, numbers: (r, col) => r === lane && col === 1 });
    p.push(line(x + 2 * c, yH + 4 * c + 15, x + 2 * c, yO - 17));
  }
  p.push(text(55, yH + 110, "t0  H", 25, P.blueLine, 700));
  p.push(text(55, yO + 110, "t1  O", 25, P.orangeLine, 700));
  legend(p, 225, 762, [["computed", P.blue], ["output", P.orange]]);
  await save("halide-blur-fusion-matrix.png", 1400, 805, p);
}

// Sliding: columns are time steps. Green cells are retained H values.
{
  const p = [text(55, 66, "Sliding window", 39, P.ink, 700)];
  const x0 = 170, gap = 257, c = 43, yH = 177, yO = 475;
  const stages = [
    { fresh: [0, 1], kept: [], out: null },
    { fresh: [2], kept: [0, 1], out: 0 },
    { fresh: [3], kept: [0, 1, 2], out: 1 },
    { fresh: [], kept: [1, 2, 3], out: 2 },
    { fresh: [], kept: [2, 3], out: 3 },
  ];
  for (let t = 0; t < stages.length; t++) {
    const x = x0 + t * gap, s = stages[t];
    p.push(text(x + 2 * c, 130, `t${t}`, 25, P.ink, 700, "middle"));
    grid(p, x, yH, H, c, { fill: (r, col) => col === 1 && s.fresh.includes(r) ? P.blue : col === 1 && s.kept.includes(r) ? P.teal : P.bg, outline: (r, col) => col === 1 && s.out !== null && deps(s.out).includes(r) ? P.orangeLine : null, numbers: (r, col) => col === 1 && (s.fresh.includes(r) || s.kept.includes(r)) });
    grid(p, x, yO, O, c, { fill: (r, col) => r === s.out && col === 1 ? P.orange : P.bg, outline: (r, col) => r === s.out && col === 1 ? P.orangeLine : null, numbers: (r, col) => r === s.out && col === 1 });
    if (t < stages.length - 1) p.push(line(x + 4 * c + 20, yH + 2 * c, x + gap - 20, yH + 2 * c));
  }
  p.push(text(55, yH + 100, "H", 25, P.blueLine, 700));
  p.push(text(55, yO + 100, "O", 25, P.orangeLine, 700));
  legend(p, 170, 730, [["new H", P.blue], ["reused H", P.teal], ["output", P.orange]]);
  await save("halide-blur-sliding-matrix.png", 1500, 775, p);
}

// A tile owns a colored pair of O rows. Both tiles compute H rows 2 and 3;
// those H cells use diagonal hatching, even when the two tiles run together.
const tile = {
  A: { rows: [0, 1], color: P.blue, line: P.blueLine, hatch: "hatchA" },
  B: { rows: [2, 3], color: P.purple, line: P.purpleLine, hatch: "hatchB" },
};
function tilePanel(parts, x, y, name, newH, heldH, outRows, c = 38) {
  const t = tile[name], Hx = x, Ox = x + 186, gy = y + 34;
  parts.push(text(x + 152, y + 8, name, 23, t.line, 700, "middle"));
  gridLabel(parts, Hx, gy, "H"); gridLabel(parts, Ox, gy, "O");
  grid(parts, Hx, gy, H, c, {
    fill: r => newH.includes(r) ? ([1, 2].includes(r) ? `url(#${t.hatch})` : t.color) : heldH.includes(r) ? P.teal : P.bg,
    outline: (r, col) => col === 1 && [...newH, ...heldH].includes(r) ? t.line : null,
    numbers: (r, col) => col === 1 && [...newH, ...heldH].includes(r),
  });
  grid(parts, Ox, gy, O, c, {
    fill: r => outRows.includes(r) ? P.orange : t.rows.includes(r) ? t.color : P.bg,
    outline: (r, col) => outRows.includes(r) && col === 1 ? P.orangeLine : null,
    numbers: (r, col) => outRows.includes(r) && col === 1,
    tile: [t.rows[0], t.rows[1], t.line],
  });
}

function tiledTimeline(name, title, columns) {
  const c = 38, p = [text(55, 60, title, 38, P.ink, 700)];
  const x0 = columns.length === 2 ? 250 : 170, gap = 430;
  for (let t = 0; t < columns.length; t++) {
    const x = x0 + t * gap;
    p.push(text(x + 166, 125, `t${t}`, 27, P.ink, 700, "middle"));
    tilePanel(p, x, 180, "A", columns[t].A.newH, columns[t].A.heldH, columns[t].A.out, c);
    tilePanel(p, x, 430, "B", columns[t].B.newH, columns[t].B.heldH, columns[t].B.out, c);
  }
  p.push(box(62, 205, 8, 165, P.blue)); p.push(box(62, 455, 8, 165, P.purple));
  p.push(text(82, 296, "A", 28, P.blueLine, 700)); p.push(text(82, 546, "B", 28, P.purpleLine, 700));
  legend(p, 160, 697, [["Tile A", P.blue], ["Tile B", P.purple], ["overlap", "hatchA", true], ["output now", P.orange]]);
  return save(name, columns.length === 2 ? 1220 : 1500, 740, p);
}

await tiledTimeline("halide-blur-tiles-matrix.png", "Tiles", [
  { A: { newH: [0, 1, 2], heldH: [], out: [] }, B: { newH: [1, 2, 3], heldH: [], out: [] } },
  { A: { newH: [], heldH: [0, 1, 2], out: [0, 1] }, B: { newH: [], heldH: [1, 2, 3], out: [2, 3] } },
]);
await tiledTimeline("halide-blur-tiled-sliding-matrix.png", "Sliding within tiles", [
  { A: { newH: [0, 1], heldH: [], out: [] }, B: { newH: [1, 2, 3], heldH: [], out: [] } },
  { A: { newH: [2], heldH: [0, 1], out: [0] }, B: { newH: [], heldH: [1, 2, 3], out: [2] } },
  { A: { newH: [], heldH: [0, 1, 2], out: [1] }, B: { newH: [], heldH: [1, 2, 3], out: [3] } },
]);
console.log("Generated six Halide blur figures.");
