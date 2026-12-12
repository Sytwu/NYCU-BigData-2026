// Figure 2 of the report: the "lookup + group policy" pipeline, traced on case-study wine 19990.
// Build from Assignment3/:
//   python -c "import typst; typst.compile('docs/figures/framework.typ', output='docs/figures/framework.svg', root='.')"
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 4pt)
#set text(font: "Inter", size: 7pt, fill: rgb("#222"))

#let ink = rgb("#333")
#let blue = (fill: rgb("#E3EEFA"), line: rgb("#4A78B5"))
#let orange = (fill: rgb("#FDEEDF"), line: rgb("#D9822B"))
#let purple = (fill: rgb("#F1E8F7"), line: rgb("#8A63B3"))
#let green = (fill: rgb("#E2F2E3"), line: rgb("#3E8E41"))
#let grey = (fill: rgb("#F4F4F4"), line: rgb("#8C8C8C"))
#let red = rgb("#C8423B")
#let soft = rgb("#6B6B6B")

#let fa = $floor("alc")$
#let title(c, body) = text(weight: "semibold", fill: c.line, size: 7.5pt, body)
#let tag(c, body) = box(fill: c.line, radius: 2pt, inset: (x: 2.5pt, y: 1.5pt), text(fill: white, size: 5.5pt, weight: "semibold", body))
// Panel title as a zero-width node, so it does not widen its grid column.
#let panel-title(c, name, kind) = place(center + horizon, box(width: 200pt, align(center)[#title(c, name) #h(2pt) #tag(c, kind)]))
// Panel widths: L for grid column 1, R for column 3 (see the layout note in the diagram).
#let L = 90pt
#let R = 122pt
#let panel(c) = (fill: c.fill, stroke: (paint: c.line, thickness: 0.7pt, dash: "dashed"), inset: 6pt, corner-radius: 5pt)
#let card(c, body, width: auto) = box(width: width, fill: white, stroke: 0.6pt + c.line, radius: 3pt, inset: 4pt, body)

// Mini feature table of the input wine (alcohol highlighted).
#let features = table(
  columns: (auto, auto), stroke: none, inset: (x: 2.5pt, y: 1.6pt), align: (left, right),
  table.cell(fill: blue.fill)[alcohol], table.cell(fill: blue.fill)[*12.9*],
  [pH], [3.47],
  [total SO#sub[2]], [16],
  [fixed acidity], [6.1],
  table.cell(colspan: 2, align: center, text(fill: soft)[⋯ 11 features]),
)

// Stage-1 lookup table with the active column highlighted.
#let lookup = {
  let hl(x) = table.cell(fill: blue.line, text(fill: white, weight: "bold", x))
  table(
    columns: 6, stroke: 0.4pt + blue.line.lighten(40%), inset: (x: 3pt, y: 2pt), align: center,
    table.cell(fill: white)[#fa], [9], [10], [11], hl[12], [13+],
    table.cell(fill: white)[$T$], [5], [6], [7], hl[8], [6],
  )
}

// Within-group percentile axis: demote region [0, f], the wine's rank r as a marker.
#let pct-axis = {
  let w = 80pt
  let f = 0.40
  let r = 0.004
  box(width: w, height: 22pt, {
    place(top + left, dy: 6pt, box(width: w, height: 6pt, radius: 1pt,
      fill: gradient.linear(orange.fill.darken(4%), orange.line.lighten(10%))))
    place(top + left, dy: 6pt, box(width: f * w, height: 6pt, radius: (left: 1pt),
      fill: red.lighten(70%), stroke: (right: 0.8pt + red)))
    place(top + left, dx: r * w - 2.5pt, dy: 0pt, text(size: 6pt, fill: red)[▼])
    place(top + left, dx: r * w + 5pt, dy: -0.5pt, text(size: 5.5pt, fill: red)[r = .004])
    place(top + left, dy: 14pt, text(size: 5.5pt, fill: ink)[0])
    place(top + left, dx: f * w - 6pt, dy: 14pt, text(size: 5.5pt, fill: red)[f#sub[12] = .40])
    place(top + right, dy: 14pt, text(size: 5.5pt, fill: ink)[1])
  })
}

// SHAP bars for wine 19990 relative to wine 17219 (Fig. 5 of the report).
#let shap-bars = {
  let bar(name, v) = (
    align(right, text(size: 6pt, name)),
    box(width: 46pt, align(right, box(width: calc.abs(v) * 240pt, height: 5pt, fill: rgb("#4C7CC0")))),
    text(size: 6pt, fill: ink, str(v)),
  )
  grid(columns: 3, column-gutter: 3pt, row-gutter: 2.5pt, align: horizon,
    ..bar("alcohol", -0.17), ..bar("pH", -0.11), ..bar(fa, -0.03), ..bar("others", -0.06))
}

#diagram(
  spacing: (12pt, 10pt),
  node-inset: 5pt,
  node-corner-radius: 3pt,
  edge-stroke: 0.7pt + ink,
  mark-scale: 70%,

  // Layout: every panel spans grid columns 1-3. Invisible anchor nodes of fixed width (L in column 1,
  // R in column 3) set the panel edges, so the three panels line up on both sides. All edges are
  // horizontal or vertical: ports at fixed rows plus snap-to keep them off the diagonal.
  // ---- input --------------------------------------------------------------------------------
  node((0, 2.1), align(center)[#title(grey)[Input wine] \ #text(size: 6pt, fill: soft)[test id 19990] #v(-2pt) #features],
    name: <x>, shape: rect, fill: grey.fill, stroke: 0.7pt + grey.line),

  // ---- stage 1 ------------------------------------------------------------------------------
  node((1, 0), circle(radius: 9pt, stroke: 0.7pt + blue.line, fill: white, align(center + horizon, $floor(dot)$)),
    name: <floor>, stroke: none, inset: 0pt),
  node((3, 0), lookup, name: <lut>, stroke: none, inset: 0pt),
  node((1, 0), [], width: L, stroke: none, name: <a1>),
  node((3, 0), [], width: R, stroke: none, name: <b1>),
  node((2, -0.8), panel-title(blue, [Stage 1 · Intrinsic lookup], [rule]), stroke: none, inset: 0pt, width: 1pt, height: 9pt, name: <t1>),
  node(enclose: (<a1>, <b1>, <floor>, <lut>, <t1>), ..panel(blue)),

  // ---- stage 2 ------------------------------------------------------------------------------
  node((1, 1.55), card(orange, width: L)[*CatBoost* classifier \ #text(size: 6pt, fill: soft)[no raw alcohol · E[grade]]],
    name: <cat>, stroke: none, inset: 0pt),
  node((1, 2.65), card(orange, width: L)[*LightGBM* regressor \ #text(size: 6pt, fill: soft)[11 features + #fa · 5 seeds]],
    name: <lgb>, stroke: none, inset: 0pt),
  node((2, 2.1), circle(radius: 9pt, stroke: 0.7pt + orange.line, fill: white, align(center + horizon, text(size: 6pt)[avg])),
    name: <avg>, stroke: none, inset: 0pt),
  node((3, 2.1), align(center)[#text(size: 6pt)[demote if $r <= f_g$] \ #pct-axis \ #text(size: 6pt, fill: soft)[f#sub[11] = .10 · f#sub[12] = .40 · else none]],
    name: <pol>, stroke: none, inset: 0pt),
  node((3, 2.1), [], width: R, stroke: none, name: <b2>),
  node((2, 2.1), [], width: 58pt, stroke: none), // widens column 2 so the pct labels fit
  node((2, 1.12), panel-title(orange, [Stage 2 · Within-group ranking], [learned]), stroke: none, inset: 0pt, width: 1pt, height: 9pt, name: <t2>),
  node(enclose: (<cat>, <lgb>, <avg>, <pol>, <b2>, <t2>), ..panel(orange)),

  // ---- explanation --------------------------------------------------------------------------
  node((1, 4.3), box(width: L - 8pt, align(left)[#title(purple)[TreeSHAP] #h(2pt) #tag(purple)[post hoc] \ #text(size: 6pt, fill: soft)[why 19990 ranks below 17219 (top of 12.x)]]),
    name: <st>, stroke: none, inset: 0pt),
  node((2.6, 4.3), shap-bars, name: <sb>, stroke: none, inset: 0pt),
  node((1, 4.3), [], width: L, stroke: none, name: <a3>),
  node((3, 4.3), [], width: R, stroke: none, name: <b3>),
  node(enclose: (<a3>, <b3>, <st>, <sb>), ..panel(purple), name: <shap>),

  // ---- output -------------------------------------------------------------------------------
  node((4, 1.0), circle(radius: 9pt, stroke: 0.7pt + ink, fill: white, align(center + horizon, $minus$)),
    name: <merge>, stroke: none, inset: 0pt),
  node((5, 1.0), align(center)[#title(green)[Final grade] \ #text(size: 11pt)[#text(fill: gray)[8] → #text(fill: green.line, weight: "bold")[7]]],
    name: <out>, fill: green.fill, stroke: 0.7pt + green.line),

  // ---- edges --------------------------------------------------------------------------------
  edge(<x>, (0, 0), <floor>, "-|>", label: text(size: 6pt)[alcohol], label-side: left, label-pos: 0.2),
  edge(<floor>, <lut>, "-|>", label: text(size: 6pt)[12], label-side: left),
  edge(<lut>, (4, 0), <merge>, "-|>", label: text(size: 6pt)[$T = 8$], label-side: left, label-pos: 0.8),
  edge((0, 1.55), <cat>, "-|>", snap-to: (<x>, auto)),
  edge((0, 2.65), <lgb>, "-|>", snap-to: (<x>, auto)),
  edge(<cat>, (2, 1.55), <avg>, "-|>", label: text(size: 6pt)[pct .006], label-side: left, label-pos: 0.35),
  edge(<lgb>, (2, 2.65), <avg>, "-|>", label: text(size: 6pt)[pct .002], label-side: left, label-pos: 0.35),
  edge(<avg>, <pol>, "-|>"),
  edge(<pol>, (4, 2.1), <merge>, "-|>", label: text(size: 6pt)[$-1$], label-side: right, label-pos: 0.75),
  edge(<merge>, <out>, "-|>"),
  edge(<lgb>, (1, 4.3), "-|>", snap-to: (auto, <shap>), dash: "dashed", stroke: purple.line),
)
