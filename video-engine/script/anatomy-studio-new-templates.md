# Anatomy Studio: three new templates

Brief for whoever builds templates in the Anatomy Studio codebase. Add three templates that follow the
same conventions as the existing ones (`eml`, `gears`, `heating`, `exploded`):

- a content schema that describes the SETUP only; the app computes every result and shows it in the readout card
- a crafted isometric machine with many small labelled parts, leader lines and four-tone shading
- named steps, so `render_figure` can take `durations` per step and cut `clips`
- two presets each, registered in `list_templates` with `blurb`, `examples`, `default_view` and `schema`
- the AI writer's template picker must be able to choose them (see "Picker" at the end)

Every number the app shows must be either an input or computed from inputs. Nothing invented.

---

## 1. `reach` — Signal reach: copper vs light

**Blurb:** A bit leaves a chip and runs down a copper cable beside a ruler; the signal bar shrinks with
distance and dies at the cable's reach, then the same bit crosses a transceiver and carries on down a fibre.
The app computes loss per metre, signal left at each mark, and how many times further the fibre goes.

**Categories:** technology, science. **Default view:** azimuth 70, elevation 30 (long, low, side-on so the
ruler reads left to right).

**Examples:** "Why copper stops at one metre in an AI rack", "Copper vs fibre between servers",
"Why faster links need optics".

### Machine
- Left: a chip on a small board, with a connector cage. The bit is a glowing pulse that leaves the chip.
- A copper cable (twin-ax: two copper cores visible in a cut-away section, foil shield, jacket) laid along a
  bench.
- A ruler under the cable, drawn to scale, with tick marks and unit labels. A red flag marks the reach.
- A signal meter that rides with the pulse: a vertical bar that shrinks as the pulse travels, and a small
  "eye" window that closes. At the reach mark the pulse fades out and the meter reads "lost".
- Right (optional, `fibre` set): a pluggable transceiver at the reach mark, then a thin fibre on a spool
  running off the end of the bench. The pulse changes colour (electrical orange to light pink) and continues
  with the meter almost unchanged.
- A break in the bench ("// not to scale beyond here") when the fibre reach is over 5x the copper reach.

### Schema
```
{
  "title": string (max 40),
  "caption": string (max 320; SETUP only. Do NOT state loss per metre or ratios; the app computes them),
  "source": string (max 28, what sends the bit, e.g. "AI chip", "Switch"),
  "rate": string (max 20, per-lane speed label, e.g. "200G per lane"),
  "copper": { "name": string (max 24, e.g. "Passive copper cable"),
              "reach": number (metres at which the link stops working, 0.1 to 100),
              "budgetDb": number (loss the receiver can tolerate, dB, 10 to 45) },
  "fibre": optional { "name": string (max 24, e.g. "Single-mode fibre"),
                      "reach": number (metres, 2 to 100000),
                      "lossDbPerKm": number (0.15 to 3.5) },
  "unit": "m" | "cm" (ruler labelling),
  "marks": optional array of 1 to 4 numbers (distances in metres to stop at and read the meter)
}
```
Rules: `fibre.reach` must exceed `copper.reach`. The app computes: copper loss per metre
(`budgetDb / reach`), signal left at each mark as a percentage (`10^(-dB/10)`), fibre loss over the same
distance, and the reach ratio (`fibre.reach / copper.reach`).

### Steps
1. "Bit leaves" — the pulse leaves the chip; meter full.
2. "Fades on copper" — the pulse travels; the meter drops at each mark.
3. "Dies at reach" — the pulse fades out at the red flag; the readout shows the reach.
4. "Becomes light" — (only with `fibre`) the transceiver converts it; the pulse continues down the fibre.
5. "How much further" — camera pulls back; readout shows the ratio.

### Presets
- `reach-ai-rack-200g`: 200G per lane, passive copper reach 1.0 m, single-mode fibre 500 m.
- `reach-copper-only`: no `fibre`; ends at step 3.

---

## 2. `bandgap` — Two valleys: why one crystal glows and another only gets warm

**Blurb:** Two landscape boards side by side. On each, marbles (electrons) sit in an upper valley above an
empty cup (the hole). On the direct-gap board the cup is straight below, so each marble drops and a lamp
flashes. On the indirect-gap board the cup is off to the side, so a marble needs a sideways knock from a
vibrating hammer and almost always just warms a heat tray instead. The app runs the drops and counts flashes
against heat.

**Categories:** science, technology. **Default view:** azimuth 58, elevation 30.

**Examples:** "Why silicon can't make a laser", "Gallium arsenide vs silicon: light or heat",
"Direct vs indirect band gap", "Why LEDs aren't made of silicon".

### Machine
- Two boards on one bench, each with a name plate. Each board is a cut-away landscape: an upper curve
  (conduction band) with a valley, and a lower curve (valence band) with a cup. A horizontal scale along the
  front edge is labelled "sideways motion" (momentum), a vertical scale "energy".
- Marbles feed from a hopper into the upper valley, one at a time.
- Direct board: the cup is directly under the valley. The marble drops straight down, a lamp on a post
  flashes, and a small photon leaves in the board's emission colour.
- Indirect board: the cup is offset along the sideways scale. A dashed arrow shows the sideways shift
  needed. A hammer on a spring (lattice vibration) swings now and then; only a marble hit at the right moment
  reaches the cup. The rest roll down a side chute into a heat tray whose thermometer rises.
- Counters on each board: "flashes" and "heat".
- Readout card: light per 1,000 electrons on each board, and the ratio between them.

### Schema
```
{
  "title": string (max 40),
  "caption": string (max 320; SETUP only. Do NOT state the ratio; the app computes it),
  "materials": [ exactly 2: {
      "name": string (max 20, e.g. "Gallium arsenide", "Silicon"),
      "gap": "direct" | "indirect",
      "gapEv": number (band gap in eV, 0.3 to 6.5; GaAs 1.42, InP 1.34, Si 1.12, GaN 3.4),
      "lightFraction": number (share of electron drops that give light, 0 to 1; e.g. 0.9 for a good
                       direct-gap crystal, 0.00001 for silicon),
      "approx": boolean (true = show "about" before this material's numbers) } ],
  "drops": integer (marbles shown per board in the fast run, 10 to 40),
  "valleyOffset": number (0 to 1, how far sideways the indirect cup sits; drawing only, default 0.85)
}
```
Rules: at least one material must be "direct". The app computes: emission wavelength in nm
(`1239.84 / gapEv`) and its colour or "infrared"; expected flashes out of `drops` (rounded, and shown as
"fewer than 1" rather than 0 when the expectation is below 0.5); light per 1,000 electrons; and the ratio of
the two `lightFraction` values, rounded to 1 significant figure and prefixed "about" when either material has
`approx: true`.

### Steps
1. "Two crystals" — both boards, marbles waiting.
2. "Straight drop" — one marble on the direct board: drop, flash, photon.
3. "Sideways gap" — one marble on the indirect board: the dashed arrow, the hammer misses, heat tray.
4. "Run them" — `drops` marbles on each board at speed; counters tick.
5. "The gap" — readout: flashes vs heat, and the ratio.

### Presets
- `bandgap-gaas-vs-silicon`: gallium arsenide (direct, 1.42 eV) vs silicon (indirect, 1.12 eV).
- `bandgap-inp-vs-silicon`: indium phosphide (direct, 1.34 eV) vs silicon.

---

## 3. `wafer` — Chips per wafer

**Blurb:** Two or three wafers of different diameters on a bench, each diced into the same chip. The grid
draws on, edge chips that don't fit drop away, the bad ones turn grey, and a counter adds up the good chips.
The app counts whole chips per wafer exactly, applies yield, and compares the wafers.

**Categories:** technology, business. **Default view:** azimuth 45, elevation 48 (high enough to read the
grids).

**Examples:** "Why a 6-inch wafer makes far more laser chips than a 3-inch one",
"300 mm vs 200 mm: chips per wafer", "Why bigger wafers cut cost per chip".

### Machine
- Wafers drawn to scale against a common ruler, each on its own chuck, with a notch or flat and a name plate
  showing the diameter.
- A dicing saw passes; the grid appears. Chips that cross the usable edge lift off into a scrap tray.
- Yield: a probe head sweeps, and failed chips (placed by a seeded random draw) turn grey.
- Good chips lift into a tray per wafer with a counter.
- Optional inset (`costPerWafer` set): a price tag per wafer showing cost per good chip.
- Readout card: whole chips, good chips, area ratio and good-chip ratio against the first wafer.

### Schema
```
{
  "title": string (max 40),
  "caption": string (max 320; SETUP only. Do NOT state chip counts or ratios; the app computes them),
  "chip": { "name": string (max 20, e.g. "Laser chip"),
            "w": number (mm, 0.1 to 40), "h": number (mm, 0.1 to 40),
            "street": number (mm saw lane between chips, 0 to 0.3, default 0.08) },
  "wafers": [ 2 or 3, smallest first: {
      "name": string (max 20, e.g. "3-inch", "6-inch", "300 mm"),
      "diameter": number (mm: 2-inch 50.8, 3-inch 76.2, 4-inch 100, 6-inch 150, 8-inch 200, 12-inch 300),
      "edge": number (mm unusable ring at the rim, 1 to 6, default 3),
      "yield": number (share of whole chips that work, 0.05 to 1),
      "costPerWafer": optional number (processed-wafer cost),
      "material": "silicon" | "indium phosphide" | "gallium arsenide" | "silicon carbide" | "other"
                  (sets the wafer colour) } ],
  "currency": "$" | "€" | "£" | "¥"
}
```
Rules: the app counts whole chips by placing a centred grid of `(w + street) x (h + street)` cells and
keeping only cells whose four corners lie inside the circle of radius `diameter/2 - edge`. It tries both the
chip-centred and street-centred grid offsets and keeps the larger count. Good chips = `round(count x yield)`.
When a wafer holds more than about 2,500 chips, draw a coarser grid and label it "grid not to scale"; the
readout still shows the exact count. It also computes area ratio, good-chip ratio, and cost per good chip
when costs are given.

### Steps
1. "Same chip, two wafers" — wafers to scale, chip shown beside them.
2. "Dice" — the grid draws on; edge chips drop into the scrap tray; whole-chip counters run.
3. "Test" — failed chips turn grey; good-chip counters settle.
4. "Compare" — readout shows the ratios (and cost per good chip if given).

### Presets
- `wafer-3in-vs-6in-inp`: a small laser chip on 3-inch and 6-inch indium phosphide wafers.
- `wafer-200-vs-300-silicon`: a 10 x 10 mm chip on 200 mm and 300 mm silicon wafers.

---

## For all three

- **Themes and overlays:** light, dark and brand themes; `overlay` none / readout / full; follow camera that
  pushes in on the active part of each step and pulls back on the last one.
- **Pacing:** each step must hold cleanly on its last frame, so `durations` can stretch a step to a
  voiceover line.
- **Labels:** leader-line callouts in the same mono style as `eml`; no label may overlap another (the QA
  reviewer flagged an overlap on `eml`: "BIT STREAM" over "voltage on the 50 Ω line").
- **Unverified numbers:** every numeric field must be traced against `facts`, as today.
- **Picker:** add routing hints so the AI writer chooses these templates, not `eml`, for:
  - `reach`: "how far", "reach", "copper cable", "copper vs fibre", "signal fades", "metres"
  - `bandgap`: "why silicon can't", "direct band gap", "indirect", "emit light", "LED material", "laser material"
  - `wafer`: "wafer", "chips per wafer", "dies per wafer", "6-inch", "300 mm", "yield"
- **Acceptance test:** the topic "One bit of data leaves an AI chip on plain copper wire and fades out after
  about one metre; past that it has to travel as light" must pick `reach` and pass QA at 8 or more.
