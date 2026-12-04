# COHR companion video: production script (draft 2, after four reviews, 4 Dec 2026)

Built from draft 1, the four dossiers and the four review notes. One new check this pass: broker daily bars confirm the 4 Dec 2026 close at $244.30 (prior close $270.04, -9.5%; intraday low $238.70). I opened no other new sources; every new figure comes from a reviewer's stated source and carries that reviewer's tag. Nothing came from memory (no notes exist).

Spoken length: **2,863 words** including six audio clips (counted by script from /tmp/claude-0/s/776805129659/scratchpad/script/vo_v2.txt, which holds the spoken lines only). About 17.5 minutes at voiceover pace. Sections 0 to 6 (technology) are 67% of the words. The owner's position line in section 9 is not counted. The draft-1 saved copy at /tmp/claude-0/s/776805129659/scratchpad/script/cohr_script.md was not overwritten; this message is the only full copy of draft 2.

Tags: [R] read in a primary source by a dossier author or reviewer, [S] secondary only, [T] textbook or reviewer's own knowledge with no source read, [CALC] arithmetic on sourced numbers, [MGMT] rests only on management's word, [UNVERIFIED] not confirmed. Anything tagged [S], [T] or [UNVERIFIED] needs the page opened before it goes on screen.

## Title options

1. **NVIDIA Put $2 Billion Into Something Silicon Can't Do Well** (recommended; browse)
2. **Earned $2.09 a Share, Burned $4.30: The Physics Behind Coherent (COHR)** (search; test against 1)
3. Good Pipe, Bad Lamp: Why AI Needs a Crystal Silicon Can't Replace
4. The Part of AI That Silicon Can't Build Well (and Who Gets Paid for It)

"Put ... into", not "paid": NVIDIA bought about 7.8M new shares at $256.80 [R]. "Can't do well", not "can't": the script itself says silicon can emit light, just not efficiently. Keep "(COHR)" in the description and chapters for title 1.

## Thumbnail concepts

1. **Split frame.** Left: a dull grey chip with a dead bulb icon, labelled SILICON. Right: a blazing crystal in tweezers, scale cheated so it fills a quarter of the frame. Text: "GOOD PIPE. BAD LAMP." (Use "60,000x WORSE" only if a primary citation for that figure is found.)
2. **The receipt.** The glowing crystal sitting on a till receipt that shows only "+$2.09" in green and "-$4.30" in red. No other text.
3. **"FOR THIS?"** A "$2B" arrow pointing at the glowing crystal. No NVIDIA logo.

## Recurring devices

- **Journey strip** (bottom of frame): GPU, copper, module, laser, glass, sensor, GPU. Current stop lit, with a two-line tag ("Coherent sells: ..." / "Risk: ..."). Visual only; the narration never refers to "stops".
- **Receipt** (top right from the cold open): "1 share COHR, Sept 2026 quarter". Four lines at most at any time.
- **Dictionary cards**, three seconds each, only for terms the narration also explains aloud: lane, wafer, transceiver/module, yield, gross margin.
- **[MGMT] badge** on every claim that rests only on management's word.
- The charge sheet and stamps from draft 1 are gone.
- Audio clips never play over a bare waveform: each runs over the toy it is about, with word-by-word captions, name and date.
- A two-second card at 0:02 and the description carry "Education from public sources, not investment advice." It is not narrated at the end.

---

## THE SCRIPT

### 0. Cold open (0:00 to 0:59)

**VO:** In March 2026, NVIDIA, a company built on silicon chips, put two billion dollars into a company called Coherent. Coherent makes something silicon is terrible at. Light.
**SCREEN:** NVIDIA release, 2 March 2026, "$2 billion" highlighted [R]. Small card: "Education, not advice." Cut to black.

**VO:** This is one bit of data, leaving an AI chip. On plain copper wire, at today's top speed, it gets about this far. One metre. Past that, it has to travel as light. And at turning electricity into light, silicon is tens of thousands of times worse than a crystal that can.
**SCREEN:** One dot of light on an isometric GPU runs along a copper cable beside a ruler, dims, dies at 1 m. Source strip: "Passive copper at 200G per lane: 1.0 m [R: Cisco Live 2026 deck]". Then one tall bar; the camera zooms into its baseline until a one-pixel bar shows. Fixed readable label: "Rate of light emission, silicon vs gallium arsenide: tens of thousands of times lower (one educational source gives about 60,000 [R: semiconlearn]; primary citation needed)".

**VO:** Last quarter, Coherent earned two dollars and nine cents for each of its shares. And for each share, four dollars thirty more cash went out than came in. Its stock has fallen the day after each of its last four earnings reports.
**SCREEN:** The receipt prints: "Earned: +$2.09 (adjusted; official GAAP $1.90)" in green; "Cash from the business minus factory spending: -$4.30" in red [CALC: (-$92.7M - $775.5M) / 202.0M shares]. Four small red bars: -0.8%, -7.4%, -8.0%, -13.0% [broker closes, CALC].

**AUDIO (real call audio, Jim Anderson, CEO, 4 Nov 2026):** "Most of the gross margin benefit of our indium phosphide expansion is still ahead of us."
**SCREEN:** Clip over the receipt, red line pulsing. Name, date.

**VO:** That's the chief executive, in November. So, two questions. Why can't silicon do this? And if this part is so scarce, where's the money?
**SCREEN:** The dot frozen at the one-metre mark beside the receipt. Hard cut.

### 1. Why can't the wire just carry it? (0:59 to 2:07)

**VO:** Start with the wire. The obvious answer is that light is faster. But signals in copper are fast too. Speed isn't the problem. Loss is.
**SCREEN:** Card for three seconds: "Wrong answer: light is faster." Red line through it. [That copper signals travel at a large fraction of light speed is T; cite a textbook in the description.]

**VO:** Sending more data means wiggling the signal faster. Copper eats fast wiggles. Shake a long rope slowly, and the wave reaches the far end. Shake it fast, and it dies on the way.
**SCREEN:** Tabletop: a long rope shaken slowly, then fast. Caption: "An analogy for loss rising with frequency [T]." [Film it first. If the rope does not behave like this, cut it and go straight to the bars.]

**VO:** Here's what that does to a plain copper cable. Data travels in lanes, and a lane is one stream of data. At twenty-five gigabits a second per lane, the cable reaches five metres. At a hundred, two. At two hundred, where the newest gear runs, about one. That's shorter than the cabinet the chip sits in. Glass fibre doesn't have this problem. The light stays trapped inside the glass, and the glass barely notices how fast the light blinks.
**SCREEN:** Toy 1, the reach ruler. Dictionary card "Lane". Bars grow one at a time: 25G = 5 m [S: cable guide], 100G = 2 m [T: IEEE objective, cite the standard], 200G = 1.0 m [R: Cisco]. Cabinet outline labelled "42U rack: about 1.87 m of mounting height [CALC from the 44.45 mm rack unit; cite the rack standard]". The last bar stops about halfway. A thin white fibre line leaves the frame. Note: "Fibre guides light by reflection inside the glass [T]".

**VO:** One honest limit. Copper isn't dead. Add booster chips and a cable reaches a few metres, and inside a cabinet, copper is still where engineers start. But beyond that, the bit has to become light, close to the chip. The chip is silicon. So why not make the silicon glow?
**SCREEN:** Dashed bar: "Copper with booster chips: 2 to 3 m (ACC), 3 m and up (AEC) [R: Cisco]". Cisco slide line highlighted: in-rack links under 3 m start with copper [R]. Card, unnarrated: "These are optical links, which ship today. Optical computing is a different thing." Journey strip: "copper" lit. Tag: "Coherent sells: nothing here. Risk: copper lasts longer than expected."

### 2. Why can't silicon make the light? (2:07 to 3:44)

**VO:** First guess: silicon blocks light. It does the opposite. The light in these links is infrared, invisible to you, and silicon is transparent to it. Silicon is a very good pipe for this light.
**SCREEN:** A spectrum bar slides from visible into infrared; a beam passes straight through a grey silicon block. Caption: "Transparent at 1310 and 1550 nanometres [R]."

**VO:** The problem is making it. Two boards. Same marbles, same drop. One board is a crystal that glows, called gallium arsenide. The other is silicon. Watch the bulbs.
**SCREEN:** Toy 2, the two valleys, both boards side by side, labelled "gallium arsenide" and "silicon". Vertical axis "energy", sideways axis "momentum" from the first frame. The lower feature is drawn as an empty socket, not a hilltop. Hold one beat before release.

**VO:** In a chip, an electron sits in an upper valley. Below it is an empty spot it can fall into. When it falls, it gives up energy. In the glowing crystal, the empty spot is straight below. The electron drops, and the energy leaves as a particle of light. Nearly every time.
**SCREEN:** Board A: five slow marbles drop straight down, each flashing the bulb; then the run speeds up with a counter.

**VO:** In silicon, the empty spot is off to one side. Sideways, in this picture, means momentum: the electron has to change how it's moving, not just lose energy. A particle of light can carry the energy away, but it carries almost no sideways push. So the electron needs a knock from the crystal itself, a vibration, at exactly the right moment. Usually the knock comes too late. By then the energy has leaked away as heat.
**SCREEN:** Board B: a photon leaves vertically with a tiny sideways arrow labelled "almost no momentum [R]". A small hammer, "vibration of the crystal", swings at random. Most marbles roll into a tray marked "heat"; the bulb stays dark. Caption: "Not to scale. Light is emitted in nanoseconds in gallium arsenide, milliseconds in silicon [R]."

**VO:** So silicon can make light. It just can't do it efficiently. And this isn't a purity problem that next year's factory fixes. It's set by which atoms the crystal is made of. When you hear about lasers on silicon, that means a different crystal bonded onto silicon, or grown on top of it. Good pipe, bad lamp.
**SCREEN:** Four quick shots: counters frozen at "20" and "about 0"; a cleaner-looking silicon wafer with the same dark bulb; a coloured tile bonding onto a silicon chip, "a different crystal [R; lab exceptions such as germanium-tin exist, not yet efficient]"; full-screen card "GOOD PIPE. BAD LAMP."

**VO:** That's what NVIDIA's two billion dollars was for: the lamp. But a glow isn't a laser yet.
**SCREEN:** The release from the cold open flashes back for one second. Journey strip: "laser" lit.

### 3. From a glow to a laser, and why this crystal (3:44 to 5:32)

**VO:** In 1962, a physicist at General Electric, Robert Hall, had a good reason to think a laser made from a chip couldn't work. Those crystals turned about a hundredth of a percent of their power into light. Then a lab at MIT reported gallium arsenide turning nearly all of it into light. Hall did the sums on the train home. On a Sunday that September, a colleague pulsed a small chip of it, and its light output suddenly jumped. By Monday they had a laser.
**SCREEN:** Sketch style, two shots. A page headed "Why it can't work" with "0.01%" circled; a bench with a diode tagged "L-52", "Sunday 16 September 1962". Small print: "MIT Lincoln Lab, 9 July 1962: near 100% at liquid-nitrogen temperature. Gunther Fenner saw L-52's output jump; lasing was confirmed the next day with diode L-69." Source: SPIE, "Robert Hall and the diode laser" [R].

**VO:** Here's the trick. Put the glowing layer between two mirrors. One particle of light bounces back through, and as it passes an electron that's ready to fall, it triggers a second one: same color, same direction. Two become four, four become eight. One mirror leaks a little, and out comes a single clean beam.
**SCREEN:** A thin glowing bar with a mirror at each end. One photon bounces; each pass adds a copy; a counter doubles; a narrow beam exits. Card: "Laser = glowing crystal + two mirrors + copies." Citation on screen: SPIE piece (Hall's mirrors were the polished faces of the crystal) [R]; add a textbook reference for stimulated emission [T].

**VO:** So why isn't Coherent a gallium arsenide company? Because of the glass. The height of the drop sets the color. And glass fibre has two favorite colors, both infrared: one where the glass is clearest, and one where pulses of light smear the least. Gallium arsenide's color misses both.
**SCREEN:** The marble board with a height slider; raising the valley shifts the flash colour along a scale. Two green windows: "1550 nm: lowest loss" and "1310 nm: least pulse spreading" [T: cite]. Marker: "gallium arsenide: about 870 nm (850 nm in today's short-reach lasers) [R]".

**VO:** To hit them, you need a blend of four elements. And a blend like that only grows cleanly on a base whose atoms sit at the same spacing. In practice, that base is a wafer, a thin disc of crystal, made of indium phosphide. The laser is a few thin layers grown on top of it. Remember that: the wafer is the part that's hard to make big.
**SCREEN:** Four element tiles (indium, gallium, arsenic, phosphorus) merge into a layer. It is lowered onto a mismatched grid and cracks; onto a matching grid labelled "indium phosphide wafer" and sits clean [R: semiconlearn for the standard route]. Layers deposit one by one. Dictionary card "Wafer". Card: "Grown ON indium phosphide, not made from it." Small print: "'In practice': quantum-dot lasers on gallium arsenide can also reach 1310 nm [T]."

**VO:** Very short links are an exception: they use gallium arsenide lasers, which Coherent also sells. But every link we're following needs a speck of crystal that silicon chip factories don't make. Let's open one up and find it.
**SCREEN:** Side card: "Short multimode links: 850 nm gallium arsenide lasers (VCSELs). Coherent sells these too [R: call]."

### 4. Open the box (5:32 to 6:39)

**VO:** It sits in this. A transceiver, or module: a metal stick about the size of a USB stick, plugged into the front of a network switch, the box that routes data between chips. Electricity goes in one end. Light comes out the other.
**SCREEN:** Exploded isometric module, every part grey except one glowing speck. Size line: "about the size of a USB stick [R: NVIDIA blog]". Three cards only: laser, shutter (modulator), light sensor (photodiode).

**VO:** The laser doesn't blink. A tiny shutter in front of it does. And it's less a shutter than a dimmer with four brightness levels. Four levels can spell out two bits at once: zero-zero, zero-one, one-zero, one-one. So each blink carries two bits. That only works if the lamp is steady. If it flickers, the levels smear together. At the far end, a light sensor reads the level and turns it back into electricity.
**SCREEN:** Toy 3, the dimmer. A light switch (1 bit per blink) becomes a four-position dimmer, each position labelled 00, 01, 10, 11. Add flicker: the four bands blur [T; the 400 mW release quotes a noise spec]. A sensor catches the light; the dot arrives on the far GPU. Journey strip lights end to end.

**VO:** In the classic design, the laser and its shutter are one chip, grown on indium phosphide, one chip per lane. The newest modules run eight lanes at two hundred gigabits. The next run eight at four hundred. Same lanes, each twice as fast. So every generation needs a harder chip.
**SCREEN:** Close-up of one chip: lamp and shutter on one sliver, "EML". Card: "1.6T = 8 x 200G. 3.2T = 8 x 400G [CALC; lane speeds from Coherent's 17 Mar 2026 release and the Nov 2026 call, R]". Small print: "Other modules already split one steady laser across several lanes [T]."

**VO:** Coherent sells the whole module. It grows some of those laser chips itself and buys the rest.
**SCREEN:** Tag: "Coherent sells: the module, lasers, sensors. Risk: module assembly is price-competitive." [Do not show a module ranking: the Innolight and Eoptolink figures are UNVERIFIED.]

### 5. The twist: the next design needs fewer lasers (6:39 to 9:05)

**VO:** So. Copper runs out. Silicon can't make the light. Every link needs a speck of crystal that can. You'd think that settles it for whoever makes the specks. It doesn't.
**SCREEN:** Five one-second cuts: rope, valleys, mirrors, dimmer, speck. Hard stop to black on "It doesn't."

**VO:** Because the same physics says the next design needs fewer of them.
**SCREEN:** The eight glowing specks in the module; seven fade.

**VO:** Remember the one metre. There's a smaller version inside the switch: the stretch of circuit board between the main chip and the plug at the front. At these speeds, even that short run needs a power-hungry clean-up chip at each end. So the industry is moving the optics right next to the main chip. It's called co-packaged optics.
**SCREEN:** A ruler on an isometric switch board from chip to front panel, no number shown (the "5 to 10 cm" figure is UNVERIFIED). The clean-up chips (DSP) glow hot at each end. The optics slide next to the chip. Card: "Co-packaged optics (CPO)". Source: APNIC deep dive [R].

**VO:** But the laser doesn't move. Heat wears lasers out, and next to that chip is the hottest place in the box. So the laser stays at the front, where you can swap it. And its job changes. In the classic module, the shutter was part of the indium phosphide chip. Now the shutters are built in silicon. Good pipe. The crystal's only job is to be the lamp: one bright, steady torch, piped in and split between many shutters.
**SCREEN:** Four shots: heat map on the chip package; a hand swapping a laser module at the front panel [R: APNIC, Broadcom and NVIDIA both do this]; one torch splitting down fibres; silicon shutters lighting up with the "GOOD PIPE" card recalled.

**VO:** Count it. Classic module: eight lanes, eight laser chips. Now take one laser of four hundred milliwatts, a measure of its brightness. Call it four hundred coins. Split it in two, and again, and again. Eight piles of fifty. Take some off each pile for losses on the way. Is each pile still bright enough to read four levels at the far end? Start with a weaker laser, and it isn't.
**SCREEN:** Toy 4, the coin splitter. Step 1 labelled "Classic EML module: 8 lanes, 8 laser chips". Step 2: 400 coins, three splits, 8 piles of 50 [CALC]; a hand removes a few, "losses, illustrative"; a line "enough to read four levels (illustrative)". Step 3: 100 coins; every pile falls below the line. Fixed label: "1-to-8 is an illustration. NVIDIA's own claim: 4x fewer lasers [R]." Release highlighted: "above 400 mW at 55°C" [R].

**VO:** So brightness is the product. For Coherent, that cuts both ways. Fewer laser chips per link, and the module itself fades. In return, each laser is harder to make and, the company hopes, worth more. Whether the price rises faster than the count falls, nobody has disclosed.
**SCREEN:** A two-pan scale: "lasers per link: down" against "price per laser: ?".

**VO:** Coherent's four-hundred-milliwatt laser anchors a five-year agreement that management values at about twenty billion dollars, with a customer it won't name, starting in 2028. No minimum purchase has been disclosed. And the chief executive says he sees only one competitor at that brightness. That's his word.
**SCREEN:** Transcript line highlighted [R]. Receipt line: "About $99 a share of FUTURE SALES [CALC]. Management's estimate [MGMT]. Starts early 2028. Customer unnamed. No minimum purchase disclosed." Quote card, text only: Anderson, 4 Nov 2026, "we really only have one competitor there as far as we can see" [R transcript; MGMT; said in answer to a question on Chinese laser suppliers].

**VO:** And not everyone is going this way. Simpler plug-in modules that drop the clean-up chip already save thirty to fifty percent of the power. Andy Bechtolsheim, of the switch maker Arista, described the industry as, quote, "Nvidia on one side and everyone else on the other."
**SCREEN:** Card: "Linear pluggables: 30 to 50% less power than standard pluggables [R: APNIC]". Quote card: Bechtolsheim (Arista), OFC, March 2026, as reported by LightCounting [R]. Small card, unnarrated: "COBO, an earlier on-board optics effort, 'ultimately failed'; the same note calls it ahead of its time [R]." Tag: "Coherent sells: the 400 mW laser, PhotonLink. Risk: adoption stays with one buyer."

**VO:** So who can make the most bright lasers, cheaply?
**SCREEN:** The 400-coin stack sits on a wafer. Cut.

### 6. Why you can't just make more (9:05 to 11:42)

**VO:** Silicon wafers are twelve inches across. Most indium phosphide wafers are still three or four. The crystal has to be grown inside a pressure vessel, under a gentle, tightly controlled temperature gradient. Get it slightly wrong and part of it grows in the wrong orientation, a defect called a twin. The wider the crystal, the more defects. And moving to bigger wafers takes a huge investment that only the AI boom has justified.
**SCREEN:** Wafers to scale: 300 mm silicon [T] beside 76 and 100 mm indium phosphide [R: NVIDIA blog, "stuck on 3- and 4-inch"]. Animated crystal pull in a vessel; a band visibly flips colour at the twin. Labels: "high pressure; gradient of 5 to 20 °C per cm; twinning; more defects at larger diameter" [R: Sumitomo Electric paper; R: 2025 paper still treating 4-inch growth as research]. Line: "6-inch 'demands a massive investment ... now justified by the AI boom' [R: optics.org]".

**VO:** Coherent now runs six-inch wafers through its factories. One is in Sherman, Texas, where in June 2026 NVIDIA's chief executive signed a steel beam.
**SCREEN:** Isometric factory, one plate: "Formerly a Texas Instruments silicon wafer fab [R: optics.org]". A hand signing a beam, "June 2026 [R: optics.org article of 17 June; NVIDIA's blog of 16 June says ground was broken 'today' and does not mention the beam]". Correction card: "Coherent claims the first 6-inch indium phosphide FABS [MGMT]. 6-inch WAFERS were published by Sumitomo Electric in 2016 [R]."

**AUDIO (real call audio, Anderson, 4 Feb 2026):** "A six-inch wafer compared to a three-inch wafer will produce more than four times as many chips at less than half the cost."
**SCREEN:** Clip over the two paper wafers lying on a table. [MGMT] badge: "Company claim. Not independently checked."

**VO:** More than four times? A six-inch circle has three point nine times the area. But count whole chips on paper wafers, and the big one wins by more, about four and a half times here, because the wasted edge is a smaller share of a bigger circle.
**SCREEN:** Toy 5, part 1. Two paper circles at real size, same printed grid, edge ring shaded. Timelapse count with a running counter: 88 and 392 on my trial grid [CALC, illustrative; the fact-checker's recount gave 82 to 89 and 392 to 406 depending on grid offset; narrate whatever the real prop gives]. Card: "150² / 76.2² = 3.9 [CALC]".

**VO:** Now the catch. That only holds at yield, the share of chips that work. Scatter the same flaws on both, and the big wafer still wins. Double the flaws on the big one, and the advantage shrinks or vanishes. Coherent says its six-inch yields already beat its three-inch lines. Nobody outside has checked.
**SCREEN:** Dictionary card "Yield". Red dots at equal density on both, dead squares crossed out, recount. Then double the dots on the large wafer, recount. [MGMT] badge: "Yield comparison: management, 4 Nov 2026."

**VO:** Second catch, and this one's on the record. A laser Coherent grows should cost less than one it buys. So what matters for profit is the share it makes itself. It doubled its own output in a year. It also shipped far more modules. Double what you make, double what you ship, and the share hasn't moved.
**SCREEN:** Toy 5, part 2, the two bins: "lasers we make" and "lasers we buy" feed a row of modules, with a ratio bar. Double the "make" bin; the row doubles; the bar does not move. "Schematic: the real split is not disclosed." Release line: internal output doubled year on year, one quarter early [R; MGMT, no units].

**AUDIO (real call audio, Anderson, 4 Nov 2026):** "We haven't broken out the split, but I can tell you the split hasn't changed much in a year."
**SCREEN:** Clip over the unmoving ratio bar.

**VO:** Notice what that means. It sells none of its lasers to outsiders, and it says it can't yet make enough for its own modules. So today, the shortage is a cost to Coherent, not a profit.
**SCREEN:** Quote card, Anderson, 4 Nov 2026: "today, all of our indium phosphide gets used in our own products. And we don't even produce enough today ... to meet all the demand of our own products." [R: transcript passage quoted by the bear reviewer; check the elided words.] An arrow of coins leaves the "buy" bin toward an outside supplier.

**VO:** Meanwhile, every maker is expanding at once. An analyst put that to management in November.
**SCREEN:** Three factories growing side by side: Coherent ("more than double again by end of 2027" [MGMT]), Lumentum ("output quadrupled, new fab planned" [R: Reuters reprint]), Chinese substrate makers [R: Reuters reprint]. No date for Lumentum's 6-inch fab (UNVERIFIED).

**AUDIO (real call audio, Ananda Baruah, Loop Capital, 4 Nov 2026):** "there's also been a conversation just in the financial community about at an industry level excess InP EML capacity at some point in calendar '28."
**AUDIO (real call audio, Anderson, 4 Nov 2026):** "I don't see an oversupply risk through calendar '28."
**SCREEN:** Both clips over the three factories. Caption: "InP EML = the laser-and-shutter chips from section 4."

**VO:** Maybe. But booked out is what every supplier says in a shortage. Customers who can't get parts order from everyone. No filing shows how much of the backlog is that. That's my inference, not a filing.
**SCREEN:** Card: "Inference, not evidence: no source documents double ordering in optics today [UNVERIFIED]". Beside it: "'Calendar '27 is basically booked out' [MGMT]. Backlog in dollars: never given."

**VO:** So the cheap lasers haven't reached the profit. Back to the receipt.
**SCREEN:** The receipt slides to centre. The red line pulses.

### 7. If the part is scarce, where's the money? (11:42 to 13:28)

**VO:** Remember the two billion dollars? At the same time, NVIDIA put the same amount into a rival laser maker, Lumentum. Both deals are non-exclusive. One reading: a buyer who funds two suppliers to build capacity isn't planning to pay scarcity prices.
**SCREEN:** The cold-open release; pull back; a second near-identical release slides in beside it. "NVIDIA backs Lumentum and Coherent, $2B each [S: optics.org, 3 Mar 2026; open Lumentum's own release for the date]". Highlight "nonexclusive" and "capacity rights" [R]. Line: "NVIDIA bought about 7.8M Coherent shares at $256.80 [R]". The last sentence is captioned "Interpretation".

**VO:** Now margin. Of every dollar Coherent takes in, about forty and a half cents is left after the cost of making the product. A year ago it was just under thirty-nine. Lumentum keeps about fifty-three. Lumentum mostly sells the parts. Coherent mostly sells the finished module, at a market price.
**SCREEN:** Dictionary card "Gross margin". Bars: 38.7% (Sep 2025 quarter), 39.0, 39.6, 40.2, 40.6% (Sep 2026), all adjusted (non-GAAP) [R]; dotted line at 45%. Beside it: "Lumentum, Sep 2026 quarter: 53.2% on the same basis [R: Lumentum release]. Official GAAP: Lumentum 51.0%, Coherent 39.1%." "Lumentum: components 59.7% of revenue [R]".

**VO:** And the cash. A wafer started today becomes a shipped module about six months later. Think of a pipe that long. Put in the same amount every month, and what goes in matches what comes out. But raise what goes in every quarter, and the pipe swells. You pay for all of it now. You get paid later.
**SCREEN:** Toy 6, the six-month pipe. Pipe marked "about 6 months [R: Anderson, 4 Feb 2026 call]". Steady input: in equals out. Rising input: the pipe bulges. Gauge, each point dated: Jun 2025 $1.44B, Mar 2026 $2.13B, Jun 2026 $2.58B, Sep 2026 $3.34B [R]. Second gauge: "Stock on hand: about 213 days of cost of sales, up from 187 a quarter earlier [CALC]. 60% is work in progress [R: 10-Q]."

**VO:** So where did four dollars thirty a share go? Three numbers, nearly identical. About three-quarters of a billion dollars more stock in the pipe. About three-quarters of a billion into factories. And about three-quarters of a billion of new bank loans, taken by its overseas subsidiaries.
**SCREEN:** Three equal bars: "Inventory +$760M", "Factory spending $776M ($104M a year earlier)", "New credit drawn $773M" [R]. Small print: "Unsecured facilities at foreign subsidiaries, for working capital, maturing 2029 [R: 10-Q]. The same quarter it sold $625M of short-term investments [R]. That the loans 'covered the gap' is not stated in the filing."

**VO:** Cash from running the business was minus ninety-three million. And that was flattered. Suppliers were left waiting on four hundred and thirty million more. Customers paid two hundred and sixty-nine million in advance. Take those out and it's closer to minus eight hundred.
**SCREEN:** Cash-flow lines highlighted [R: 10-Q]: operating cash flow -$92.7M; accounts payable +$429.8M; contract liabilities +$269.3M; "without those two: about -$792M [CALC]". "Factory bills not yet paid: $527.7M (a year ago $71.6M) [R]".

**VO:** One quarter can be timing. So take the whole of last fiscal year. Profit on the company's own adjusted measure, which leaves out costs like stock pay: about one point one billion. Cash from the business: eighty million. And in November, the board authorised up to two billion dollars of share buybacks.
**SCREEN:** Two lines: "FY2026 adjusted net income $1,097M" and "FY2026 operating cash flow $79.5M" [R]. Receipt, four lines: "-$4.30 a share last quarter [CALC]"; "Usable cash $8.68 a share; $2.89 more is locked in a subsidiary [CALC on R: 10-Q]"; "Long-term debt $19.71 a share [CALC]"; "Buyback authorised 18 Nov 2026: up to $2.0B, no expiry [S: confirm on the 8-K]". Small print: "Diluted shares 190.7M to 202.0M in a year, about +6%, mostly the shares sold to NVIDIA [R, CALC]."

### 8. 2001: the products worked, the forecast didn't (13:28 to 14:40)

**VO:** There's a precedent for this. July 2001. JDS Uniphase, a supplier of optical parts for the internet boom, reports its year. Sales: three point two billion dollars. Loss: fifty point six billion.
**SCREEN:** Date card "26 July 2001". A small green bar, $3.2B. A red bar drops; the camera pulls back three times to fit $50.6B [R: Light Reading]. [JDSU's product description is T; cite before it goes on screen.]

**VO:** Most of that was the price it had paid for other companies at the peak. Coherent carries about seven billion of acquisition value on its books too, plus three billion of stock in the pipe. But the lesson of 2001 is different. The products worked. The forecast was wrong. And the equipment makers had been lending their customers the money to buy.
**SCREEN:** The red bar splits: "$44.8B: write-downs of goodwill and other assets [R: Washington Post]". Coherent's balance sheet: "goodwill $4.45B + intangibles $2.82B = 64% of shareholders' equity [R, CALC]; inventory $3.34B". Then Toy 7, the money loop, 2001 run: parts maker, equipment maker, network builder. The EQUIPMENT maker slides coins to the network builder as a loan; they return as an order; "revenue" lights; no coin entered from outside. Source: Starr, "The Great Telecom Implosion" [R].

**VO:** In 2026, the arrow points the other way. Customers pay Coherent in advance, and its filing shows how much: three hundred and thirty-three million dollars in total. Against factory spending of seven hundred and seventy-six million in a single quarter. Real, but small.
**SCREEN:** The loop reverses: coins move from customer to supplier first, labelled "paid in advance: $333M at 30 Sep 2026, up from $63M in June [R: 10-Q, contract liabilities]". Beside it the $776M capex bar. Text card, Anderson, 4 Nov 2026: "we use that upfront payment to help fund the CapEx" [R; MGMT]. "Backlog in dollars: not given."

**VO:** And where the customers get their money is the part physics can't see. NVIDIA is Coherent's shareholder, its customer, and a funder of its rival. AI-related borrowing has topped five hundred billion dollars this year. An analyst raised it in November.
**SCREEN:** An outer ring appears around the loop: "who funds the buyers?". NVIDIA drawn twice, as shareholder and customer, with a line to Lumentum. "AI-related debt issuance above $500B so far in 2026; $279B from the largest cloud companies [R via reprint of Reuters, 1 to 2 Dec 2026]". Filing lines: "two customers each above 10% of FY2026 revenue [R: 10-K]". Dated card, unnarrated: "4 Dec 2026: the stock fell 9.5% on a reported revenue shortfall at OpenAI [S; the original report was not opened]."

**AUDIO (real call audio, Karl Ackerman, BNP Paribas, 4 Nov 2026):** "there is investor concern about the financing and permitting of data centers here in the United States."
**SCREEN:** Clip over the outer ring.

### 9. What did you pay for it? (14:40 to 15:15)

**VO:** So is it cheap? In June, buyers paid eighty-eight dollars for each dollar of the past year's adjusted profit. In early November, twenty-six. On the fourth of December, about thirty-seven. NVIDIA, for the record, paid more per share in March than the stock costs today. The profit didn't swing like that. The mood did. A lower price doesn't make the thesis right. It changes how much has to go right.
**SCREEN:** One price line, Dec 2025 to Dec 2026 [broker data]. Tags: "2 Jun: about $88 per $1", "5 Nov: about $26", "4 Dec ($244.30): about $37" [CALC]. Small print: "On official GAAP earnings: about 51, and that quarter's GAAP profit included a tax benefit [R: 10-Q; CALC]. Adjusted profit leaves out $73.2M of stock pay in the quarter [R]." Marker: "NVIDIA's price, March: $256.80". Editor: recompute everything on publish day.

**VO (owner to record, not counted):** "My position: ____, and here is what I will do on each date."
**SCREEN:** PLACEHOLDER. The channel owner supplies the true holding or the slot is cut. Nothing has been invented.

**VO:** Here's my read. The physics is solid. The scarcity is real, and probably temporary. And the business hasn't yet shown it can turn either into cash.
**SCREEN:** Three lines appear as spoken, over the chain: crystal, scarcity, cash. Caption: "Opinion."

### 10. What has to be true, and what would prove this wrong (15:15 to 16:52)

**VO:** So what has to be true? For the technology: links keep getting faster, so light keeps moving closer to the chip. Management says that happens whatever data-center demand does. And buyers beyond NVIDIA have to adopt the shared-laser design.
**SCREEN:** Toy 1 and Toy 4 side by side. Text card, Anderson, 4 Nov 2026: "we have to switch to optics over time" [R; MGMT]. "Engagements claimed: more than 10 CPO, more than 10 NPO [MGMT]".

**VO:** For a shareholder, four tests, each with a date.
**SCREEN:** The receipt turns over. Four blank dated lines.

**VO:** One, the cash. In early February 2027, Coherent reports its December quarter. Cash from the business should be positive without leaning on unpaid bills or customer advances. And the pipe should stop lengthening: it holds about seven months of stock now.
**SCREEN:** Line 1: "Early Feb 2027 (date not announced). Pass: operating cash flow above zero AFTER subtracting the change in payables and in contract liabilities (last: about -$792M). Inventory days below 213. Unpaid factory bills not rising (last $528M). Also: revenue vs $2.55B to $2.75B; buyback spending." Toy 6 frozen: "Does the level rise without the hose?"

**VO:** Two, the margin. The target is forty-five percent by the end of 2028. That needs half a point of gain every quarter. The last gain was about four tenths. On a straight line, that means forty-two by June and forty-three by next December. And every new factory starts depreciating whether or not it's full.
**SCREEN:** Line 2: "Adjusted gross margin. Needed: about 49 basis points a quarter for nine quarters. Steps so far: +60, +60, +37 [R, CALC]. Checkpoints: about 42.0% in the June 2027 quarter, 43.0% in the December 2027 quarter [CALC, straight line]. Target itself is reported in early 2029." Text card, Sherri Luther, CFO, 4 Nov 2026: "We now expect to achieve our first quarter with gross margin above 45% before the end of calendar 2028." [R] "Factory spending $775.5M vs depreciation $77.7M in the quarter [R: 10-Q]".

**VO:** Three, the share. Management says, with a number, that the share of lasers it makes itself has risen.
**SCREEN:** Line 3: "A disclosed rise in the in-house laser share. Supply-side dates, not bull signals on their own: Zurich 6-inch in H1 2027; output more than doubles again by end of 2027; first $3B quarter by June 2027 [MGMT]." The two bins; the ratio bar finally moves.

**VO:** Four, the buyers. Its co-packaged product line, PhotonLink, is promised to pass a hundred million dollars in the March quarter. Better proof would be a second named customer, or the big agreement's terms in a filing.
**SCREEN:** Line 4: "PhotonLink above $100M in the March 2027 quarter (reported about early May); above $250M a quarter before end of 2027 [MGMT]. These do not show the number of buyers. Stronger: a second named customer; the roughly $20B agreement's terms filed." Small card: "Kept so far, where checkable: crystal output doubled a quarter early; September-quarter guidance met; margin target raised (early, at 40.6%) [R]."

**VO:** And three ways this breaks. The pipe: sales hit the forecast twice more while cash stays negative and stock keeps piling up. The buyer: the bright laser stays a one-customer product, the big agreement slips, or the cloud giants start cutting their spending plans. The crystal: output doubles again and the margin doesn't move, because everyone else's doubled too. Or a different light source gets good enough.
**SCREEN:** Three toys, each playing its bad ending. Pipe: input rising, output flat. Coin splitter: one buyer, the "$20B" line shrinking; beside it "two straight quarters of lower spending guidance from the largest cloud buyers; customer advances falling; an order push-out at any optical peer". Two bins: bar stuck, margin at 41, a rival's 6-inch paper wafer sliding in. Side notes: "Coherent is 'mainly supplied by AXT', which makes most substrates in China under export licences; a 6-inch wafer rose 250% to $5,000 [R: Reuters]. Coherent says it has more than five substrate suppliers and 2027 supply secured [MGMT]." "Marvell agreed on 2 Nov 2026 to buy Lumentum, implied value $115B per Marvell [R]." "Micro-LED or VCSEL substitution: seen in other videos' titles only [UNVERIFIED]."

### 11. Ending (16:52 to 17:29)

**VO:** Here's the bigger idea, and it works on any company selling the tools for a boom. A bottleneck in physics is not a bottleneck in profit. Find the thing the dominant material can't do. Then follow it down the accounts, line by line, until it shows up as cash, or doesn't.
**SCREEN:** The chain draws itself left to right: crystal property, hard to manufacture, scarcity, price and margin, cash. The last two links are dotted.

**VO:** Back to that bit. It will cross its one metre as light next year too, whatever the stock does. Silicon isn't going to learn to glow. What can change is the red line. A signature on a steel beam is a promise. The cash-flow statement in February is the receipt.
**SCREEN:** The opening shot again: the dot reaches the one-metre mark, turns white at the glowing speck, and arrives. The journey strip runs backwards: a dollar sets off from the far end and stops inside the six-month pipe. The signed beam, then the receipt with line 1 blank: "Feb 2027". Cut straight to the end screen (pointer to the earlier earnings-call video; sources link). No narrated disclaimer.

---

## SOURCES

"Release Q1" = https://ir.coherent.com/news-releases/news-release-details/coherent-corp-reports-first-quarter-fiscal-2027-results . "Call Q1" = https://www.tradingkey.com/news/transcripts/262279490- . "Call Feb" = https://www.fool.com/earnings/call-transcripts/2026/02/04/coherent-cohr-q2-2026-earnings-call-transcript/ . "10-Q" = https://www.sec.gov/Archives/edgar/data/820318/000082031826000023/iivi-20260930.htm . "10-K" = https://www.sec.gov/Archives/edgar/data/820318/000082031826000020/iivi-20260630.htm . "Cisco" = https://www.ciscolive.com/c/dam/r/ciscolive/global-event/docs/2026/pdf/BRKOPT-2699.pdf . "NVIDIA blog" = https://blogs.nvidia.com/blog/coherent-texas-ai-optical/ .

| # | Claim or quote in the script | Tag | Source |
|---|---|---|---|
| 1 | NVIDIA $2B in Coherent, 2 Mar 2026; about 7.8M shares at $256.80; nonexclusive; purchase commitment and capacity rights | R | https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-and-Coherent-Announce-Strategic-Partnership-to-Develop-Optics-Technology-to-Scale-Next-Generation-Data-Center-Architecture/default.aspx ; 10-Q |
| 2 | Same $2B into Lumentum, reported together | S | https://optics.org/news/nvidia-backs-lumentum-and-coherent-with-4bn-cash-investment (Lumentum's own release not opened) |
| 3 | Passive copper: 1.0 m at 200G per lane; in-rack under 3 m starts with copper; ACC 2 to 3 m, AEC 3 m and up | R | Cisco |
| 4 | Passive copper 5 m at 25G | S | https://sanoc.com.tw/2026/11/11/dac-cable-selection-guide-passive-vs-active-length-and-wire-gauge/ |
| 5 | Passive copper 2 m at 100G; rack about 1.87 m; signal speed in copper; rope analogy; fibre guiding; fibre's two wavelength windows and why; 300 mm silicon wafers; stimulated emission; what a twin is; shared lasers in today's silicon-photonics modules; quantum-dot lasers at 1310 nm; "switch maker Arista"; JDSU as an optical parts supplier | T | No source read. Cite the IEEE 802.3 objectives, the rack standard and a photonics textbook, or cut |
| 6 | Silicon vs gallium arsenide emission (about 60,000x on this page); ms vs ns; photon carries almost no momentum; vibration needed; silicon transparent at 1310 and 1550 nm; gallium arsenide about 870 nm, 850 nm VCSELs; four-element blends grown on indium phosphide, matched atom spacing; lasers on silicon are bonded or grown III-V | R (secondary-quality page) | https://semiconlearn.com/photonics/direct-vs-indirect-band-gap/ |
| 7 | Robert Hall, 0.01%, 9 July 1962 Lincoln Lab result, train, Fenner and diode L-52 on Sunday 16 Sep 1962, lasing confirmed Monday with L-69; mirror cavity from polished faces | R | https://spie.org/news/photonics-focus/janfeb-2020/robert-hall-and-the-diode-laser |
| 8 | Module "about the size of a USB stick"; most indium phosphide production on 3- and 4-inch wafers | R | NVIDIA blog |
| 9 | 200G lanes for 1.6T, 400G per lane for 3.2T; 3.2T demonstrated; VCSEL links | R | https://ir.coherent.com/news-releases/news-release-details/coherent-demonstrates-inp-technology-innovation-broad-range (17 Mar 2026) ; Call Q1 |
| 10 | Clean-up chip (DSP) removed by co-packaged optics; laser kept outside the package in a swappable module; linear pluggables save 30 to 50% | R | https://blog.apnic.net/2025/05/07/co-packaged-optics-a-deep-dive/ |
| 11 | NVIDIA "4x fewer lasers" | R | https://nvidianews.nvidia.com/news/nvidia-spectrum-x-co-packaged-optics-networking-switches-ai-factories |
| 12 | 400 mW laser, above 400 mW at 55°C, 1311 nm | R | https://ir.coherent.com/news-releases/news-release-details/coherent-samples-low-noise-400-mw-cw-lasers-co-packaged-optics |
| 13 | About $20B over five years, unnamed customer, from early 2028, anchored on the 400 mW laser; PhotonLink above $100M (March 2027 quarter) and above $250M a quarter before end of 2027; engagements; 6-inch yields above 3-inch; output doubled, to more than double again by end of 2027; Zurich H1 2027; $3B quarter by end of FY27; 45% target; more than five substrate suppliers; "booked out"; optics "regardless of the datacenter demand" | R, all MGMT | Release Q1; Call Q1 |
| 14 | No minimum purchase disclosed; agreement not found in the 10-Q | R (keyword search only) | 10-Q |
| 15 | Bechtolsheim quote; COBO "ultimately failed", "ahead of its time" | R | https://www.lightcounting.com/research-note/march-2026-ofc-bringing-order-to-ais-scaling-challenges-442 |
| 16 | Indium phosphide growth: pressure vessel, 5 to 20 °C/cm gradient, twinning, defects rise with diameter; Sumitomo 6-inch wafers, 2016; 4-inch still research in 2025 | R | https://csmantech.org/wp-content/acfrcwduploads/field_5e8cddf5ddd10/post_4877/05b.1.pdf ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12223903/ |
| 17 | Sherman formerly a Texas Instruments silicon wafer fab; beam signing; 6-inch needs "massive investment ... justified by the AI boom"; Coherent's first-6-inch-fab claim repeated | R | https://optics.org/news/coherent-gets-50m-support-for-sherman-inp-fab-expansion ; NVIDIA blog (16 Jun 2026, no beam) |
| 18 | 3.9x area; 88 vs 392 squares; 8 piles of 50 | CALC, illustrative | Recount on the real prop |
| 19 | All Coherent indium phosphide used internally, not enough for own demand | R (passage via bear review) | Call Q1 |
| 20 | Lumentum output quadrupled and new fab; Chinese substrate expansion; AXT as main supplier, made in China; 6-inch wafer +250% to $5,000 | R (reprint) | https://www.reuters.com/world/china/chinas-control-over-indium-phosphide-exports-threatens-ai-data-centre-rollout-2026-06-11/ ; https://www.miningweekly.com/article/chinas-control-over-indium-phosphide-exports-threatens-ai-data-centre-rollout-2026-06-11 |
| 21 | Gross margin 38.7, 39.0, 39.6, 40.2, 40.6% adjusted; GAAP 39.1%; EPS $2.09 and $1.90; capex $775.5M vs $103.9M; operating cash flow -$92.7M; inventory series; $773.4M credit drawn; $625M investments sold; debt; 190.7M and 202.0M diluted shares; guide | R | Release Q1 and the Q4, Q3, Q2 FY26 releases on ir.coherent.com |
| 22 | Payables +$429.8M; contract liabilities $333M (from $63M), +$269.3M; unpaid capex $527.7M; foreign-subsidiary facilities; restricted cash $583M; depreciation $77.7M; stock pay $73.2M; tax benefit; goodwill $4.45B, intangibles $2.82B; work in progress share | R (bear reviewer, keyword read) | 10-Q |
| 23 | -$4.30, $99, $8.68, $2.89, $19.71 a share; about -$792M; 213 vs 187 days; 64% of equity; 49 bp needed; checkpoints 42.0 and 43.0; +6% shares | CALC | Arithmetic on #21 and #22 |
| 24 | FY2026 adjusted net income $1,097M; operating cash flow $79.5M | R | https://ir.coherent.com/news-releases/news-release-details/coherent-corp-reports-fourth-quarter-and-full-year-fiscal-2026 |
| 25 | Buyback up to $2.0B authorised 18 Nov 2026 | S | https://mlq.ai/news/coherent-authorizes-a-2-billion-share-buyback/ (confirm on the 8-K) |
| 26 | Lumentum 53.2% non-GAAP, 51.0% GAAP; components 59.7% | R | https://investor.lumentum.com/financial-news-releases/news-details/2026/Lumentum-Announces-First-Quarter-of-Fiscal-Year-2027-Financial-Results/default.aspx |
| 27 | Six months wafer to module | R | Call Feb |
| 28 | JDSU $50.6B loss on $3.2B sales, 26 Jul 2001 | R | https://www.lightreading.com/business-management/sizing-up-jdsu-s-massive-loss |
| 29 | $44.78B write-downs | R | https://www.washingtonpost.com/archive/business/2001/07/27/write-downs-give-jds-506-billion-loss-record-for-a-us-firm/6b2cbb8c-d731-4984-b8b0-5ad1d886eea9/ |
| 30 | Equipment makers financed customers in 2001 | R | https://www.princeton.edu/~starr/articles/articles02/Starr-TelecomImplosion-9-02.htm |
| 31 | AI-related debt above $500B in 2026; $279B from hyperscalers | R (reprint) | https://freedom959.net/2026/12/01/analysis-ai-debt-selloff-exposes-growing-divide-in-financing-its-growth/ |
| 32 | Two customers above 10% of FY26 revenue | R (keyword read) | 10-K |
| 33 | Price $244.30 on 4 Dec 2026 (-9.5%); multiples 88, 26, 37, 51; day-after moves | Broker data (re-pulled this pass); CALC | Recompute on publish day |
| 34 | 4 Dec fall linked to an OpenAI revenue report | S | https://www.tikr.com/blog/coherent-sinks-7-astera-labs-down-7-as-openai-revenue-shortfall-report-hits-ai-optics |
| 35 | Marvell to buy Lumentum, 2 Nov 2026, implied value $115B | R | Marvell release on investor.marvell.com ; https://www.reuters.com/legal/transactional/marvell-buy-lumentum-115-billion-deal-ai-data-center-bet-2026-11-02/ |
| A1 | Anderson, 4 Nov 2026: "Most of the gross margin benefit of our indium phosphide expansion is still ahead of us." | R | Call Q1 |
| A2 | Anderson, 4 Feb 2026: "A six-inch wafer compared to a three-inch wafer will produce more than four times as many chips at less than half the cost." | R | Call Feb |
| A3 | Anderson, 4 Nov 2026: "We haven't broken out the split, but I can tell you the split hasn't changed much in a year." | R | Call Q1 |
| A4 | Baruah (Loop Capital), 4 Nov 2026: "there's also been a conversation just in the financial community about at an industry level excess InP EML capacity at some point in calendar '28." | R (bear reviewer) | Call Q1 |
| A5 | Anderson, 4 Nov 2026: "I don't see an oversupply risk through calendar '28." | R (bear reviewer) | Call Q1 |
| A6 | Ackerman (BNP Paribas), 4 Nov 2026: "there is investor concern about the financing and permitting of data centers here in the United States." | R | Call Q1 |
| Text-only quotes | Anderson "one competitor"; Anderson "upfront payment to help fund the CapEx"; Anderson "we have to switch to optics over time"; Luther on 45% | R | Call Q1 |

All clips are transcript text. Match each to the recording before cutting.

## TOY-MODEL ANIMATIONS TO BUILD

**Toy 1. The reach ruler (cold open, sections 1, 10, 11).** An isometric cabinet outline with a vertical ruler and a chip at the bottom. Bars grow one at a time: 25G / 5 m, 100G / 2 m, 200G / 1.0 m. The last stops about halfway and the upper half of the cabinet dims. Then a dashed bar for boosted copper (2 to 3 m, 3 m and up) and a thin white fibre line leaving the frame. Preceded by the filmed rope cutaway, kept only if it works on camera.

**Toy 2. The two valleys (sections 2 and 3).** Two boards side by side, run as a race after a one-beat pause. Each has an upper valley above an empty socket; axes "energy" and "momentum". Board A (gallium arsenide): socket directly below; marbles drop, each flashes a bulb. Board B (silicon): socket shifted sideways; the departing photon is drawn with a near-zero sideways arrow; marbles drop only when a random hammer ("vibration") hits in time; most roll to "heat". Five slow marbles, then fast with counters. Extensions: a beam passing through a silicon block with a spectrum bar; a height slider that changes flash colour against a scale with two green windows; four element tiles merging into a layer that cracks on a mismatched grid and sits clean on the "indium phosphide wafer" grid. A separate figure adds two mirrors and copy-doubling.

**Toy 3. The dimmer (section 4).** A light switch: "1 bit per blink". Swap for a dimmer with four positions labelled 00, 01, 10, 11: "2 bits per blink". Add flicker; the four bands smear and the reader makes errors. Ends with a sensor catching the light.

**Toy 4. The coin splitter (sections 5 and 10).** Step 1: "Classic EML module: 8 lanes, 8 laser chips". Step 2: 400 coins on a branching track; three splits give eight piles of 50; a hand removes a few ("losses, illustrative"); a line "enough to read four levels (illustrative)". Step 3: 100 coins; all piles below the line. Fixed caption: 1-to-8 is an illustration, NVIDIA's stated figure is 4x fewer. Then a two-pan scale: "lasers per link: down" against "price per laser: ?". Bad ending for section 10: a single buyer at the end of the track and a shrinking "$20B" label.

**Toy 5. The paper wafers and the two bins (sections 6 and 10).** Part 1: two paper circles at real size (76 and 150 mm), same printed grid, shaded edge ring. Timelapse count with a running counter. Stamp red dots at equal density, cross out, recount; double the dots on the large one, recount. Part 2: bins "lasers we make" and "lasers we buy" feed a row of modules with a ratio bar. Doubling "make" doubles the row and leaves the bar still; coins flow out of the "buy" bin to an outside supplier. Proportions marked schematic. Then three factories growing at once. Bad ending: bar stuck, margin gauge at 41, a rival's 6-inch wafer sliding in. Good ending (test 3): the bar moves.

**Toy 6. The six-month pipe (sections 7 and 10).** Cash tokens enter left, travel through a pipe marked "about 6 months", exit as sales. Gauges: inventory in dollars (four dated points) and in days (187, then 213). Steady input: in equals out. Rising input: the pipe bulges. Three equal bars rise beside it ($760M, $776M, $773M). Two small side valves hold the level up: "suppliers waiting: +$430M" and "customers paying early: +$269M"; close them and the cash tank drops to about -$792M. Freeze frame for section 10: "Does the level rise without the hose?" Bad ending: input rising, output flat.

**Toy 7. The money loop (section 8).** Three figures in a ring. 2001 run: the equipment maker lends coins to the network builder, they come back as an order, "revenue" lights, no coin entered from outside. 2026 run: coins move from customer to Coherent first, labelled $333M, beside a $776M bar. An outer ring, "who funds the buyers?", with NVIDIA drawn as both shareholder and customer and a line to Lumentum. Preceded by the red-bar shot: $3.2B, then $50.6B forcing three camera pull-backs.

**Supporting figures:** journey strip; receipt (data-driven from one table so it can be refreshed); exploded module; switch-board ruler shot with no number; crystal-growth vessel with a visible twin; Sherman factory with one plate and the beam; second-press-release reveal.

---

## CHANGES MADE AFTER REVIEW

**Fact fixes**
- Lumentum margin now on the same basis: 53.2% against 40.6% (GAAP pair on screen).
- "Share count up thirty percent" removed; replaced on screen by about +6% diluted, mostly NVIDIA's shares.
- Added the $2B buyback authorisation (section 7 and test 1).
- "Only grows on indium phosphide" became "in practice", with the short-reach gallium arsenide exception narrated.
- "Each lane gets its own laser" scoped to the classic EML design; coin-splitter step 1 relabelled.
- Margin history corrected to 38.7 to 40.6 in a year; six-month lag cited to the Feb call; beam date shown as June 2026 with both source dates; lane card re-sourced; crystal-growth narration corrected to a gradient.
- Receipt cash line now $8.68 usable and $2.89 restricted; "borrowed to cover the gap" replaced by what the filing says.
- Engineering wording: "set by which atoms", "nearly every time", Hall scene credits Fenner and Monday's confirmation, gallium arsenide at about 870 nm, COBO reduced to an accurate card.
- "Sixty thousand" is spoken as "tens of thousands"; the figure stays on screen with its source and a note that a primary citation is needed.
- "Prepayments never disclosed" corrected: $333M of advances from the 10-Q is now narrated.
- Cut or relabelled as unsupported: consensus EPS, Lumentum 6-inch date, module ranking, 5 to 10 cm trace, "pack of gum" (now "USB stick"), "market was tiny" (now the optics.org wording), "signature of 2001", the SayDo score.
- Price confirmed at $244.30 from broker daily bars.

**Explain-back fixes**
- Coherent is named in the first sentence. Lumentum, Arista, lane, wafer, yield, switch, milliwatts and PhotonLink are each explained aloud at first use.
- New spoken explanations: why light cannot move the electron sideways; why fibre has two colours; why the blend needs a matched base; why four levels are two bits; why each generation needs a harder chip.
- The Hall story moved after the valley toy and shortened.
- Charge sheet, stamps and all narration that leaned on screen-only devices removed.
- Section 5 states the net effect on Coherent in plain words; section 6 says why the in-house share matters before showing it.
- A one-sentence verdict precedes the tests. Falsifiers grouped into three.
- A technology-side "what has to be true" was added to section 10.

**Bear objections answered or conceded**
- Cash flow flattered by payables and advances (narrated, with -$792M).
- Inventory at about seven months; subsidiary bank debt; restricted cash; unpaid capex.
- Coherent is a net buyer of lasers, so the shortage is a cost today.
- The glut question, with the analyst's clip and management's answer; double ordering stated as inference.
- NVIDIA funding two suppliers, non-exclusively, and its triple role.
- Goodwill and intangibles added to the 2001 comparison.
- Tests hardened: cash net of payables and advances; margin checkpoints; in-house share disclosed; a second named customer. Outside signals added on screen.
- Every management-only claim carries an [MGMT] badge.

**Retention edits**
- Cold open leads with the $2B, the receipt and the four post-report falls, with a CEO clip in the first minute.
- Money is spoken at the end of sections 2, 4 and 5.
- Prediction race for the valleys; five-cut recap and hard stop before the twist; second-press-release reveal; three near-identical numbers instead of a dump; price section cut to three numbers.
- Clips play over toys. The disclaimer is a card, not the last line. New titles and thumbnails.

## STILL OPEN

**Unverified or weakly sourced**
- Every [T] item in source row 5 has no citation: the 100G / 2 m copper figure, rack height, signal speed in copper, the fibre windows, stimulated emission, the twin description, Arista as a switch maker, JDSU's products.
- The "tens of thousands" emission gap rests on one educational page; published values differ by more than a factor of two.
- "Hottest place in the box" and the DSP-at-each-end description come from the dossier's reading of the APNIC page; re-read the wording.
- The 10-Q and 10-K figures (source rows 14, 22, 32) were read by keyword search by one reviewer, not line by line, and not re-checked by me. The same applies to the Baruah and "all our indium phosphide" quotes.
- Buyback: secondary sources only; confirm on the 8-K.
- NVIDIA and Lumentum "at the same time": the date on Lumentum's own release was not checked.
- The cause of the 4 Dec fall (the OpenAI report) is secondary; the original was not opened.
- Double ordering is an inference with no source. Micro-LED and VCSEL substitution is known only from other videos' titles.
- Dropped as unverified, in case the owner wants them back: consensus EPS, Lumentum's 6-inch date, the module ranking, the board-trace length, the May analyst wording.

**Checks not performed**
- No audio clip has been matched to a recording. A4 is a rambling sentence and may need trimming. The "one competitor" line has a false start, so it is text-only here.
- The Q1 FY27 slide deck was never opened.
- The rope has not been filmed; the paper-wafer count must be redone on the real prop and the narration ("about four and a half times") changed to match.
- Timestamps are from word counts, not a timed read.
- No one has watched the 64-view prior-art video or the three reference videos.
- Recompute price, multiples and per-share lines on publish day.

**Judgement calls for the channel owner**
- The position line in section 9: supply the true holding and plan, or cut the slot.
- The verdict ("solid physics, temporary scarcity, cash unproven") is my reading; confirm you are willing to say it in your voice.
- "A buyer who funds two suppliers isn't planning to pay scarcity prices" is interpretation, labelled as such; keep or cut.
- The baseline's "booked, building, burning" spine, the SayDo promise score and the "questions changed" beat are not used. SayDo's Coherent record contains Alphabet's February call, and the May-to-November shift was weaker than narrated.
- Title 1 against title 2, and whether the ticker goes in the title.
- Whether to keep the dated 4 Dec card, which makes the video less evergreen.
- If the read runs over 18 minutes: cut the Hall scene first, then the paper-wafer area line.

**For the main session (memory):** no stored notes existed or were used. Possibly worth saving, both learned from the fact-check review in this run: SayDo's COHR "FY2026 Q2" record holds Alphabet's call; ir.coherent.com, GlobeNewswire, Zacks and biggo refuse plain fetches and need the scraper.