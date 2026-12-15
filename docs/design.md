# VPU — Visual Processing Unit design

*This is the long-term design. Built so far: the picture and sound watchers and the pack (`vpu/`), the VL parser and
renderer (`vl/`), and the attention search (`attention/`). The rest is a plan.*

## Purpose and principles

The VPU gives an LLM fast, honest sight and spatial skill. It describes what is in an image (objects, relations, motion) instead of feeding the LLM grids of patch tokens. It is a separate engine the LLM calls, the way a CPU hands graphics to a GPU.

**Principles**

1. Things, not pixels: an image becomes object-shaped pieces, written as VL.
2. Detail only where attention goes: everything else stays coarse.
3. Surprises, not frames: motion that matches prediction costs nothing.
4. Identity follows continuity; appearance is only state.
5. Everything is checkable: any VL description renders back and can be compared with its source. A swarm renders as COUNT copies of its prototype sampled across its envelope, so it is checked for visual equivalence without member identities.
6. Learn through memory (MDTree), not weights. Fine-tuning is optional.
7. When unsure, copy the brain.
8. No cheating: perception reads pixels only. Metadata (subtitles, level data) may score results, never feed them.

**Scope:** general visual input: photos, video, screenshots, documents and charts. Geometry Dash is only the v1 testbed, because it is 2D, mostly rigid and has a fixed object set. A GD result does not prove the general case.

**Constraints:** everything local fits in 8 GB of RAM, with Claude as the brain through Claude Code. Offline first: watching may run slower than real time.

**Non-goal:** photoreal reconstruction.

## Architecture

Pixels flow left to right into a world state. Prediction and surprise decide where to look closer, and motion becomes VL that Claude reads. When designing, Claude's VL runs the sketch loop until the critic is satisfied.

## Data model

The VPU keeps one running world state. Events update it; it is never rebuilt from scratch each frame.

**Piece**: one object-shaped region of the image.

| Field | Type | Meaning |
| --- | --- | --- |
| id | integer | Stable identity across frames, and across shots after re-identification |
| outline | polygon or mask | Shape in the image |
| bbox, centroid | rectangle, point | Placement in the image |
| depth | number | Relative distance from the camera, from the depth model |
| orientation | yaw, pitch, roll | 3D facing, so a turning object is not mistaken for a changing shape |
| z | integer | Layer order, front to back |
| fill, stroke | hex colours | Dominant colours, snapped to the scene palette |
| texture | descriptor | A parametric pattern, or a reference to a stored patch |
| appearance | vector e | The look, normalised for lighting. Used for matching, never written into VL |
| parent, children | piece ids | Part-whole tree. One parent each (largest overlap); other overlaps become relations |
| label | identity, state | Open-vocabulary words. Identity sticks; state can change |
| rig | joints (optional) | Skeleton for things that bend: people, animals |
| kinematics | x, v, a in image and depth | For prediction |
| kind | rigid, articulated, patterned, region, shadow, text | How change is judged; patterned means it has a behaviour model (Perception, item 6) |
| content | text or number (optional) | What a text piece says; a chart mark's value |
| conf | 0–1 per field | How sure the VPU is of the label, position, colour and so on; below 1 means partly inferred |
| ε\_fit | pixels | Motion-fitting tolerance, set by attention |
| last\_checked | frame number | When the label was last verified |

**Group**: a set of piece ids plus its source: motion, task, appearance or swarm. Groups are views, so dropping one never deletes a piece. The one exception is a swarm group, which replaces its members.

**Swarm group**: many similar pieces moving together, collapsed into one macro-envelope. Flocks, ant swarms, particle bursts and crowds become one tracked thing instead of hundreds.

| Field | Type | Meaning |
| --- | --- | --- |
| bbox, centroid | rectangle, point | The envelope's placement |
| depth | number | Median depth of the members |
| count | integer | Members inside the envelope |
| density | members per px² | count / envelope area |
| prototype | piece | The member nearest the swarm's mean embedding; its shape is the VL proto\_shape |
| v̄, σ\_v² | vector, number | Mean velocity and velocity spread |

Members keep no ids. A member hidden behind another changes count; it never fires `vanish` or `appear`, and it costs no looks. Promotion and demotion rules are in Perception, item 4a.

**Relation**: (A, rel, B, strength, conf). rel is one of the REL words in the VL grammar.

**World state** W\_t: all pieces, groups and relations at time t.

**Event**: (t, piece, kind, payload). Kinds are appear, vanish, hide, reappear, move, morph, state-change, split, merge, contact (two pieces start touching), cut (shot change) and camera (camera motion, stored once per frame rather than in every piece). The payload is VL.

## VL language, v0

VL is both what the VPU outputs when it sees and what the LLM writes when it designs. It has three layers: shapes, space and time.

VL may get a second, compact symbol form for the AI, compiled one-to-one from the readable form. It is adopted only if a test shows it uses fewer tokens without lowering Claude's accuracy, because tokenizers often split symbols worse than common words.

```
program  := stmt*
stmt     := shape | relation | group | palette | ease | anim | camera | cut
shape    := KIND NAME [at (x, y)] [size WxH] [depth D] [turn (yaw, pitch, roll)]
            [fill COLOR] [stroke COLOR [W]] [opacity N] [texture TEX]
            [state S] [says "TEXT"] [value N] [conf N]
KIND     := box | circle | text | line | poly | region | rig | shadow
COLOR    := #RRGGBB | #RRGGBBAA | NAME            # NAME = a palette entry
palette  := palette "{" (NAME COLOR)+ "}"
TEX      := gradient (linear ANGLE | radial) COLOR COLOR
          | noise SCALE CONTRAST [COLOR COLOR]
          | stripes ANGLE WIDTH COLOR COLOR
          | dots SPACING SIZE COLOR
          | checker SIZE COLOR COLOR
          | ref ID                                 # a stored patch
relation := NAME REL NAME [gap N] ["!"] [conf N]
REL      := inside | left-of | right-of | above | below | align-x | align-y
          | in-front-of | shadow-of | part-of | touches | overlaps
group    := group NAME "{" NAME+ "}"
          | group NAME swarm COUNT at POINT size WxH [density D] "{" proto_shape "}"
proto_shape := shape
ease     := ease NAME = EXPR from A to B
          | ease NAME = poly(a, b)
anim     := anim NAME [at TIME] [DURATION] [EASE] "{" step ((then | with) step)* "}" [loop]
step     := action [DURATION] [EASE]
action   := move (to | from) POINT | move along PATH | fade (in | out) | scale N
          | rotate DEG | turn (yaw, pitch, roll) | depth D | morph to SHAPE
          | state S | tint to COLOR | pose JOINT to ANGLE | wobble AMP FREQ | wait D
PATH     := bezier POINT POINT POINT POINT (POINT POINT POINT)*
camera   := camera [at TIME] [DURATION] [EASE] "{" (pan (dx, dy) | zoom N | shake AMP FREQ)+ "}"
cut      := cut [at TIME] [to SCENE]
TIME     := N "s"                                 # seconds from the clip's start
```

`then` runs steps in sequence; `with` runs them together. A step's own duration and ease override the anim's defaults.

**For general input:** `depth` and `turn` make VL 2.5D, so something approaching changes depth instead of scaling. `rig` and `pose` describe bending bodies by their joints. `says` holds text that was read, and `value` holds a chart mark's number. `camera` and `cut` keep camera motion and edits out of every object's own motion.

**Appearance, time and evidence.**

- **Colour:** hex only, `#RRGGBB`, or `#RRGGBBAA` with alpha. A `palette` names colours once per scene (`palette { dark #1B1B2F gold #FFCC00 }`), so a repeated colour costs one word. `tint to` changes colour over time (colour triggers, pulses).
- **Texture:** a short parametric descriptor instead of an image description: gradient, noise, stripes, dots or checker. When none fits, `texture ref ID` points to a stored 32×32 patch in MDTree (about 3 KB), which Claude can `look` at if it matters. Either way the VL stays one line.
- **Time:** `at 12.4s` anchors an anim, camera move or cut to the clip's clock; `wait D` pauses inside a sequence.
- **Paths:** `move along bezier …` carries a fitted spline in one step. Each segment is a cubic Bézier; segments share endpoints.
- **Contact:** the relation `touches` holds while two shapes touch, and a `contact` event marks the moment it starts: a hit, a death on a spike, a pickup.
- **Confidence:** `conf N` (0–1) on a shape or relation marks how much was inferred rather than seen. Omitted means 1.

**Swarms.** `group NAME swarm COUNT at POINT size WxH [density D] { proto_shape }` declares COUNT members shaped like proto\_shape, spread over a WxH envelope. `anim` and `step` actions target the swarm by NAME: `move` and `scale` act on the envelope (the macro-trajectory), and `wobble` is the members' internal jitter, standing for σ\_v. `split` and `merge` events record a swarm dividing into distinct velocity clusters, or two swarms coalescing.

```
group birds swarm 240 at (300, 80) size 400x120 density 0.6 {
  poly bird size 6x3
}
anim birds 2s ease-in-out { move to (520, 60) with wobble 4 3 }
```

The renderer draws COUNT copies of proto\_shape inside the envelope. With `density`, it uses Poisson-disk sampling, spacing set by the density; without it, Gaussian sampling around the centroid. Sampling is seeded by NAME, so the same VL always draws the same picture. The rule checker treats a swarm as one shape (its envelope), and the critic compares envelope, count and density, never individual members.

**Motion idioms.** VL v0 keeps its keywords minimal. `enter`, `exit`, `pass`, `jump`, `pulse`, `pop`, `follow` and `orbit` are standard idioms built from existing primitives (`move`, `fade`, `scale`, `then`, `with`, relations), not keywords. Compile-time macro sugar for them is added in M3 or M5 only if a token benchmark justifies it.

| Idiom | Written as |
| --- | --- |
| enter | `anim X 0.5s ease-out { move from (-100, 200) with fade in }`, or `move from left` |
| exit | `anim X 0.5s ease-in { move to (1400, 200) with fade out }` |
| pass | `anim X { move to (tx, ty - clearance) then move to (tx + dx, ty) }` |
| jump | `anim X { move to (x + dx/2, y - h) 0.25s ease-out then move to (x + dx, y) 0.25s ease-in }` |
| pulse | `anim X 0.4s ease-in-out { scale 1.15 then scale 1 } loop` |
| pop | `anim X { scale 0 0s then scale 1 0.3s back }` |
| follow | `A right-of B gap 20 !`: a strict relation holds while B moves, so A follows |
| orbit | `anim X 2s linear { move along bezier … } loop`, four segments approximating a circle |

A pass is one chained trajectory around a target at (tx, ty). It collapses the relation changes left-of → above or below → right-of into two moves. The motion fitter emits these shapes, and the critic and MDTree recognise them by pattern, not by keyword.

**Relations** are soft by default: the solver nudges shapes and warns. A trailing `!` makes one strict, and the program fails if it cannot hold.

**region** is for things with no real shape (sky, water, grass). Its look is carried by `texture`, and its outline is only a rough boundary.

**Built-in easings:** linear, ease-in, ease-out, ease-in-out, back, bounce, spring(k, c).

**Polynomial easing** poly(a, b) is the cubic with fixed ends, so f(0) = 0 and f(1) = 1:

```latex
f(t) = a\,t + b\,t^{2} + (1 - a - b)\,t^{3}
```

**Custom easing** `ease NAME = f(x) from A to B` maps time t in \[0, 1\] onto x in \[A, B\], then normalises:

```latex
p(t) = \frac{f\big(A + (B - A)\,t\big) - f(A)}{f(B) - f(A)}
```

- It always starts at the start and ends at the target.
- A range where f dips first gives anticipation for free: x² from −1 to 4 winds back by 1/15 before shooting forward.
- If f(A) = f(B), the ease is out-and-back: divide by the largest |f(x) − f(A)| on the range instead, so the motion goes out and returns.
- If f is undefined or infinite anywhere on \[A, B\], compilation fails.

**Example:** a GD-style moment.

```
palette { dark #1B1B2F steel #E0E0E0 gold #FFCC00 }
box ground at (0, 400) size 1200x80 fill dark texture stripes 45 8 #1B1B2F #24243D
poly spike1 at (520, 370) size 30x30 fill steel
spike1 above ground gap 0 !
box player at (200, 370) size 30x30 fill gold state cube
ease windup = x^2 from -1 to 4

camera at 0s 1s linear { pan (-240, 0) }
anim player at 0.2s {
  move to (330, 310) 0.4s poly(2, -1)
  then move to (460, 370) 0.4s ease-in
}
anim title 0.6s windup { move from left }
anim orb 0.6s ease-in-out { morph to blob2 with tint to #FF4D6D } loop
```

## Perception

Perception turns pixels into labelled, tracked pieces. The rule throughout: identify once, then track, and re-check only when something is off.

**0. Cuts and camera.** This runs before anything else. A shot cut is detected when the colour histogram of the whole frame jumps; tracking then resets, and pieces are re-identified by appearance. Camera motion (pan, zoom, shake) is estimated from background feature points (homography), stored as one `camera` event, and removed from every piece's motion. Without this, a scrolling or handheld shot looks like everything moving at once.

**1. Segmentation.** A small segmenter (SAM 2.1 tiny class) cuts keyframes into object masks, at reduced resolution. Between keyframes, masks are carried forward by cheap optical flow. A new keyframe is taken on a cut, a surprise, a change in the low-resolution periphery (frame difference, which catches things entering where nothing is tracked yet), or every K frames. Each mask gets one parent: the mask it overlaps most, if at least 90% of it lies inside. Other overlaps become relations. Areas with no real shape (sky, water) become region pieces described by a texture.

**2. Tracking.** Each piece predicts its own next position. New masks are matched to existing pieces by minimising this cost with the Hungarian algorithm:

```latex
c(i, j) = w_1\,\lVert \hat{x}_i - x_j \rVert + w_2\,\big(1 - \mathrm{IoU}(m_i, m_j)\big) + w_3\,\lVert e_i - e_j \rVert
```

- An unmatched old piece becomes hidden. It is kept for k frames and moved by its prediction.
- An unmatched new mask is first compared with hidden pieces (reappear), and only then counted as new (appear).

**3. Flicker.** Mask changes below δ pixels of area are ignored, and outlines are smoothed over time. Segmentation noise must not show up as fake motion.

**4. Grouping by common fate.** After camera motion is removed, pieces i and j join a group when one motion model explains both, with residual below τ over w frames. There are three models: a rigid transform for rigid pieces; a shared skeleton for articulated ones, so a walking person stays one group while their limbs swing; and statistical flow (mean velocity v̄ plus spread σ\_v²) for swarms, whose members move alike but not identically. Pieces split when the residual stays above τ for m frames. The task can override this: whole person for "where is the runner", shirt alone for "what is the outfit".

**4a. Swarms.** A cluster S of pieces is promoted to a swarm group when, over w frames, all of these hold:

- **Size:** |S| ≥ N\_min.
- **Look:** ‖e\_i − e\_j‖ < τ\_e for all members, on normalised embeddings.
- **Proximity:** S is connected when pieces closer than r are linked.
- **Coherent motion:** low spread around the shared mean velocity:

```latex
\bar{v} = \frac{1}{|S|} \sum_{i \in S} v_i, \qquad \sigma_v^2 = \frac{1}{|S|} \sum_{i \in S} \lVert v_i - \bar{v} \rVert^2 < \tau_v \max\big(\lVert \bar{v} \rVert^2, v_0^2\big)
```

The speed floor v₀ lets a standing crowd (v̄ near 0) qualify.

**Tracking a swarm.** At each keyframe, the envelope, count and density are re-measured from the masks inside it; between keyframes the envelope moves by v̄. Only the envelope enters the predictor and attention: one node and one look, not hundreds.

**Inspection and demotion.**

- Members are split out for individual tracking only in two cases. A look at the swarm (from attention, or Claude's `look`) segments its envelope at higher resolution. And at each keyframe, members whose flow velocity is more than σ\_max from v̄ split out. Either way, the bulk stays compressed.
- If member velocities form two clusters (2-means, separation above a threshold), the swarm fires `split` into two swarms.
- Two swarms whose envelopes touch, whose prototypes are within τ\_e and whose mean velocities agree fire `merge`.
- If σ\_v² stays above σ\_max² for m frames, the swarm dissolves back into pieces.
- Demotion thresholds are looser than promotion thresholds (hysteresis), so a cluster doesn't flicker between swarm and pieces.

**5. Labelling.** Labels are open-vocabulary. A small image-text embedder (CLIP class) compares each piece with a vocabulary of label words, starting from a few thousand common nouns. When nothing matches well, Claude names the piece and the new word joins the vocabulary. Synonyms are merged by embedding similarity (person, man, guy → person, with aliases), so statistics don't split across words. A piece is labelled when it first appears, and the label travels with it. It is re-checked only when one of these fires:

- the piece is new, or re-identified after a cut
- its look drifts: ‖e\_t − e\_label‖ > τ\_d, with e normalised for lighting
- it surprises the predictor (see Attention)
- the label's confidence is below c\_min
- an audit: whenever a piece is re-embedded (it is new, or its colour or texture changed), its label is re-compared at no extra cost. Every piece is also re-embedded at least every N keyframes, so a wrong label after a tracking error dies quickly

A label has two parts. **Identity** (player, person) sticks. **State** (ship mode, sitting) is re-checked on change. The fast path is a nearest-neighbour lookup in an in-memory vector index of labelled embeddings, mirrored from MDTree. MDTree's own retrieval is far too slow for per-frame use (its lookups have taken about 34 s), so it is the durable store, not the live path. Claude is asked only when the lookup is unsure, and its answer becomes a new example. The speed-up is large in domains that recur and small in new ones.

**6. Behaviour models.** A piece can learn its own pattern of change: a shape loop (a shapeshifter), a trigger-style jump in position, a periodic pulse. One mechanism covers all three. A piece that changes in at least k of its last n frames gets a behaviour model, found by autocorrelation and stored as a VL anim loop. Surprise is then measured against that pattern, not against a fixed shape or a Taylor prediction.

**7. Ambiguous swaps.** When something vanishes and something appears in the same place at the same moment, two hypotheses are kept: same thing transformed, or two different things. Attention spends looks on the evidence until one wins.

**8. Depth and 3D facing.** A small monocular depth model gives each piece a relative depth, on keyframes only. Approaching means depth change, not scale. A change in outline that matches a 3D turn is stored as `turn`, not as shapeshifting.

**9. Bodies.** Pieces labelled as people or animals get a small pose model on demand. Their motion is stored as joint angles (`pose`), not as dozens of separate parts.

**10. Light and shadow.** Dark regions that move with an object and match the light direction are tagged as `shadow` pieces with a `shadow-of` relation, so they are never labelled as objects.

**11. Text and charts.** Text pieces are read by OCR on demand and stored in `says`. Chart marks get a `value` read against their axes, so VL can say a bar is 42, not just that a box is tall.

**12. Colour and texture.** A piece's fill (and stroke, for outlined shapes) is the dominant colour inside its mask (k-means, k = 2), written as hex. A colour within ΔE 5 (CIELAB) of a palette entry snaps to it, so colours don't flicker between frames and the palette stays short. Texture is fitted cheapest first: flat; gradient (a linear fit of colour across the piece); stripes or dots (a dominant peak in the patch's 2D FFT gives angle and spacing); noise (residual variance); checker. The best fit is kept if its error is under a threshold; otherwise the patch is stored and referenced. All of this is numpy on pixels already in memory, so it adds no model.

## Motion compression

Tracked motion becomes a few lines of VL. Noise is dropped or summarised; meaning is kept. Each motion splits into a **path** (where it goes) and an **easing** (how fast it moves along the path).

**Path fitting**

1. Remove camera motion first, and fit in image position plus depth.
2. Parameterise the path by arc length (distance travelled). This makes the path/easing split unique: the path fixes where, the easing alone fixes when.
3. Fit a cubic polynomial by least squares. Degree 2 is exact for thrown or falling things when there is no perspective; with perspective, fit in depth-corrected coordinates.
4. If the largest error exceeds ε\_fit, split the segment at that point and fit both halves.
5. Repeat until every segment fits. Chained segments form a spline, written as `move along bezier …`.

Degree stays at 3 or below. Higher degrees wiggle between points (Runge's phenomenon) and fit the noise back in.

**Tolerance follows attention.** Where the VPU is looking, ε\_fit is small. In the periphery it is large. Starting values to tune: 1 px in focus, 8 px in the periphery.

**Easing fitting**, cheapest first:

1. Built-in easings and poly(a, b), fitted in closed form.
2. Library shapes f(x) with a fitted range (A, B): two numbers per shape, searched per shape, most-used shapes first.
3. Keep the shortest VL whose error stays under ε\_fit. Cost = VL length + λ · error.

**Residual.** Whatever the fit leaves over is checked for a repeating pattern (an FFT peak). If one exists, it becomes `wobble AMP FREQ`, so the AI still knows it was shaky. Otherwise it is discarded as noise.

**Growing the vocabulary.** Offline, symbolic regression (for example PySR) searches for new function shapes in segments that fit badly. Shapes that keep recurring join the library in MDTree.

## Attention and prediction

The VPU processes surprises, not frames. This is predictive coding: the brain mostly handles the gap between what it predicted and what arrived.

**Prediction.** One predictor serves both the tracker (for matching) and attention (for surprise). Each piece predicts its next position from a Taylor expansion, with v and a taken from smoothed finite differences. Pieces whose change follows a pattern instead (UI transitions, game triggers, loops) are predicted by their behaviour model (Perception, item 6).

```latex
\hat{x}(t + \Delta) = x + v\,\Delta + \tfrac{1}{2}\,a\,\Delta^{2}
```

**Surprise.** Position error is scaled by the piece's usual error σ\_i, plus a term for change in its look:

```latex
s_i = \frac{\lVert x_{\mathrm{obs}} - \hat{x}_i \rVert}{\sigma_i} + \beta\,\lVert e_{\mathrm{obs}} - e_i \rVert
```

A piece that lands where predicted costs nothing. A bounce, a turn or a hit is an event, and it pulls attention.

**Periphery.** The whole frame is always processed at low resolution into coarse pieces. Nothing is completely unseen.

**Foveation: merged KR-UCT + SS-MCTS searcher.** The search plans the next few looks. A node in the search tree is an attention state: what has been looked at so far this frame. An action is one look, so depth in the search tree means looks ahead. The part-whole tree of pieces is the menu of possible looks, not the search tree itself. The searcher unifies the kernel sharing of [KR-UCT](https://ijcai.org/proceedings/2016/104) (Yee, Lisy and Bowling, 2016) with SS-MCTS's coarse-to-fine part-whole menu and progressive widening. SS-MCTS's neighbour-variance salience and root depth pressure stay as optional flags.

- **A look** targets one piece, region or swarm: a higher-resolution crop, splitting it into its parts, or a specialist (labeller, depth, pose, OCR).
- **Coarse to fine:** at first only top-level pieces and swarms are on the menu. After a look, a piece's parts join the menu if the look surprised the predictor or left the piece uncertain. With `use_z_salience`, standing out from its neighbourhood (|z\_i| > z\_split) also qualifies.
- **Swarms:** a swarm is one menu item. A look at it triggers inspection (Perception, item 4a).
- **Progressive widening:** a search node considers only its top k candidates by prior score, with k growing as the square root of its visits. This keeps the search narrow enough for a budget of a few looks.
- **No rollouts:** a leaf is valued by the predictor's estimate of what a look would reveal (expected surprise), not by simulating ahead.
- **Reward of a look** = the drop in world-state uncertainty it causes (label entropy plus position variance of the pieces it touches) × task relevance − its cost in time and image tokens. Label entropy comes from the embedder's match scores, calibrated on held-out labelled pieces.
- **Persistence:** the search tree is kept between frames, not rebuilt.
- **Budget:** each frame has B looks.
- **Task relevance** comes from Claude through a `focus` call ("watch the ball"). It is asynchronous: attention never waits for Claude, and a focus stays until it is changed.

**Selection rule.** Values and visit counts are shared through a Gaussian kernel over i's neighbourhood, which includes i itself (k(i, i) = 1). The prior head start enters as N₀ pseudo-visits at value V\_prior,i:

```latex
k(i,j) = \exp\!\left(-\frac{d(i,j)^2}{2\ell^2}\right), \qquad \tilde{N}_i = N_0 + \sum_{j \in \mathcal{N}(i)} k(i,j)\,N_j, \qquad \tilde{Q}_i = \frac{N_0 V_{\mathrm{prior},i} + \sum_{j \in \mathcal{N}(i)} k(i,j)\,N_j Q_j}{\tilde{N}_i + \epsilon}
```

The next look goes to the child i with the highest score:

```latex
\mathrm{score}(i) = \tilde{Q}_i + C \, \pi_i \sqrt{\frac{\ln \tilde{N}_p}{\tilde{N}_i}} + \lambda \, \frac{\lvert z_i \rvert}{\sqrt{\tilde{N}_i + 1}}
```

```latex
z_i = \frac{N_i}{N_i + 1} \cdot \frac{Q_i - \mu_{\mathcal{N}(i)}}{\sigma_{\mathcal{N}(i)} + \epsilon}
```

**Ablation flags.** π\_i = (b/B) · γ^d when `use_depth_pressure` is set, else 1. λ = 0 unless `use_z_salience` is set. Both flags start off. M4 enables either only if it beats pure KR-UCT with the head start on real footage.

- **Neighbours N(i):** i itself, its siblings in the part-whole tree, and pieces next to it in space or time. d(i, j) is the distance between centroids, normalised by the parent's size; the kernel width ℓ sets how far sharing reaches.
- **Kernel sharing (KR-UCT):** values and visit counts are both shared, so a well-explored neighbourhood also lowers a piece's exploration bonus. Sharing uses neighbours' own looks (Q\_j, N\_j), never their shared values, so nothing echoes.
- **Prior head start:** unvisited nodes start with N₀ pseudo-visits at V\_prior,i, built from the low-res periphery's surprise estimate s\_i plus the calibrated label entropy.
- **Neighbour variance z (flag `use_z_salience`):** i's value against its whole neighbourhood, in units of the neighbourhood's spread (centre-surround contrast). It is shrunk by N\_i / (N\_i + 1) and is 0 until at least 3 neighbours have been looked at. The flag adds the salience bonus and the stand-out zoom rule.
- **Root depth pressure (flag `use_depth_pressure`):** exploration scaled by (b/B) · γ^d, so the search explores less as the frame's looks run out and further ahead in the plan.
- **Starting constants,** from the toy: C 0.3, N₀ 1, and ℓ wide enough that direct neighbours weigh almost as much as i itself. γ, λ and z\_split are set in M4.

**Testing.** M4 compares, on real footage at the same look budget: a greedy priority queue (most uncertain piece first), plain MCTS (UCT), and the merged searcher with both flags off (pure KR-UCT plus head start). Then each flag is switched on alone. A flag stays on only if it wins.

**First evidence: a toy simulation.** Sharing value between neighbouring pieces is what works; SS-MCTS's other terms added nothing once every searcher got the same head start. Setup: a 12×12 grid of pieces in 16 regions, two moving event blobs plus isolated events, and a noisy low-res hint per region. Each searcher's constants were tuned on separate seeds, then scored on 30 fresh seeds. The comparison includes [KR-UCT](https://ijcai.org/proceedings/2016/104) (Yee, Lisy and Bowling, 2016), which shares both values and visit counts between similar actions through a kernel.

| Searcher | Recall, B=8 | Recall, B=16 | Recall, B=32 |
| --- | --- | --- | --- |
| KR-UCT style: values and visit counts shared | 0.336 | 0.584 | 0.770 |
| SS-MCTS with a head start from the region hint | 0.331 | 0.578 | 0.762 |
| SS-MCTS, original | 0.303 | 0.530 | 0.731 |
| KR-UCT with sharing switched off | 0.296 | 0.514 | 0.712 |
| Plain MCTS (UCT), tuned | 0.294 | 0.508 | 0.710 |
| Greedy | 0.282 | 0.493 | 0.696 |
| Random | 0.056 | 0.109 | 0.222 |

Standard errors are about 0.003.

- **Sharing carries the gain:** KR-UCT with sharing switched off falls to plain MCTS.
- **The head start explains most of KR-UCT's lead over the original SS-MCTS.** Given the same head start, SS-MCTS comes within about 0.5–0.8 points of KR-UCT.
- **Root depth pressure only made up for the missing head start.** With the head start, its best setting was off, and adding it to KR-UCT made recall worse.
- **Neighbour variance never helped:** its salience bonus tuned to zero in every version. The toy's events are smooth blobs, so it may still matter on real images with sharp edges.

**SS-MCTS v2: every feature given a job.** v2 starts from KR-UCT-style sharing with the head start. Neighbour variance gets two jobs: edge-aware sharing (κ\_i = κ₀ e^(−a|z|), so a piece that differs from its neighbourhood stops borrowing across the edge, like a bilateral filter) and the salience bonus. Root depth pressure becomes (b/B)^p · γ^d, with p and γ tunable. It was tuned across two worlds: the blob world, and an object world closer to real images (rectangular objects with sharp edges that move as wholes, isolated flickers, and two texture regions whose hint is always high though nothing happens there). Then each feature was switched off on 30 fresh seeds.

| Feature switched off | Recall lost, blobs (points) | Recall lost, objects (points) | Verdict |
| --- | --- | --- | --- |
| Sharing of values and visit counts | 5.8 ± 0.2 | 6.7 ± 0.2 | Keep |
| Head start from the region hint | 0.5 ± 0.1 | 1.3 ± 0.2 | Keep |
| Depth pressure (γ = 0.75 below the root) | 0.1 ± 0.1 | 0.2 ± 0.1 | Unclear |
| Budget pressure (b/B)^p | Tuned to p = 0 | Tuned to p = 0 | Off |
| Edge-aware sharing (z) | −0.2 ± 0.1 | −0.1 ± 0.2 | Slight harm |
| Salience bonus (z) | Tuned to 0 | Tuned to 0 | Off |

No version was found in which every feature helps. One limit of the toy matters here: a look always targets a single piece, so neighbour variance cannot do its most natural VPU job, which is deciding when to split a piece into its parts (a piece that differs from its surroundings is worth zooming into). M4 tests that use on real footage.

## Generation: the sketch loop

When the AI designs, it sketches the way a designer does in their head: propose, look, judge, keep or undo.

1. The LLM writes or edits VL.
2. The parser checks syntax. The solver settles soft relations and fails on broken strict ones.
3. The rule checker lists geometry violations. This is the only place rules run.
4. The renderer draws the result.
5. The visual critic judges only what rules can't: a look by Claude at the render, used when the rules pass.
6. The change is kept if the score rises, otherwise reverted. Back to step 1.

If the score has not risen after 3–4 rounds, the loop restarts from the intent instead of patching (MUX principle 1).

**Geometry checks**

- Overlap: shapes that should not touch don't.
- Alignment: edges meant to line up sit within 1 px.
- Spacing: repeated gaps are consistent (low variance).
- Balance: the centre of visual mass sits where intended.
- Containment: children stay inside parents.
- Contrast: foreground stays readable against what's behind it.
- GD-specific: deco never hides or mimics hazards, and the path stays readable at speed.

## Memory: MDTree

MDTree is how the VPU learns without changing model weights. The spec and past examples are pulled into context when they're needed.

**What it stores**

- The VL spec, one page.
- VL examples, filed by spatial pattern ("card with centred title", "bounce-in list", "spike corridor"), never by date.
- The motion shape library: easing functions and their usual ranges.
- The label vocabulary with aliases, and labelled embeddings, mirrored into the in-memory index at start-up.
- Behaviour models per object type.
- Domain rules, such as GD readability conventions.

**Self-improvement loops**

- VL that passes the checks is a candidate, not an example. It is filed only if the visual critic scores it above a threshold, or the user approves it. Near-duplicates of existing examples are merged, not added.
- Every Claude label becomes a labelled embedding, so familiar things get fast.
- New motion shapes found offline join the library.
- Examples that are never retrieved, or that led to failed checks, are pruned.

Fine-tuning stays optional, for when retrieval gets slow or fills too much context.

## Interface and stack

The VPU runs as an MCP server, so Claude Code calls it as tools. Claude is the brain; the VPU is its visual cortex.

| Tool | Input | Output |
| --- | --- | --- |
| see | image or video, look budget | New events since the last call (ingests input) |
| world | optional question | Current world state as VL (reads, no new input) |
| focus | task words | Sets task relevance for attention |
| look | piece id or region | Finer VL for that part |
| fit\_motion | a piece's track | VL anim steps |
| render | VL | Image |
| check | VL | List of rule violations |
| recall | pattern words | Matching VL examples from MDTree |
| remember | VL + tags | Candidate example, filed if it passes the quality gate |

**Stack:** Python; numpy and scipy (least squares, Hungarian matching, FFT); OpenCV (optical flow, homography, cut detection); Shapely for geometry; ONNX Runtime for the small models; an SVG or cairo renderer, or Godot headless.

**8 GB budget.** Claude runs in the cloud, so no local LLM. Running figures are estimates to measure in M0.

| Part | Weights | Running, approx. | Loaded |
| --- | --- | --- | --- |
| OS, browser, other apps | — | 3.0 GB | Always |
| Claude Code (local CLI) and the VPU's MCP server | — | 0.5 GB | Always |
| Python and ONNX Runtime | — | 0.8 GB | Always |
| Segmenter, SAM 2.1 tiny | 156 MB | 0.8 GB | Always |
| Image-text embedder, CLIP ViT-B/32 class, fp16 | \~300 MB | 0.6 GB | Always |
| Depth, Depth Anything V2 Small, fp16 | 50 MB | 0.4 GB | On demand |
| Pose model, small | \~50 MB | 0.3 GB | On demand |
| OCR, Tesseract class | \~30 MB | 0.2 GB | On demand |
| Frame buffer, 60 frames at 720p | — | 0.2 GB | Always |
| World state, label index, VL | — | 0.2 GB | Always |

Always loaded comes to about 6.1 GB, leaving about 1.9 GB. Only one on-demand model is resident at a time and is unloaded after use, so the peak stays near 6.5 GB. The OS line is the shakiest: close the browser while running if the harness shows a squeeze. Swarm grouping adds no model: it is arithmetic on pieces already tracked, and it lowers memory and work, since hundreds of members become one envelope.

**Speed.** On a laptop CPU, SAM 2.1 tiny video tracking takes about 2 s per frame at 1024 px, and a distilled version about 0.9 s ([sam2-lite](https://huggingface.co/Pablopigue/sam2-lite)). So the VPU is offline-first, and the heavy models run as rarely and as small as possible:

- **Adaptive frame rate:** frames are processed at a low base rate (start at 10 fps) and at full rate only around surprises.
- **Keyframes only,** at reduced resolution, with optical flow in between.
- **Crops, not frames:** a keyframe triggered by one local surprise re-segments only that region.
- **Cached embeddings:** only new pieces, or pieces whose colour or texture changed, are re-embedded. All crops of a keyframe go to the embedder in one batch.
- **Specialists on crops:** depth, pose and OCR run on keyframes, on demand, on the crops that need them.
- **Gated matching:** a mask is compared only with pieces whose predicted position is nearby, so the Hungarian step stays small.
- **Incremental search sums:** a look updates its neighbours' shared Ñ and Q̃ instead of recomputing them.
- **Swarms:** hundreds of members become one envelope.

Sources for weights: [SAM 2.1 tiny](https://mixpeek.com/models/sam2-1-hiera-tiny.md), [Depth Anything V2 Small](https://huggingface.co/apple/coreml-depth-anything-v2-small).

**Cost:** usage limits are the real constraint. The VPU does not remove image tokens; it spends them only on crops worth looking at, and describes everything else in VL. Savings are large on designed or simple scenes and smaller on cluttered ones, so the look budget, not the clutter, caps how long the VL gets.

## Evaluation

Two tiers: GD tests the pipeline where answers are known, and general sets (UI screenshots, charts, ordinary video) test the real goal. Questions are written per clip by the user, or generated from level data, which scores results and never feeds them. The raw-frame baseline is uniformly sampled frames at the same token budget. Targets are set after a first baseline run.

| Metric | Tier | What it checks |
| --- | --- | --- |
| Question accuracy at equal token budget | Both | Claude answers from VL plus looks vs from raw frames, same tokens spent |
| Reconstruction IoU, per class | GD, UI screenshots | Re-rendered VL overlaps the original |
| Label accuracy | GD, labelled photo sets | Pieces named correctly, via a taxonomy mapping GD object types to label words |
| Critique agreement | GD | Ratings match the user's own judgement of a level |
| Event recall | Both | Jumps, deaths, cuts, entries and exits caught |
| Identity switches per minute | Both | Tracking keeps "same thing" stable |
| Text and chart readout | Screenshots, charts | `says` and `value` match the source |
| Seconds per video second | Both | Speed, offline-first |
| Peak RAM | Both | Stays under 8 GB |

**Latest result:** see [`blind_tests/`](../blind_tests/).

**Pack rule (VPU5, `vpu/pack.py`).** Small tiles (240×135, about 43 tokens) spread evenly over the clip, skipping frames that look the same as the one before, until the ~3k token budget is full: about 60 pictures, with the notes alongside. Placing bigger pictures right after events added nothing over even small ones. Known gap: loudness steps inside a merged range are hidden.

## Build plan

Seven milestones, each useful on its own. M0–M5 run on GD; M6 opens general input.

1. **M0: VL core and budget harness.** Parser, SVG renderer, rule checker, plus RAM and speed measurement. Fills, strokes, gradients, texture patterns and Bézier paths map straight onto SVG. Done when a hand-written scene renders, passes checks, and the harness reports peak RAM.
2. **M1: Still image to VL.** GD screenshots, then UI screenshots, including colour and texture fitting. Done when re-renders match by IoU.
3. **M2: Tracking.** Cuts, camera motion, identity, flow between keyframes, common-fate grouping, swarm groups (detection, swarm VL syntax and swarm rendering), contact events.
4. **M3: Motion compression.** Arc-length paths, Bézier fitting, easing fitting, wobble, time anchors, VL anim events, and the motion idioms. Macro sugar for the idioms only if a token benchmark justifies it.
5. **M4: Attention.** Greedy queue, plain MCTS and the merged searcher compared at the same look budget, then `use_z_salience` and `use_depth_pressure` tested one at a time.
6. **M5: Brain and memory.** MCP server, Claude as the brain with `focus`, MDTree with its quality gate, the sketch loop. Idiom macro sugar is reconsidered here if M3 deferred it.
7. **M6: General input.** Depth, pose, shadows, OCR and charts, then ordinary video.

## Risks

| Risk | Mitigation |
| --- | --- |
| A GD win is read as proof of the general case | Two-tier evaluation; M6 is its own milestone |
| Speed: segmentation is \~1–2 s per frame on CPU | Keyframes, optical flow between them, reduced resolution, offline-first |
| RAM creep past 8 GB | Budget harness from M0; one on-demand model at a time |
| Scope: many projects in one | Milestones that stand alone; restart from the intent when stuck (MUX 1) |
| Camera motion read as object motion | Homography removal before tracking |
| New objects missed between keyframes | Periphery frame difference triggers a keyframe |
| Search too wide for a few looks | Coarse-to-fine menu, progressive widening |
| Neighbour variance is noisy on few samples | Shrinkage by visits; z = 0 below 3 neighbours |
| Claude's latency stalls attention | `focus` is asynchronous and sticky |
| Label vocabulary splits into synonyms | Merge by embedding similarity, keep aliases |
| MDTree too slow for live lookups | In-memory index for the live path; MDTree as the durable store |
| Wrong label sticks after an identity switch | Audit at every keyframe |
| A swarm hides one important member | A look always inspects; members past σ\_max split out |
| Clusters flicker between swarm and pieces | Looser demotion than promotion thresholds |
| Compression drops the one thing that matters | Tolerance tied to attention, surprise pulls looks |
| MDTree fills with mediocre examples | Quality gate, merging, pruning |
| The compact VL form tokenizes worse | Adopt it only after a measured win |

## Decisions and open questions

Seven calls are decided. Two still run on working defaults.

1. **Scope (decided):** general visual input. GD is the v1 testbed only.
2. **Hardware (decided):** everything local fits in 8 GB of RAM; Claude is the brain in the cloud.
3. **Speed (decided):** offline-first. Real time is a later goal, not a requirement.
4. **Goal (decided):** after watching, the AI answers questions, rates or critiques, and recreates what it saw in VL. Playing is out of scope. Recreation means visually equivalent, since hidden parts were never seen.
5. **No-cheating line (decided):** metadata and level data score results only. They never feed perception.
6. **VL feel (decided):** people use the readable form. A compact form for the AI is adopted only after a measured token win.
7. **Order (decided):** see first (M1–M4), design in M5, general input in M6.
8. **Relations (open):** soft by default, with `!` for strict.
9. **Music (open):** later, as VL sync events (beat, drop) inside this unit.
