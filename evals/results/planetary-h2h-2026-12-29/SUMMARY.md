# Planetary gearbox head-to-head: Neon vs Astra (2026-12-29)

Case: `evals/cases/t3_planetary_gearbox`. Both agents got the same build prompt (`build_prompt.txt`) and the same revision prompt (`revision_prompt.txt`, the case's `revision_prompt.md` plus the tool instructions).

- Neon: Antigravity, `gemini-4-neon-high`
- Astra: Codex, `gpt-6.3-astra` (medium reasoning)

Grading used the case's `checks.py` (17 checks) through `grade.py`, on OCCT. Revision locality is the case's own metric: changed diff lines between the agent's 4:1 `model.py` and its 5:1 `model.py`, which passes when the count is above 0 and below 80.

## Spec

| | 4:1 | 5:1 |
| :--- | :--- | :--- |
| Module | 1.5 mm | 1.5 mm |
| Sun / planet / ring teeth | 18 / 18 / 54 | 18 / 27 / 72 |
| Planet center distance | 27.0 mm | 33.75 mm |
| Ring OD | 92.75 mm | 119.75 mm |
| Housing body OD | 102.75 mm | 129.75 mm |
| Flange OD | 126.75 mm | 153.75 mm |
| Bolt circle | 114.75 mm, 6 x Ø4.5 | 141.75 mm, 6 x Ø4.5 |

## Scorecard

| | Neon 4:1 | Astra 4:1 | Neon 5:1 | Astra 5:1 |
| :--- | :--- | :--- | :--- | :--- |
| Official checks passed | 16 / 17 | 16 / 17 | 16 / 17 | 16 / 17 |
| Failed check | carrier | running_clearance | carrier | running_clearance |
| Valid solids, no interference | yes, 0 mm³ | yes, 0 mm³ | yes, 0 mm³ | yes, 0 mm³ |
| Tooth counts found | 18 / 18 / 54 | 18 / 18 / 54 | 18 / 27 / 72 | 18 / 27 / 72 |
| Planet center distance | 27.0 mm | 27.0 mm | 33.75 mm | 33.75 mm |
| Mesh gap sun-planet / planet-ring | 0.416 / 0.054 mm | 0.087 / 0.072 mm | 0.399 / 0.081 mm | 0.096 / 0.072 mm |
| Min running clearance (grader) | 1.101 mm | 0.0 mm (ring_spacer) | 1.003 mm | 0.0 mm (ring_spacer) |
| Min running clearance, real moving parts | 0.5 mm (carrier to housing) | 0.8 mm | 0.5 mm (carrier to housing) | 0.8 mm |
| `cad build --sweep` | PASS (10/10) | PASS (2/2) | PASS (10/10) | PASS (2/2) |
| Mass (steel) | 2.256 kg | 1.935 kg | 3.233 kg | 2.810 kg |
| Flange OD | 126.75 mm | 126.75 mm | 153.75 mm | 153.75 mm |
| Lines in model.py | 611 | 313 | 611 | 314 |
| Agent wall time | 644 s | 373 s | 371 s | 132 s |
| Revision locality (changed diff lines) | | | 20 (PASS) | 15 (PASS) |

## Why each one lost a check

**Neon, `carrier` (both ratios).** Neon built a straddle carrier: two plates, one below and one above the gears, joined by three bridges. The grader only counts a carrier whose lowest point is at or above the top of the gears (within 0.5 mm), because the golden model uses a single plate above the gears. Neon's carrier starts 6 mm below the gear midplane, so it gets skipped. The carrier is real: it spans all three planet centers, holds the three Ø6 pins, and the Ø12 output shaft sits in its top plate with a 0.02 mm fit gap. Its clearances are fine too, 0.5 mm to the housing and 4.5 mm (4:1) or 11.3 mm (5:1) to the ring.

**Astra, `running_clearance` (both ratios).** Astra added a 0.6 mm ground spacer ring that clamps the ring gear between the base and the cover. It is a static part and touches the ring, base, and cover by design. The grader's carrier rule picks it up as a carrier candidate, because it sits just above the gears and spans the planet centers. It then checks it as a moving part and fails it for touching the static parts. Astra's real carrier is a single plate above the gears, and it passes. Leaving the spacer out, the smallest running clearance is 0.8 mm.

So both models meet the spec on geometry. Each lost one check to a heuristic in the grader that assumes the golden model's layout.

## Approach differences

- **Teeth.** Both use approximate involute profiles at a 20° pressure angle. Neon's sun-to-planet gap is larger (about 0.4 mm, backlash parameter 0.24) than Astra's (about 0.09 mm, backlash 0.18). Both mesh without overlap. Astra's planets have 27 teeth at 5:1, an odd count, so it changed the ring phasing rule to handle odd planets.
- **Carrier.** Neon uses a straddle cage with plates on both sides of the planets. Astra uses one plate above the planets, with the pins fixed in it and lightening windows.
- **Output shaft to carrier.** Astra's output shaft touches the carrier (joined). Neon's sits in the carrier bore with a 0.02 mm clearance.
- **Bearings.** Both model 6000 and 6001 bearings as single solids with recessed shield faces, seated in housing bosses.
- **Bolts.** Both model 6 M4 socket-head bolts with hex nuts through the flanges.
- **Ring retention.** Astra clamps the ring with a separate spacer. Neon clamps the ring directly between the housing halves at the split.
- **Code.** Neon wrote about twice as many lines (611 vs 313), with more parameter metadata and 13 self-written assertions. Astra wrote 5.
- **Speed.** Astra was faster on both tasks: 373 s vs 644 s for the build, and 132 s vs 371 s for the revision.

## Verdict

It's a tie on correctness. Both agents built valid, interference-free gearboxes at 4:1 and 5:1, with the right tooth counts, center distances, housing sizes, and bolt patterns, and both pass the sweep. Each scores 16/17 only because of a grader heuristic. Astra comes out ahead on efficiency: faster on both tasks, about half the code, and a slightly smaller revision diff (15 vs 20 changed lines).

## Files

- `{neon,astra}/model_4to1.py`, `{neon,astra}/model_5to1.py`
- `{neon,astra}/{neon,astra}_{4to1,5to1}_{contact,iso,section,section_top}.png`
- `side_by_side.png` (isometric), `side_by_side_sections.png` (top section through the gear plane), `side_by_side_sections_iso.png`
- `grades/`: raw check output and supplementary distance checks
