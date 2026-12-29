# Single-stage planetary gearbox, 4:1

Model a 4:1 single-stage planetary reducer in Lathe as `model.py`, with every key
dimension exposed in `PARAMS`. Units are millimetres. Build with the gear axis
along +Z (Z up), the sun axis on the Z axis, input at the bottom and output at
the top.

The reducer has:
- a sun gear on the input shaft,
- 3 planet gears, equally spaced 120 degrees apart, carried on a planet carrier,
- a fixed internal ring gear,
- an input shaft driving the sun, entering from the bottom,
- an output shaft on the carrier, exiting from the top,
- bearings (or bearing seats) supporting the input and output shafts,
- a two-piece housing (base and cover) that fully encloses the gear train and is
  bolted together by a bolt pattern through mating flanges.

The ring gear is fixed to the housing, so the reduction ratio with the carrier
as output is 1 + ring_teeth / sun_teeth.

## Key dimensions (4:1)

| Item | Value |
| :--- | :--- |
| Module | 1.5 mm |
| Sun teeth | 18 |
| Planet teeth (each of 3) | 18 |
| Ring teeth (internal) | 54 |
| Ratio | 1 + 54/18 = 4:1 |
| Assembly condition | sun + 2 x planet = ring (18 + 36 = 54); (sun + ring) / 3 = 24, an integer |
| Planet center distance from sun axis | module x (sun + planet) / 2 = 27.0 mm |
| Gear face width | 12 mm |
| Input shaft diameter | 10 mm |
| Output shaft diameter | 12 mm |
| Planet pin diameter | 6 mm |
| Input bearing | 6000 (10 x 26 x 8) or a seat for it |
| Output bearing | 6001 (12 x 28 x 8) or a seat for it |
| Ring outer diameter | 92.75 mm |
| Housing wall thickness | 5 mm |
| Housing body outer diameter | 102.75 mm |
| Flange outer diameter | 126.75 mm |
| Bolt circle diameter | 114.75 mm |
| Bolt count / hole | 6 x Ø4.5 mm clearance holes, evenly spaced 60 degrees apart |
| Backlash / mesh | teeth must mesh without overlap; small backlash is fine |
| Running clearance | at least 0.3 mm between moving parts (sun, planets, carrier, shafts) and static parts (housing), and between the carrier and the ring |

Gear teeth may be approximate (trapezoidal or involute), but tooth counts,
center distances and meshing positions must be right, and meshing gears must
not interfere.

Every part must be a valid solid, and no two parts may overlap. Use `cad build`,
the renders and the verification output to iterate until the model builds
cleanly with no interference.
