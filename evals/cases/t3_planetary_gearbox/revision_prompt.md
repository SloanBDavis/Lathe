# Planetary gearbox revision: 4:1 to 5:1

Revise your existing `model.py` planetary reducer from 4:1 to 5:1. Keep the
18-tooth sun, the 1.5 mm module, the shaft, pin and bearing sizes, and the
overall layout. Use these tooth counts:

| Item | Value |
| :--- | :--- |
| Module | 1.5 mm |
| Sun teeth | 18 |
| Planet teeth (each of 3) | 27 |
| Ring teeth (internal) | 72 |
| Ratio | 1 + 72/18 = 5:1 |
| Assembly condition | sun + 2 x planet = ring (18 + 54 = 72); (sun + ring) / 3 = 30, an integer |
| Planet center distance from sun axis | 33.75 mm |
| Ring outer diameter | 119.75 mm |
| Housing body outer diameter | 129.75 mm |
| Flange outer diameter | 153.75 mm |
| Bolt circle diameter | 141.75 mm |
| Bolt count / hole | 6 x Ø4.5 mm, evenly spaced |

Update the planets, ring, carrier, housing and bolt pattern so everything still
meshes, fits and clears. Keep the edit local. Iterate with `cad build`, the
renders and the verification output until it builds cleanly with no
interference, then save.
