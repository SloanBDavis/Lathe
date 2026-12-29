# R21 humanoid hand

This right hand has four revolute joints per finger and five in the thumb.
Each axle stays with its fork while the cable drum and moving link turn
together. The palm and five digits form six groups in exploded views.

From the repository root, build a precision pinch and inspect the pads from
the thumb side.

```sh
uv run cad build examples/humanoid_hand/model.py --param pose=pinch --timeout 120
uv run cad render examples/humanoid_hand/model.py --param pose=pinch --preset left --output pinch_side.png --timeout 120
```

The default is `open`. Use `fist`, `pinch` (thumb to index), or `opposition`
(thumb to ring) with the same parameter or call `hand.solve_pose("fist")`
inside a build context. The model checks all pairs for interference and
0.035 mm minimum separation in the selected pose. The acceptance test
checks all four discrete poses. Motion between them is unverified.

The BOM uses 6061 aluminum, 304 stainless hardware and TPU 95A pads.
The 0.035 mm pin retention gaps and 0.06 mm bond lines allow for unmodeled
compound and adhesive. Moving journals have 0.24 mm nominal radial clearance.
Mass excludes cable drives, liners, adhesives and forearm hardware.
