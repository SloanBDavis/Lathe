# Involute Spur Gear

Cut a standard 20° pressure-angle spur gear centered on Z with `z` 20
teeth and `module` 2. Use pitch diameter z × module, addendum one module,
dedendum 1.25 modules and half circular pitch tooth thickness at pitch.
Generate involute flanks from the base circle to the tip, joining the
roots radially below the base circle. Use circular tip and root lands,
no backlash, and center one tooth on +X.

Extrude from Z=0 to `face_width` 10 with a plain concentric through
bore of `bore_diameter` 12.

Use millimeters and return one closed solid. Expose the named dimensions in `PARAMS`.
