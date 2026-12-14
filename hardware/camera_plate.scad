// Camera plate for the Genmitsu 3030-PROVer MAX Z slider.
// Bolts on where the spindle holder goes, with 4x M4 screws into its two
// 10 x 36 end faces. The back face (z = 0) sits against the Z slider; a
// 1/4"-20 tripod screw sticks out of the front face for a mini ball head.
// Units: mm. Print flat (56 x 36 on the bed), either face down, no supports:
// the slicer bridges the pocket ceilings.

// --- Plate ---
plate_w   = 56;   // along machine X (gantry direction)
plate_h   = 36;   // along machine Z (up/down)
thickness = 10;

// --- M4 mounting holes: 2 in each 10 x 36 end face, screws come in from the sides ---
m4_spacing = 24.5;          // centre-to-centre, vertical (measured)
m4_z       = thickness / 2; // centred in the plate thickness
m4_pilot_d = 3.4;           // 3.4 = the M4 screw cuts its own thread in the plastic;
                            // 5.6 = for an M4 heat-set insert instead
m4_depth   = 18;            // as long as the stock M4x18, so a screw can't bottom out

// --- Tripod mount: 1/4"-20 UNC, the camera standard (NOT M6) ---
tripod_hole_d   = 6.8;   // 1/4" = 6.35, +clearance
tripod_hex_af   = 11.5;  // 1/4" hex head / nut is 7/16" = 11.1 across flats
tripod_hex_deep = 5.8;   // 1/4" nut is 5.6 thick; hex bolt head is ~4.4

$fn = 48;

// A cylinder with $fn = 6 is sized across the corners; convert from across-flats.
module hex_pocket(af, depth) {
    cylinder(d = af / cos(30), h = depth, $fn = 6);
}

difference() {
    linear_extrude(height = thickness)
        square([plate_w, plate_h], center = true);

    // Tripod screw: through hole, hex pocket from the back so the bolt head
    // (or nut) can't turn and sits below the face that touches the slider.
    translate([0, 0, -1])
        cylinder(d = tripod_hole_d, h = thickness + 2);
    translate([0, 0, -0.01])
        hex_pocket(tripod_hex_af, tripod_hex_deep);

    // M4 holes: blind holes into the left and right end faces, along X.
    for (side = [-1, 1], y = [-1, 1])
        translate([side * (plate_w / 2 + 1), y * m4_spacing / 2, m4_z])
            rotate([0, -side * 90, 0])
                cylinder(d = m4_pilot_d, h = m4_depth + 1);
}
