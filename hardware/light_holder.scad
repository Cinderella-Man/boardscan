// Light holder for the 52 mm spindle mount.
// A half ring, 52 mm outside and 30 mm inside, 35 mm tall, that fits the spindle holder's
// 52 mm bore. Units: mm. light_holder.stl is an export of this file (finer circles).

outer_d = 52;   // spindle mount bore
inner_d = 30;
height  = 35;

linear_extrude(height)
difference() {
  circle(d = outer_d);
  circle(d = inner_d);
  translate([0, -50, 0])      // cut away the +X half
    square(100, false);
}
