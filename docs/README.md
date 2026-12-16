# docs

Notes, research and pictures that go with [boardscan](../README.md). The main README covers
what you need and how to run a scan; these go deeper.

## The machine

- [machine.md](machine.md): the Genmitsu 3030-PROVer MAX, its spec sheet, factory GRBL settings (`$$`) and firmware quirks.

## From scans to a board model

- [board_check.md](board_check.md): the traced KiCad board checked against the scans, part by part (`board_check.py`).
- [probing.md](probing.md): a plan for measuring the nets the photos can't show, with a probe on the CNC: test points, fiducials, touch counts and time (`probe_plan.py`).
- [kicad.md](kicad.md): from the scans to one KiCad board and a first schematic (`board2kicad.py`, `board2sch.py`), with what the copper can and can't tell, and inferred connections.

- [registration.md](registration.md): the board outline, holes and vias on each side, and how the back maps onto the front (`register_sides.py`, `find_holes.py`).
- [parts.md](parts.md): finding the parts on each side, their KiCad footprints and printed designators (`find_parts.py`, `footprints.py`).
- [copper.md](copper.md): the copper seen on the two outer layers (traces, pads, vias) and how it joins into partial nets (`find_copper.py`).

## Research

- [research/prior-art.md](research/prior-art.md): existing CNC and microscope scanning projects, tile stitchers and focus-stacking tools, and what they could replace here.
- [research/image-quality.md](research/image-quality.md): measuring image quality, removing dust, sharpening at f/15 effective, and seamless gigapixel mosaics.
- [research/pcb-reverse-engineering.md](research/pcb-reverse-engineering.md): from board scans to KiCad, the tools, papers and what is realistic for a graphics card.
- [research/stylus-finger.md](research/stylus-finger.md): an idea for a spring-mounted stylus on the CNC that taps and scrolls a touchscreen.

## Log

- [log/2026-12-15-image-quality.md](log/2026-12-15-image-quality.md): a night of image-quality work on the back-side scan (brightness steps, overlap, focus-stack, dust, colour, sharpening), with measurements.
- [log/2026-12-16-scans-to-kicad.md](log/2026-12-16-scans-to-kicad.md): a night of turning the two scans into a KiCad board: what came out, what was learnt, and what it would take to get the real nets.

## Pictures

- [board.jpg](board.jpg): the stitched back of the sample graphics card on a plain grey background (top of the main README).
- [board_front.jpg](board_front.jpg): its front, the same way.
- [focus_stack.jpg](focus_stack.jpg): the same capacitor from one focus height and from a 4-height focus stack (main README).
- [img/](img/): pictures for the notes; `log_2026-12-15_*.jpg` belong to the 2026-12-15 log.
