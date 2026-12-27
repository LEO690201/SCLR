# Visualization utilities

These optional scripts render method comparisons from exported frame and
trajectory arrays. They are separate from the quantitative evaluation path.

`build_source.py` reads a visualization pack selected by `VIZ2_PACK` and
creates per-method videos, keyframes, and a manifest. `compose_grid.py`
assembles rendered videos into a comparison grid. The two frame preparation
scripts reproduce the input resizing used by 4RC and Any4D, while
`render_track2d.py` draws image-space query tracks.

The scripts expect model outputs and source frames to be prepared separately;
they do not download datasets or checkpoints. Run a script with `--help` for
its command-line options where available.
