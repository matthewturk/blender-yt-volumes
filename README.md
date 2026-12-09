# yt-volumes

A Blender add-on that renders flagged objects with
[yt_idv](https://github.com/yt-project/yt_idv), the GPU volume renderer for
[yt](https://yt-project.org) datasets, inside a Cycles or EEVEE render. The
volume is depth-clipped against the render's Z pass and composited back in on
F12 or animation render, so Blender geometry and simulation data share one
camera and occlude each other correctly. It handles deeply nested AMR data past
float32's precision, spherical data, time series, and yt transfer functions,
interactively in Blender or in batch from a config file. A companion Blender
extension, Deep Zoom (`extensions/deep_zoom`), authors camera paths through
deep hierarchies.

**NOTE**: Much of this was written with Claude!  That being said, the
underlying yt and yt_idv are generally (but not totally!) AI-free.

**Platforms:** Blender 5.2 or later on Linux x64, with a GPU driver that
provides EGL (NVIDIA, AMD or Intel). macOS arm64 support is **beta**: yt_idv
draws with macOS's own OpenGL (CGL) on the GPU, falling back to Mesa's EGL
(see [installing](docs/installing-in-blender.md#macos-beta)). Windows is
untested.

## Installing

Download `yt_volumes-<version>-linux_x64.zip` or
`yt_volumes-<version>-macos_arm64.zip` (and, for authoring deep camera
paths, `deep_zoom-<version>.zip`) from the
[releases page](https://github.com/matthewturk/blender-yt-volumes/releases),
then in Blender use Edit > Preferences > Get Extensions > Install from Disk.
yt, yt_idv and their dependencies are bundled; Blender's own numpy is used.

[docs/installing-in-blender.md](docs/installing-in-blender.md) covers the
other routes: installing yt and yt_idv into a venv or Blender's own Python
and using the add-on from this checkout, or building the extension zips
yourself. Installed as an extension, the module is
`bl_ext.user_default.yt_volumes`; don't also enable a classic install of it.

The add-on's preferences hold only the **Working Directory** (per-frame EXR
intermediates; default: the system temp directory) and **Verbose Logging**.

## Quick start in Blender

1. Delete the default cube: it fills exactly the box the volume will occupy,
   so it hides the volume completely. Then in the 3D viewport, **Add > yt
   Volume**. That makes a flagged Empty-Cube with a Geometry Nodes transfer
   function on it.
2. In Object Properties > **Volume Override**, set the **Dataset Path** to
   anything `yt.load` reads, or to a yt_idv scene (`.zip`). With no path it
   renders yt's IsolatedGalaxy sample, which needs Blender's Allow Online
   Access on for the first download.
3. Press **F12**. The add-on takes over F12 and Ctrl+F12, renders the scene,
   renders the volume with yt_idv from the same camera, clipped by the
   scene's geometry, and composites the two.

The **Renderer** in that panel picks how the volume looks:

- **Maximum Intensity Projection**, **Maximum Intensity, Value-Driven
  Alpha** (opacity rising with the value) and **Projective Integration**
  (line-of-sight integration), each with a colormap;
- **Geometry Nodes Transfer Function**, **yt Layers** and **yt Transfer
  Function**, which color and fade the data by value: see
  [docs/transfer-functions.md](docs/transfer-functions.md);
- **Debug: Depth x Constant** (`SAMPLE_CONSTANT`), which needs no yt_idv.

The look is saved on the object in the .blend.

Any flagged Empty-Cube works the same way (an Empty-Sphere for spherical
data). The field defaults to density; set another with the extra custom param
`yt_idv_field` (e.g. `gas, temperature`).

## Volumes in the viewport
**Show in Viewport** (Volume Override panel, yt_idv modes) draws that volume
over each 3D viewport, rendered with yt_idv from the viewport's own view. It
re-renders a moment after the view, the frame or the scene (a volume's look,
its transfer-function nodes, geometry) changes, at **Viewport Resolution**
times the viewport's size and at most **Viewport Samples per Cell** (default
4; F12 keeps each volume's own, 16 for the yt modes). It shares F12's loaded data, so turning it on loads the data once
(Blender is unresponsive meanwhile) and F12 after that doesn't load it again.
Before either loads data, a dialog names the dataset and asks to confirm; a
file saved with Show in Viewport on doesn't load until you turn it on again.
Batch renders (`render_volume`, `render_series`) never ask.
A viewport leaves the volume out wherever Blender would hide the object there
(its eye, Disable in Viewports, a hidden collection, local view) and in
Wireframe shading. Renders leave out volumes with Disable in Renders (the
camera icon) on, or in a collection that is excluded or disabled in renders.
Scene geometry occludes the volume as in F12: the viewport's depth buffer
clips yt_idv's rays. Solid and Material Preview shading draw geometry into
it; a Rendered viewport may not. Camera shift and panning in camera view
are followed; orthographic views aren't supported yet.

## Exploring in a yt_idv window
**Open yt_idv Viewer** (Volume Override panel, yt_idv modes) opens yt_idv's
own window on the volume's data, with its current look, starting from the
scene camera's view. Drag to orbit and scroll to move in. Cameras pass between
the two on request: **Enter** in the window moves the scene camera to its
view, so F12 renders what the window shows, and **Send Camera to yt_idv**
(Volume Override panel, while the window is open) moves the window to the
scene camera and its current zoom, including Deep Zoom's. Syncing on request,
not continuously, keeps an animated or constrained Blender camera from
pulling the window back while you orbit.

Zooms and Deep Zoom shot space are registered as F12 registers them; as you
scroll in, the window refits its model space around the camera, so it keeps
float32 precision at any depth. Scrolling only moves the camera: the zoom
stays the volume's or Deep Zoom's. The window runs as a separate process with
Blender's Python, so it loads its own copy of the data (on the GPU too). Not
yet: changing the look from the window (yt_idv's controls need imgui, which
doesn't build for Python 3.13) and the field of view, which stays the scene
camera's.

## Cycles or EEVEE
Pass 1 (the scene's beauty and Z pass) renders with the scene's engine,
Cycles or EEVEE; the volume always comes from yt_idv, so it looks the same
either way. What can differ:

- **Requirements.** On Linux, EEVEE needs Blender's **Vulkan** GPU backend
  (Preferences > System > GPU Backend, then restart; `blender -b
  --gpu-backend vulkan` in batch). Under OpenGL, EEVEE's GL context and
  yt_idv's EGL context can't share a process, and the render stops with an
  error saying so. Cycles works under either backend. On macOS Blender runs
  on Metal, which doesn't conflict with yt_idv.
- **The geometry, not the volume.** EEVEE rasterizes: shadows, reflections,
  refraction and indirect light are approximations, so meshes, lights and
  materials look different, as in any EEVEE vs Cycles comparison. Nothing
  refracts or casts shadows onto the volume in either engine (see "Known
  limitations").
- **Depth clipping.** With perspective cameras EEVEE's Z pass matches
  Cycles' (planar depth, 1e10 where nothing is hit, values within about
  1e-5 relative), so the volume cuts into geometry in the same place. Measured
  on `examples/simple.blend` with the PopII scene: mean RGB difference
  0.06/255, with differences only along the sphere's silhouette.
- **Panoramic cameras.** EEVEE renders equirectangular panoramas, but its
  depth differs from the exact panorama depth by a median 0.4% and up to a
  few percent, and silhouettes shift by a pixel. The volume's clip can be
  visibly off near occluders, so the add-on warns; use Cycles for panoramas.
- **Settings.** `blender.samples` sets EEVEE's render samples; `device` and
  the OptiX denoiser are Cycles-only. Cycles' persistent-data cache (and the
  care taken not to invalidate it) doesn't apply to EEVEE.

For faster renders and less GPU memory, see
[docs/render-speed.md](docs/render-speed.md). For meshes or imported models
alongside the volume, see [docs/adding-models.md](docs/adding-models.md).

## Batch rendering from a config file
`render_volume` renders a yt dataset into an existing `.blend` without a
custom harness: one TOML file names the dataset (plus optional subset), the
`.blend` file, the Empty-Cube object to replace, and the look.

```
PYTHONPATH= uv run --group ytidv python -m yt_volumes.render_volume examples/render_volume.toml
PYTHONPATH= uv run --group ytidv python -m yt_volumes.render_volume \
    --sample IsolatedGalaxy --blend scene.blend --volume "Volume 1" --frames 1-10 \
    --set data.subset.kind='"sphere"' --set data.subset.radius='[20, "kpc"]'
```

`examples/render_volume.toml` documents every key. Options override the
file, `--set section.key=value` reaches any key (values parse as TOML), and
`--check` prints the merged config without rendering. `[render]` keys
override the volume's own settings in the `.blend`; with no `[render]` the
`.blend` renders exactly as authored in the GUI. Each run gets its own
temporary `work_dir` unless one is set, so concurrent runs don't collide.
`blender.engine = "BLENDER_EEVEE"` renders with EEVEE (see "Cycles or EEVEE";
run Blender with `-b --gpu-backend vulkan`).

## Animating a dataset series
`render_series` drives `render_volume` over a time series. The config is the
same, except `[data]` names a `series` (glob or list of paths) or a
`simulation` (`yt.load_simulation` parameter file and code), and `[time]`
maps frames to outputs: by simulation time or by output index, with optional
`[frame, time]` keyframes to stretch or hold. `examples/render_series.toml`
has the details.

```
PYTHONPATH= uv run --group ytidv python -m yt_volumes.render_series examples/render_series.toml --dry-run
```

Consecutive frames that show the same output form a segment, and each segment
runs as its own `render_volume` process, so a crash loses only that segment
and each dataset's memory is returned when its segment ends. Inside Blender
(`blender -b --python-expr "from yt_volumes.render_series import main; main()"
-- series.toml`) segments run as `blender -b`, inheriting `--gpu-backend` and
`--online-mode`/`--offline-mode`. Each segment's resolved config is saved under
`<output dir>/.render_series/`, so one segment can be rerun by hand;
`--skip-existing` resumes an interrupted run. `cmap_range = "first_last"`
auto-scales one probe frame each of the first and last output and
interpolates the colormap range between them over the frames, so colors
change smoothly as structure forms instead of pumping between outputs or
saturating against the first output's range (`"first"` pins that, and a
`[[frame, min, max], ...]` curve sets it by hand). yt_idv colormaps are
log-scaled by default, so set `cmap_interpolation = "log"`; linear
interpolation keeps the min near the first output's for most of the run. A
resumed run reuses the saved range. A `[data.subset]` is re-evaluated per output (a `"max"`
center can jump between outputs), and subset scaling follows each output's
blocks, so the stretch can change between segments.

## Rendering a subset of a dataset
A volume provider can pass any yt data object to `add_scene` -- `ds.region`,
`ds.sphere`, `ds.cut_region` -- and the Blender volume box still maps to
yt_idv's unitary `[0, 1]^3`. Unscaled, the subset sits at its true position and
size inside that cube, so it looks small. `yt_idv_renderer.
scale_scene_to_subset(scene)` stretches the scene so the
subset's longest axis fills the cube, starting at its origin corner; shorter
axes leave empty space at their high end. It leaves full-domain scenes alone.
`scripts/headless/scene_setup.py`'s `SUBSET_HALF_WIDTH_KPC`/`SCALE_SUBSET` show both.

The stretch uses the data object's own bounding box; grid blocks that stick
out past it are masked off by yt_idv's selector bitmap. Projection values
also grow by the stretch factor, so fixed colormap ranges
from an unscaled run don't carry over.

## Deep zooms past float32
Moving a Blender camera toward a tiny feature normally stops working around
1e-6 of the box: Blender holds positions in float32, and next to an ordinary
world offset there is no room left for the camera's offset from the target.
The volume object's **Zoom Target** (`"max"` or `"x, y, z"` in unitary
coordinates, a string so it keeps float64 precision) anchors two ways around
it; `[zoom]` in a config sets it.

- **Magnify** (`examples/deep_zoom.toml`, built by
  `examples/make_deep_zoom_blend.py`): the camera moves at ordinary scales
  and **Zoom Level** (a power of 10, animatable; `level` in `[zoom]` is a
  `[[frame, level], ...]` curve) magnifies the data about the target. Cycles
  objects don't magnify with it.
- **Fly**: put the target at the world origin, where float32 keeps its
  relative precision at any scale, and fly the camera in for real. With the
  target at the origin Blender holds the camera to ~1e-7 of its distance at
  1e-10 box widths; parented 1 unit away, it is 1.5% off at 1e-6 and lost by
  1e-8. Cycles objects near the target stay registered with the data, though
  Blender clips them closer than 1e-6 world units to the camera.

While zoomed, **Limit Zoom Depth** (on by default) ends rays at **Zoom Depth**
(default 2) times the camera's distance to the target, a little past it, so the
sparse gas filling the rest of the box behind it doesn't haze the view.

Either way the worker rescales yt_idv each frame so the camera is about one
unit from the target in model space, and maps world to model coordinates
relative to the target in float64. `examples/make_flythrough_blend.py` turns
`flythrough_densest.py`'s camera paths into either kind of scene (`--fly`).

`docs/zoom-movies.md` is a recipe for a zoom movie with yt Layers: fixed
layers, fading the shells the camera passes, and calibrating Ray Length as the
exposure.

## The Deep Zoom extension
`extensions/deep_zoom` is a self-contained Blender extension for designing
camera paths through deeply nested data. It works in shot space, a float64
anchor at the world origin plus an animatable zoom, so the camera stays at
ordinary sizes at any depth. It provides shots, a grid map of the AMR
hierarchy, re-anchor and rescale cuts, a path check that says where they're
needed, and float64 path export. See its README. This renderer picks up its
scene settings automatically; `examples/deep_zoom_shots.toml` renders a
two-shot dive into DeeplyNestedZoom authored by
`examples/make_deep_zoom_shots_blend.py`.

## Spherical data
For a dataset in yt's spherical geometry, flag an **Empty with Display Type
'Sphere'** instead of a cube. yt_idv draws spherical data in cartesian
coordinates scaled by the domain's outer radius, so the Empty's radius is the
data's outer edge (not necessarily the planet's surface), its local +z is the
pole (theta = 0) and its local +x is longitude 0 (phi = 0). Keep its scale
uniform. Zoom and subset scaling don't apply: yt_idv can't rescale spherical
data.

`examples/spherical_earth.toml` renders a synthetic mantle with plumes under
Hawaii, Iceland and Reunion (`examples/spherical_earth.py`), inside a globe
built by `examples/make_earth_blend.py`: an opaque core, a graticule and rings
at the hotspots, all Cycles geometry the volume is depth-clipped against. It
loads the dataset with `data.loader`, which names any `"module:function"` or
`"file.py:function"` that returns a yt dataset.

## Stereoscopic renders
With Output Properties > Stereoscopy on in Stereo 3D mode, each eye is
rendered separately: the volumes are rendered from that eye's camera, clipped
against that eye's depth, and composited onto that eye's image, so the output is
whatever Stereoscopy is set to write (individual images, anaglyph,
side-by-side). The eye cameras follow the camera's Stereoscopy settings
(interocular and convergence distance, Off-Axis, Parallel or Toe-in, pivot), and
match where Cycles draws each eye to under a pixel. The second eye reuses the
first eye's Auto Exposure, so the pair matches. Each eye costs a full volume
render. Multi-View mode isn't supported.

## Panoramic cameras
yt_idv modes render panoramic cameras of every type (equirectangular, the
fisheyes, mirror ball, central cylindrical, cubemap faces), with all of their
settings, from inside the data or outside it. The add-on computes every
pixel's ray as Cycles does (ported from Cycles' camera code, and tested
against rays Cycles renders), and yt_idv marches exactly those rays. The
table is rebuilt only when the lens, its stereo settings or the resolution
change. With spherical stereo each eye's rays start at their own eye
positions, so pole merging and convergence match Cycles. Depth clipping is
exact in Cycles; EEVEE's panorama depth is approximate (see above). Needs a
yt_idv with the `ray_table` projection. [docs/panoramas.md](docs/panoramas.md)
is a recipe for stereo 360 videos for headsets: camera and stereo settings, a
comfortable camera path, and encoding.

## Scene units per data unit
Each volume keeps `obj["yt_units"]` current, for drivers, Geometry Nodes inputs
and scripts:

- `scene_per_unitary`: scene units per unitary length now, following the
  volume's transform and box, its Zoom Level, or Deep Zoom's zoom and World Scale.
- for each of the panel's **Data Units** (comma-separated yt units, e.g.
  `kpc, pc, Mpc/h, kpccm`): `unitary_in_<unit>` and `scene_per_<unit>`.

A driver reads them with a Single Property variable, e.g.
`["yt_units"]["scene_per_kpc"]`, which needs no Python auto-run. Geometry Nodes can't
read custom properties, so **Units for Geometry Nodes** (beside Data Units)
makes a one-vertex mesh, linked as the volume's Units Object, whose point
attributes hold the same values every frame: Object Info on it, then Sample
Index 0 of a Named Attribute such as `scene_per_kpc`. The data side
is yt's unit registry, recorded when the dataset loads (F12 or the viewport
preview) and saved in the .blend; **Read Units** (the button beside Data Units)
reads it from the dataset's header without loading its data. A yt_idv scene file
carries it as a `dataset` entry in scene.json (yt_idv 0.6.1 and later write
it); for scenes saved without it, `units.add_units_to_scene_file(path, ds)` appends a `dataset.json`
member without rewriting the archive.

### Placing things at unitary positions
The Units Object also carries where unitary coordinates are in the scene right
now: through the volume's transform and subset box, its Zoom Level, or Deep
Zoom. **Units for Geometry Nodes** also adds a **yt Unitary to Scene** node
group: give it the Units Object and a **Unitary** position, and its
**Position** output, in the space of the object the nodes run on, goes
straight into Set Position or Instance on Points; **Scene per Unitary** sizes
things to the data. Positions stay put as you zoom or move the volume.

Geometry Nodes works in float32, which runs out at about 1e-7 of the box. For
deeper zooms give the position in two parts, **Unitary** plus **Unitary Low**,
and the node group keeps float64 precision near the zoom target:

- typed: select the node, then the node editor's sidebar **yt** tab, **Set
  Unitary Position**, and paste `x, y, z` with all its digits;
- from Python, for catalogs: `units.store_unitary_positions(mesh, positions)`
  writes float64 `(n, 3)` positions as point attributes `unitary` and
  `unitary_low`, read with Named Attribute.

A "max" zoom target is placed once a render or the viewport preview has found
it; spherical volumes aren't supported yet.

## Colorbars
**Add Colorbar** (in the Volume Override panel, for any of the three transfer
function modes) makes the
scene's **annotation scene** if it has none, and adds a colorbar of that
volume's transfer function to it. The annotation scene is flat: an
orthographic camera puts x from 0 to 1 across the frame and y from 0 up to
height/width, origin at the bottom left, so you place things by moving them
on z = 0. Open it in another window to lay it out. Renders through the
pipeline (F12, Ctrl+F12, `render_volume`) render it with its own engine
(EEVEE by default) at the main scene's frame and resolution and lay it over
the finished frame; it doesn't appear in the main scene's viewport. An EEVEE
annotation scene needs the main scene's compositor on the GPU (Render
Properties > Performance > Compositor), which yt_idv volumes get only on the
Vulkan or Metal GPU backend; otherwise switch the annotation scene to Cycles. F12 asks
before rendering a setup that would crash.

A colorbar is a mesh object whose **yt Colorbar** modifier draws the
transfer function the volume renders with, whichever mode it is in (Geometry
Nodes, yt Layers or a yt Transfer Function): its colors, with ticks and labels
in log10 of the field across the range the last render fitted (or Min/Max
before one, or with Fit to Data off), and its opacity drawn above. The add-on
writes the transfer function into the modifier's **Table** Image (three rows:
RGB, opacity, log10 value; packed in the .blend) after each volume render and
shortly after you change the look, so the bar follows keyframed looks and
slots mid-blend. The modifier's
inputs set the bar's width and height, the tick spacing (in decades) and
decimals, label size, title, text color, and whether and how (linearly or
over a number of decades) to draw the opacity. The bar starts from the
object's origin, so moving or scaling the object places it. A file made
before this keeps its old **yt Colorbar** group, which reads only a Geometry
Nodes transfer function; delete that group (and its colorbars) and add them
again to get the new one.

## Scale bars and your own annotations
**Add > yt Annotation** (Shift+A in the 3D viewport, or the menu beside the
volume's units object) lists every annotation the add-on ships, under the
scene each goes in: the annotation scene, or the 3D scene at the 3D cursor.
It fills the inputs it recognizes (Volume, Units Object, Unit, Title) from
the active volume, or from the scene's only volume. Objects added from the
same entry share one node group, so changing the group changes them all;
use the modifier's inputs to vary them, or Make Single User to edit one.
The field of view and the starter annotation need the volume's units object
(**Units for Geometry Nodes**).

**yt Field of View** is a labeled scale bar, from the object's origin to
+x. Its **Length** is in **Unit** (any of the volume's Data Units, or
`unitary`) and can be keyframed (right-click > Insert Keyframe); at 0 it
picks a round 1, 2 or 5 × 10ⁿ up to **Auto Max** of the frame.

**yt Annotation** is the starting point for anything else. Unlike the
others, each one gets its own copy of the node tree to edit: a dot **Size**
across (in Unit) drawn where the volume is on screen. Open it in a Geometry Nodes editor and change
it. The node doing the work is **yt Annotation View** (Add > Group). Give it
the **Units Object** and a **Unit**, and it answers, for the volume's zoom
target or middle, or for any main-scene **Point** with **Use Point** on:

| Output | |
|---|---|
| Screen Position | where the point is on the frame, in this object's space: plug it into a Transform's Translation or Set Position |
| Frame per Unit | on-frame length of one Unit at the point's depth: multiply a length in Unit by it to size a grid, circle or bar |
| Frame Width | the frame's width in Unit at that depth, e.g. for a Value to String label |
| Depth | distance along the camera's view axis, in scene units |
| Scene per Unit | scene units per Unit |
| In Front | the point is in front of the camera: switch geometry off when it isn't |

For a point, use an Object Info's Location from the main scene (Object Info
reads other scenes' objects). For a box framing the next 10 kpc of a
dive, for example: a Quadrilateral (curve) 10 × Frame per Unit wide and
high, Curve to Mesh with a small Curve Circle as its profile to give the
outline a width, then a Transform translated by Screen Position. Sizes are
estimates at the point's depth: in perspective, nearer things look bigger.

The annotation scene renders faces, not bare edges or curves, so turn curves
into meshes (Fill Curve, or Curve to Mesh with a profile). To color
geometry, store a color in the `yt_annotation_color` attribute and set the
**yt Annotation** material, or use any emission material. The raw values
live on the units object's one vertex, read with Object Info, then Sample
Index 0 of a Named Attribute: `camera_to_world` (matrix),
`frame_width_per_depth` and `frame_width_ortho` (the frame's width is
`depth × per_depth + ortho`), `frame_shift` and `frame_height` (in frame
widths), `view_center`, and `scene_per_<unit>`.

## Probes: per-frame analysis plots
A **probe** is a Sphere Empty that runs a yt analysis on the data inside it.
**Add > yt Annotation** offers three kinds, each placed at the 3D cursor for
the active volume with an annotation showing it in the annotation scene:

- **Probe: Phase Diagram**: a phase diagram in a **yt Image Panel**, with a
  colorbar.
- **Probe: Time History**: one value over the frames in a **yt Line Panel**,
  with a cursor at the current frame.
- **Probe: Values**: one value as text in a **yt Probe Label**, e.g.
  `temperature = 1.23e4 K`.

Move or scale the Empty, and keyframe its Size or scale to animate it.
Panels draw a **Callout** (a ring around the probe's sphere and a line to the
panel) when they have the volume's units object (Units for Geometry Nodes).

Renders run probes after the volumes, before the annotation scene. A probe
runs again only when its sphere, the dataset (or the `ds` a time-varying
loader returns), its analysis or its parameters change (**Update**: On
Change), on every frame (Every Frame), or only from **Update Probe**
(Manual). It needs its volume rendered once in the session, which loads the
dataset. Spherical data isn't supported yet.

The builtin analyses, set as the probe's Analysis with Parameters:

- `yt_volumes.probe_analysis:phase_plot` (the default): log10 of `z_field`
  (default `gas, mass`) binned over log `x_field` (`gas, density`) and log
  `y_field` (`gas, temperature`), with an optional `weight_field`, and
  `x_bins`/`y_bins` (64). It fits its axis and color ranges on the first run
  and keeps them, so a growing sphere leaves out data outside them; **Reset
  Fitted Ranges** refits, and `fit = every` refits every run (the axes then
  move). For a series, fix them instead: `x_range` and `y_range` (`low,
  high` in the fields' units) and `value_range` (log10); `z_units` sets
  the binned field's units (e.g. `Msun`).
- `yt_volumes.probe_analysis:quantities`: one value per field in `fields`
  (`;`-separated, default `gas, density; gas, temperature`), the `stat`
  (`mean`, weighted by `weight_field`, default `gas, mass`, or `none`;
  `sum`, `min`, `max`), named by the field (`temperature`), in the field's
  units or those in `units` (`;`-separated, e.g. `Msun`).
- `yt_volumes.probe_analysis:history`: one of another analysis's values
  (`of`, default `quantities`; `quantity`, default its first) against `x`,
  `frame` or `time` (in `time_units`, default `Myr`), log10 unless `log =
  false`. Each run adds a point. `x_range` and `y_range` (`low, high`) fix
  the axes so they don't move as points arrive; Time History probes start
  with `x_range` set to the scene's frame range. Other parameters go to the
  inner analysis.

### Probe values in drivers and annotations
An analysis's values are put on the probe as `obj["yt_values"]`, and its
panel shows them under Values. A driver reads one with a Single Property
variable, e.g. `["yt_values"]["temperature"]`, to drive a light, a
material, the camera or a transfer function. Probes run after the main
scene renders, so a main-scene driver would see the previous run's values:
**Bake Values** runs the probe over the scene's frame range and keyframes its
values, so each frame has its own before it renders. Drivers in the
annotation scene see the current frame's values without baking.

An annotation linked to a probe (its **Probe** input, or its **Image**
input showing the probe's Image) gets each of the probe's values and `meta`
entries in its input of the same name. One with a **Quantity** input also
gets that value in **Value** and its units in **Units**, which is how **yt
Probe Label** works.

`render_series` carries each probe's saved state from one segment to the
next, so a time history spans the whole series; it's kept in
`.render_series/probe_state.json` for resumed runs.

### Time labels
**yt Time Label** shows the dataset's time in its **Time Unit** (`s`, `yr`,
`kyr`, `Myr` or `Gyr`) or, with **Redshift**, its redshift. It reads the
volume's units object, which carries `time_in_<unit>` and, for cosmological
data, `redshift` once the dataset has loaded (also in `obj["yt_units"]` for
drivers). In `render_series` it follows each output.

### Your own analysis
An analysis is a `"module:function"` taking a `probe_analysis.ProbeContext`
(`ds`, `sphere`, `center`, `radius`, `frame`, `params`, and `state`, a dict
saved with the probe) and returning a `ProbeResult`:

- `values`: `(h, w)` with row 0 at the bottom and NaN for empty pixels (or
  `(h, w, 4)` RGBA), or None for no Image. yt Image Panel colors R from
  Value Min to Value Max with viridis and leaves out pixels with alpha below
  0.5; yt Line Panel reads a one-row Image with x in R and y in G.
- `scalars`: `{name: float}`, put in `obj["yt_values"]`.
- `meta`: set on the Image as custom properties and on linked annotations'
  inputs of the same name (**Value Min**, **X Title**, **Value Title**, ...).

Panel ticks are round steps when **Ticks Every** is 0, with as many decimals
as the step needs.

## Examples

Each script's docstring has the commands.

| | |
|---|---|
| `examples/render_volume.toml`, `render_series.toml` | a dataset or a time series into an existing .blend |
| `examples/popii_dive.toml` + `make_deep_zoom_shots_blend.py` | a saved yt_idv scene, a two-shot dive authored with Deep Zoom, yt shells |
| `examples/deep_zoom_shots.toml`, `deep_zoom_shots_tf.toml` | the same for the DeeplyNestedZoom sample, 12 decades |
| `examples/deep_zoom.toml` + `make_deep_zoom_blend.py` | a 12-decade dive with the volume's own zoom target/level |
| `examples/spherical_earth.toml`, `earth_spin.toml` + `make_earth_blend.py` | spherical data in an Empty-Sphere; time-varying |
| `examples/make_flythrough_blend.py` | a `flythrough_densest.py` path as a Deep Zoom scene |
| `examples/shells_tf.py` | yt transfer functions that follow the camera |
| `examples/cosmology_halos.toml` + `make_cosmology_halos_blend.py` | an Enzo cosmology run in physical time with yt_astro_analysis halos as spheres (needs `yt_astro_analysis`) |

## Smooth Surface Edges
The Z pass holds one depth per pixel, so the volume is either clipped at a
surface or not in each pixel. Along a surface's outline that leaves a
stair-step against the antialiased surface, and behind a material that
mixes in a Transparent BSDF, EEVEE's default **Dithered** render method
writes the surface's depth for a random share of pixels, so the volume
behind it comes out speckled.

**Smooth Surface Edges** (in the Volume Override panel; a scene setting,
`smooth_edges` under `[blender]` in a config) adds a Cryptomatte object pass
to the render. Cryptomatte is accumulated over every sample, so it says how
much of each pixel an object covers. Wherever a pixel's neighbours span two
depths, the volume is blended between its values in front of and behind the
nearer surface by that coverage. Outlines then match a supersampled render,
and the volume behind a dithered surface shows through by the surface's
opacity. It costs a fraction of a second per 1080p frame (the extra pass
and the blend); the volume isn't rendered again.

It takes the volume from neighbouring pixels up to 3 pixels away, so a volume
that changes sharply within that distance is blurred slightly along
outlines. A **Blended** material writes no depth at all, so the volume always
draws over it, with or without this setting.

## Provenance
Every frame the pipeline renders records how it was made: each volume's
dataset (path, name, time and redshift, the data object rendered), field,
renderer mode, full look with a short hash of it, fitted colormap range and
zoom; the camera of each view; the engine and samples; Blender, yt-volumes,
yt and yt_idv versions; and, from `render_volume`/`render_series`, the config
file's path and its fully merged contents.

- PNG outputs carry the full record as a compressed `yt_volumes:provenance`
  text chunk. Read it with `yt_volumes.provenance.read("frame_0001.png")`.
- Every format (and Image > Save As after F12) gets a short JSON summary in
  the **Note** metadata: per volume the dataset, field, mode, look hash and
  colormap range, plus the hash of the full record. It's left out when
  Metadata > Burn Into Image is on, or when the scene has its own Note.
- **Provenance Sidecar JSON** also writes the full record beside each
  output, as `frame_0001.provenance.json`.

Both settings are beside Smooth Surface Edges in the Volume Override panel,
and `blender.provenance` / `blender.provenance_sidecar` in a config.
Provenance is on by default; the sidecar is off.

## Known limitations

- Only one depth per pixel reaches yt_idv, so a semi-transparent surface
  either hides the volume behind it or doesn't, per pixel; the volume can't
  show partly through it. Opaque surfaces, including ones inside a volume,
  clip it correctly.
- Two volumes that overlap in depth are layered as whole objects, farthest
  first, not blended along each ray.
- No lighting or shadows pass between Blender and the volume: the volume is
  self-emissive, and it doesn't cast shadows or light onto geometry.
- The viewport preview doesn't support orthographic views. Motion blur
  isn't matched.

## Development

Needs Python 3.13 (the pip `bpy` module the tests and batch renders use is
Blender 5.2's), [uv](https://docs.astral.sh/uv/), and on Linux a GPU
driver with EGL. Run
commands with `PYTHONPATH` unset.

```
git clone https://github.com/matthewturk/blender-yt-volumes.git && cd blender-yt-volumes
PYTHONPATH= uv sync --group ytidv       # the add-on, bpy, yt, yt_idv
PYTHONPATH= uv run --group ytidv pytest -q
PYTHONPATH= uv run --group ytidv python examples/make_simple_blend.py examples/simple.blend
PYTHONPATH= uv run --group ytidv python -m yt_volumes.render_volume \
    examples/render_volume.toml --frames 1 --set blender.device='"CUDA"' --online
```

That renders frame 1 of `examples/render_volume.toml`, a 50 kpc region of
yt's HiresIsolatedGalaxy sample, into the simple scene, to
`renders/frame_0001.png`. Set `blender.device` to `OPTIX`, `CUDA`, `HIP` or
`CPU` for your GPU. `--online` lets yt download the sample on first use.

To use this checkout in a real Blender, symlink `src/yt_volumes/` into its
add-ons directory and make yt and yt_idv importable there (see the install
guide). The pip `bpy` and your Blender are different builds; the tests
exercise only Blender 5's compositor API.

- `scripts/headless/render_headless.py` renders a `.blend` through the
  add-on and real yt_idv; edit `scene_setup.py` beside it for the dataset
  and look. `RENDER_START_FRAME`/`RENDER_END_FRAME` limit the frames.
- `scripts/verify_zpass.py`, `verify_camera_projection.py` and
  `verify_pano_equirect.py` measure Blender's Z-pass and camera conventions
  on real Cycles renders and write the `*_results.json` beside them.
- `scripts/build_extension.sh` builds the extension zips;
  `.github/workflows/release.yml` runs it for every `v*` tag.

### The bundled annotation nodes

The annotation node groups and materials ship in
`src/yt_volumes/assets/annotations.blend`, and the add-on appends them from
there. That file is built by [nodebpy](https://bradyajohnston.github.io/nodebpy)
from the Python sources in `assets/annotations/`, one module per node group
or material. The sources are what you edit, review and commit; the built
`.blend` and its menu index aren't in git. Run `scripts/build_annotations.sh`
after a checkout to use the add-on from `src/` (the tests build it
themselves, and it only rebuilds when the sources changed).

To add or change an annotation:

1. Build its node group in a working `.blend`, with nodes Blender 5.2 has
   (the oldest Blender the add-on supports; nodebpy 520 is its). To reuse
   yt Annotation View or the yt Annotation material, or to change a shipped
   group, append it from `annotations.blend`.
2. Mark the group as an asset and, in the Asset Browser's metadata, give it
   a description (the menu's tooltip) and one tag: `Annotation Scene` or
   `3D Scene`. Groups with neither are helpers, shipped but not in the menu.
   Name inputs Volume, Units Object, Unit or Title to have them filled in,
   and Probe for an annotation about a probe (see "Probe values in drivers
   and annotations" for the inputs a probe fills).
3. Save, and run `scripts/export_annotations.sh my_work.blend`. It exports
   every asset in the file (or only those named after it), rebuilds
   `annotations.blend`, checks the round trip, and rewrites the menu's
   index, `annotations.json`. Commit what changed under
   `assets/annotations/`. With `--dry-run` first, it shows the source
   changes it would make and writes nothing. Either way it lists the assets
   it found and the groups in use that aren't marked as assets (skipped),
   and warns of groups without a scene tag that no other group uses, which
   nobody could add. Object references, such as a Units Object input's
   default, are cleared on the way out, since the library can't hold your
   file's objects; Add yt Annotation fills Volume and Units Object in.

The tools run in an isolated environment from the `assets` dependency
group, e.g. `PYTHONPATH= uv run --isolated --only-group assets nodebpy check`.
Text nodes need Blender's built-in font, which the build appends from
`assets/resources.blend`. `build_extension.sh` runs `check` and always
builds the `.blend` and the index fresh for the release.

[docs/architecture.md](docs/architecture.md) describes the two-pass pipeline
and the renderer contract.

```
src/yt_volumes/
    __init__.py            bl_info, register()/unregister()
    properties.py          per-object flag, Dataset Path, zoom target/level, UI panel
    operators.py           two-pass render orchestration, preferences, F12 takeover
    yt_idv_renderer.py     the yt_idv renderer: registration, zoom/shot space, depth clip, modes
    render_volume.py       batch rendering from a TOML config
    render_series.py       batch rendering of a time series
    external_render.py     the renderer interface contract (dataclasses)
    compositor_build.py    compositor graphs for the two passes
    edge_blend.py          Smooth Surface Edges: blending the volume by Cryptomatte coverage
    viewport_preview.py    Show in Viewport
    viewer.py, viewer_main.py, viewer_link.py   the yt_idv viewer window
    transfer_function_nodes.py, tf_plot.py      the Geometry Nodes transfer function, its plot
    units.py               scene units per data unit
    annotations.py         the annotation scene, Add > yt Annotation
    annotation_library.py  the bundled annotations.blend and its menu index
    scene_sync.py, change_tracking.py, handlers.py, sample_renderers.py, ...
assets/annotations/        nodebpy sources of the bundled annotation nodes
extensions/deep_zoom/      the Deep Zoom authoring extension (see its README)
examples/                  configs and scene builders
scripts/                   verification tools, the headless driver, the extension build
tests/                     pytest suite
```

## License

GPL-3.0-or-later (see `LICENSE`), as Blender requires of add-ons; this covers
yt-volumes and Deep Zoom. The extension zips from `scripts/build_extension.sh`
also bundle yt, yt_idv and their dependencies, which keep their own
(GPL-compatible, mostly BSD) licenses, included in each wheel.
