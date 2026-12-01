# Christmas Village AR

Working notes for the Christmas scene: the idea, what's decided, what exists, and what's left. Update this as things change.

![The Christmas scene rendered by the app](media/christmas/app_snapshot.png)

*The scene as the app renders it today (`--scene christmas --no_camera`). Blender previews of the generated assets are in `media/christmas/village_preview_*.png`.*

## Running it

```bash
make run ARGS="--scene christmas"                 # over the webcam; the village follows your palm
make run ARGS="--scene christmas --no_camera"     # plain background, no webcam needed
# Save one frame to an image and exit (handy for checking layout changes):
./build/MillSpinningGlobe --scene christmas --no_camera --snapshot_path /tmp/village.png
```

Or set `scene: christmas` in `config/config.yaml`. The layout, lighting and track live in `config/christmas.yaml`; edit and rerun, no rebuild needed. Set `tilt_deg: 90` and `spin_deg_per_sec: 0` there for a top-down view while arranging things.

## The idea

A festive village that sits on a printed ArUco marker board on the table, seen through the webcam:

- A snowy village: houses, a chapel, market stalls, an ice rink, a skate park, lamp posts and pine trees.
- Santa's sleigh, pulled by reindeer, circling in the sky above it.
- A toy train running on a track loop around the village.
- A translucent aurora dancing overhead, the moon from the Earth scene, and falling snow.
- Hand tracking kept for interaction (for example, the sleigh follows your palm).

## Decisions so far

| Topic | Decision | Why |
|---|---|---|
| Repo | Same repo as the Earth scene, selected with a `scene: earth \| christmas` config setting | Camera, hand tracking, model loading, shaders and build are all shared |
| Anchor | ArUco markers (already printed), not a plain checkerboard | Keeps tracking when partly covered or out of frame; gives full position and orientation |
| Characters and sleigh | WillowBoxArt Stylized Christmas Pack | Free with credit; covers the organic shapes that are hard to script |
| Village pieces | Generated in Blender by `tools/blender/generate_village.py` | Not in the pack; simple shapes; one script keeps the style consistent and repeatable |
| Look | Stylised, flat colours with gradients, smooth shading and bevels | Matches the pack; reads well at webcam resolution |
| Reindeer and Santa motion | Rigid models with bobbing and banking, no leg animation | The engine has no skeletal animation |
| Centrepiece | The pack's decorated tree in the middle of the plaza, scaled up to about 12 m | Wanted nice and big |
| Train | Scaled up 8x and circling the whole village on a loop built from the modular track kit (a rounded octagon: 8 long straights and 8 wide 45-degree curves) | Looks better than stretching the pack's small ready-made oval |
| Train smoke | Smoke from the engine's chimney, done with the other atmosphere effects | Needs the transparent pass |
| Layout | Data, not code: `config/christmas.yaml` | Tweak positions without rebuilding |

## Assets

### WillowBoxArt pack (third-party, not in git)

Lives in `3d_models/christmas/willowboxart/`, which is gitignored: the pack's `LICENSE.txt` allows free personal and commercial use with credit, but forbids redistributing the asset files, and this repo is public. To set up a fresh clone, download the free FBX pack and extract it there (links in [CREDITS.md](CREDITS.md)).

- 42 FBX models: Santa, elf, reindeer, snowman, gingerbread man, decorated tree, sleigh, toy train, 15 track pieces plus a ready-made oval and a figure-8 layout, gifts and decorations.
- One shared 512 x 512 gradient texture and one material for everything.
- Centimetres, Y-up, base of each model at the origin. Santa is 170 cm tall, the sleigh 308 cm long.
- No animations. The train's cars and wheels are separate objects.
- There is one reindeer model; draw it several times for a team.

### Generated village (ours, in git)

`3d_models/christmas/village/*.obj`, sharing `textures/christmas/village_palette.png`.

| Asset | Triangles | Notes |
|---|---|---|
| `pine_tree_small`, `_medium`, `_tall` | 740 to 1,070 | 3.2 m, 5 m and 7.5 m |
| `lamp_post` | 1,050 | Lit lantern, wreath |
| `house_cottage` | 5,500 | Cream walls, tiled roof |
| `house_townhouse` | 7,400 | Two storeys, teal |
| `house_bakery` | 5,400 | Shopfront window, striped awning |
| `chapel` | 5,300 | Bell tower and spire |
| `market_stall` | 1,900 | Striped canopy, goods, lantern |
| `ice_rink` | 3,500 | Ringed with posts and fairy lights |
| `skate_park` | 1,900 | Two quarter pipes, fun box, grind rail |
| `fence`, `bench` | about 1,250 each | |
| `snow_pile_a`, `snow_pile_b` | 760 each | |
| `snow_ground` | 5,200 | 60 m disc with a cobbled plaza in the middle and a level ring for the train track |

Conventions, chosen to match the pack so both sets can share a scene and a shader:

- Exported in centimetres, Y-up, bottom centre at the origin.
- One texture. Each part's UVs sit inside one colour cell of the palette and run up through that cell's gradient.
- Parts that should glow (windows, lanterns, fairy lights) are a second mesh named `<asset>_glow`, so the engine can find them by name the same way it finds the Spitfire's propeller.

To regenerate after editing the script (also re-renders the previews in `media/christmas/`):

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b -P tools/blender/generate_village.py
# add "-- --no-preview" to skip the renders
```

## Plan

| Step | What | Status |
|---|---|---|
| 1 | Model loader fixes for the pack | Done |
| 2 | Scene refactor, config switch, village layout, track loop | Done |
| 3 | Glow and night tint | Next |
| 4 | ArUco tracking: village on the marker | Not started |
| 5 | Motion: train round the track, sleigh and reindeer overhead | Not started |
| 6 | Atmosphere: snow, aurora, moon, train smoke | Not started |

### Done

- **Model loader** (`include/my_model.hpp`). Applies each part's position inside multi-part models (the train is 33 meshes, the tree 5). Finds textures relative to the model file as well as the working directory, including Windows-style paths. Reads "base colour" textures, which is where the pack's FBX files keep theirs. Shares textures between models.
- **Scenes.** `main.cpp` owns the window, webcam and hand tracking and hands a `Scene` an anchor point each frame. `EarthScene` is the original scene, unchanged in behaviour; `ChristmasScene` draws the village.
- **Village layout** in `config/christmas.yaml`: about 90 placed objects, read at startup.
- **Track loop** laid from the kit's own connection data (where each piece ends and how far it turns), so other loop shapes are just a different `sequence` in the config. The scene warns if a sequence doesn't close.
- **Village shader** (`shaders/village_shader.fs`): one directional light plus sky/ground ambient, tuned so snow doesn't blow out to flat white.
- **Development aids:** `--no_camera` and `--snapshot_path`.

### Still to do

3. **Glow and night tint.** Render `*_glow` meshes unlit and bright; darken and cool the webcam feed so they read as lit.
4. **ArUco pose tracking.** Detect the marker, solve for the camera pose, smooth it, and build the projection matrix from the real camera's intrinsics (needs a one-off calibration or an estimate from the field of view). Replaces the tilt-and-spin view.
5. **Motion.**
   - Train: follow the loop, with the engine and each cart steering separately round the curves (they are separate objects in the model) and the wheels turning.
   - Sleigh: Santa in the sleigh behind a team of reindeer on a banked loop with some bobbing, reusing the Spitfire orbit maths. They are parked by the chapel for now.
6. **Atmosphere.** Transparent pass (blending on, depth writes off, drawn last), then falling snow, the aurora (swaying curtain ribbons with scrolling noise and additive blending), the moon, and smoke from the train's chimney.
7. **Hand interaction.** Decide what the hand does once the village sits on the marker.

## Ideas not yet decided

- Sleigh follows the palm instead of flying a fixed loop, or switches between the two.
- A faint green tint on snow and rooftops that pulses with the aurora.
- Soft blob shadows under objects (cheap) instead of real shadow rendering.
- Chimney smoke puffs, a skater on the rink, carol singers by the tree.
- Gifts dropping from the sleigh as it passes over houses.
- More generated assets: a bridge, a well, a gazebo for the plaza, a "North Pole" signpost.

## Open questions

- The marker is a single one on A4: an 8x8 grid of squares, labelled ID 30 (being reprinted, the first print is scratched). That is most likely a 6x6-bit ArUco marker plus its one-square border, so `DICT_6X6_*`; confirm by detection in step 4. Still needed: the printed side length of the black square, measured in mm.
- How big should the village be relative to the marker? The ground disc is 60 m across, so a village 60 cm wide on the table is 1:100.
- A single marker is lost as soon as a hand or the edge of the frame covers part of it. Worth printing a small board of several markers later?
- Is the skate park staying, or should the rink be the only activity area?

## Changelog

- **2026-12-01**
  - macOS port: Apple Vision hand tracking, AVFoundation webcam, Retina fix (branch `macos-port`).
  - Chose the WillowBoxArt pack for characters, sleigh and train; added it locally and credited it.
  - Wrote `tools/blender/generate_village.py` and generated the first set of 16 village assets with preview renders.
  - Steps 1 and 2: loader fixes, `Scene` classes, `scene` setting, `config/christmas.yaml` with the village layout and the train loop, village shader. Ground disc enlarged to 60 m with a level ring for the track.
