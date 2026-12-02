# Christmas Village AR

Working notes for the Christmas scene: the idea, what's decided, what exists, and what's left. Update this as things change.

![The Christmas scene rendered by the app](media/christmas/app_snapshot.png)

*The scene as the app renders it today (`--scene christmas --no_camera`). Blender previews of the generated assets are in `media/christmas/village_preview_*.png`.*

## Running it

```bash
make run ARGS="--scene christmas"                 # over the webcam; the village sits on the printed marker
make run ARGS="--scene christmas --no_camera"     # plain background, no webcam needed
# Save one frame to an image and exit (handy for checking layout changes):
./build/MillSpinningGlobe --scene christmas --no_camera --snapshot_path /tmp/village.png
# Use a photo of the marker in place of the webcam (handy for checking tracking):
./build/MillSpinningGlobe --scene christmas --camera_image_path marker_photo.png
```

Or set `scene: christmas` in `config/config.yaml`. The layout, lighting, track and marker settings live in `config/christmas.yaml`; edit and rerun, no rebuild needed. Set `tilt_deg: 90` and `spin_deg_per_sec: 0` there for a top-down view while arranging things (with `--no_camera`).

While it is running, press `r` to start recording a video of the window and `r` again to stop. Videos are saved as `recordings/recording_<date>_<time>.mp4` (no sound); the window title shows when a recording is in progress. Press `x` or Escape to quit.

### The marker

Lay the printed ArUco marker flat on the table and point the webcam at it. The village appears centred on the marker with north (the chapel) towards the top of the marker, and stays on it as you move the camera. Until the marker is found, and whenever it goes out of sight, the village is shown in the middle of the screen instead, tipped towards you and turning slowly. The terminal prints a line each time the marker is found or lost.

The `marker:` block in `config/christmas.yaml` holds:

- `dictionary`, `id`, `side_mm`: which marker to follow and how big it was printed. A wrong `side_mm` makes the village the wrong size.
- `camera_fov_deg`: the webcam's horizontal field of view. It is an estimate; if tall things like the tree lean or slide as the camera moves, adjust it.
- `village_scale`, `rot_deg`, `centre`: how big the village is on the table, which way it faces, and which point of it sits on the marker.
- `smoothing_seconds`, `hold_seconds`: how much to steady the pose and how long to stay on the marker after it is lost before going back to the turning view.

Set `anchor: hand` to go back to the village following your palm.

## The idea

A festive village that sits on a printed ArUco marker board on the table, seen through the webcam:

- A snowy village: houses, a chapel, market stalls, lamp posts, pine trees, and a broad ice rink curving round the front with skaters on it and a man fishing through a hole in the ice.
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
| Santa | In the sleigh, not on the plaza | There is one Santa |
| Centrepiece | The pack's decorated tree in the middle of the plaza, scaled up to about 12 m | Wanted nice and big |
| Train | Scaled up 8x and circling the whole village on a loop built from the modular track kit (a rounded octagon: 8 long straights and 8 wide 45-degree curves) | Looks better than stretching the pack's small ready-made oval |
| Train smoke | Smoke from the engine's chimney, done with the other atmosphere effects | Needs the transparent pass |
| Activity area | One big ice rink across the front; no skate park | The user preferred a larger rink with skaters to the skate park |
| People | Generated in Blender (simple figures: coat, bobble hat, scarf), not from the pack | The pack has no ordinary people; one script keeps them in the village's style |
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
| `ice_rink` | 5,000 | A broad arc across the front of the village, modelled round the village centre (place it at `[0, 0]`); snow bank, lantern posts and fairy lights along its outer edge |
| `skater_red`, `_blue`, `_green` | 990 each | A skater mid-glide in a bobble hat and scarf; three colourways |
| `villager_red`, `_blue`, `_teal`, `_mustard`, `_green` | about 1,000 each | People standing and watching: arms down, waving, or holding a mug |
| `ice_fisher` | 2,070 | A man on a ball of snow with a rod, plus his hole in the ice, bucket and catch |
| `fence`, `bench` | about 1,250 each | |
| `snow_pile_a`, `snow_pile_b` | 760 each | |
| `globe_base` | 3,450 | Wooden stand for the snow globe, with gold bands; its top (not its bottom) is at the origin |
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

## Code layout

`ChristmasScene` (`include/my_christmas_scene.hpp`, `src/my_christmas_scene.cpp`) places the village, sets the lighting and runs the drawing passes. Each thing in the village is a class of its own in `include/christmas/` and `src/christmas/`, which reads its own block of `config/christmas.yaml`:

| File | What it holds | Config block |
| --- | --- | --- |
| `common.hpp` | Units and coordinate helpers, `Instance`, `DrawItem`, `EffectFrame` | |
| `config.hpp` | Reading settings from YAML with fallbacks | |
| `models.hpp` | `ModelLibrary`: loads each model file once | `models`, `village_model_dir` |
| `particles.hpp` | Camera-facing dots: the vertex list and the batch that draws it | |
| `track.hpp` | `Track`: the loop as models and as a path | `track` |
| `train.hpp` | `Train`: cars, wheels, side lights, headlamp, smoke | `track: train` |
| `sleigh.hpp` | `Sleigh`: flight path, team, lamps, ropes, glitter trail | `sleigh` |
| `skaters.hpp` | `Skaters`: the loop on the rink | `skaters` |
| `fairy_lights.hpp` | `LightString` (colours and blink patterns, shared by everything with fairy lights) and `PineLights` | `tree_lights` |
| `big_tree.hpp` | `BigTree`: glowing star, bulbs split out of the model | `big_tree` |
| `moon.hpp`, `shooting_star.hpp`, `snow.hpp`, `aurora.hpp` | The sky and the weather | `moon`, `shooting_star`, `snow`, `aurora` |
| `snow_globe.hpp` | `SnowGlobe`: the glass, the base, and the test for "inside the glass" | `snow_globe` |
| `bloom.hpp` | `Bloom`: the halo round everything that glows | `bloom_*` |

Each frame, `ChristmasScene::render` does four things in order:

1. `updateMoving`: every solid thing that moves adds `DrawItem`s (a mesh and where it is now) to one list.
2. `drawSolid`: the static layout and that list, with the village shader.
3. `drawEffects`: the see-through things. The aurora draws itself; everything else adds particles to a list, which is drawn in one call. Lights go into their own list so that the bloom pass can draw them again.
4. `bloom_.render`, then the globe's glass.

To add something new: write a class with a `setup` that reads its config block and either an `update` that adds `DrawItem`s or a `build` that adds particles, then give `ChristmasScene` a member and one line in the constructor and one in `updateMoving` or `drawEffects`.

Where everything is depends only on the clock, so `--fixed_time <seconds>` with `--snapshot_path` gives the same image every run. The refactor into these classes was checked that way: snapshots before and after are identical pixel for pixel.

## Plan

| Step | What | Status |
|---|---|---|
| 1 | Model loader fixes for the pack | Done |
| 2 | Scene refactor, config switch, village layout, track loop | Done |
| 3 | Glow and night tint | Done |
| 4 | ArUco tracking: village on the marker | Done, checked on a synthetic marker image; not yet tried on the live webcam |
| 5 | Motion: train round the track, sleigh and reindeer overhead | Done |
| 6 | Atmosphere: snow, aurora, moon, train smoke | Done |
| 7 | Hand interaction | Not started |

### Done

- **Model loader** (`include/my_model.hpp`). Applies each part's position inside multi-part models (the train is 33 meshes, the tree 5). Finds textures relative to the model file as well as the working directory, including Windows-style paths. Reads "base colour" textures, which is where the pack's FBX files keep theirs. Shares textures between models.
- **Scenes.** `main.cpp` owns the window, webcam and hand tracking and hands a `Scene` an anchor point each frame. `EarthScene` is the original scene, unchanged in behaviour; `ChristmasScene` draws the village.
- **Village layout** in `config/christmas.yaml`: about 90 placed objects, read at startup.
- **Track loop** laid from the kit's own connection data (where each piece ends and how far it turns), so other loop shapes are just a different `sequence` in the config. The scene warns if a sequence doesn't close.
- **Village shader** (`shaders/village_shader.fs`): one directional light plus sky/ground ambient, tuned so snow doesn't blow out to flat white.
- **Marker tracking** (`include/my_marker.hpp`, `src/my_marker.cpp`). Finds the marker with OpenCV's ArUco detector, solves for the camera pose, smooths it, and builds the projection from the camera's field of view so the village lines up with the webcam feed. When the marker is seen nearly head-on, where two tilts fit equally well, it keeps the one nearer the previous pose so the village doesn't flip. The scene owns the tracker; `main.cpp` just passes it the webcam frame.
- **Night look.** The village is lit by cool moonlight, and the webcam feed is darkened, cooled and partly desaturated (`background_tint`, `background_saturation`) so the room reads as night. Meshes named `<asset>_glow` ignore the lighting and are drawn bright (`glow_brightness`).
- **Bloom** (`shaders/fullscreen.vs`, `shaders/bloom.fs`). The glowing parts are drawn alone into a quarter-resolution image, with solid objects drawn black so they still hide the glow behind them; that image is blurred and added over the frame, giving each light a soft halo (`bloom_strength`, `bloom_spread`).
- **Train.** The loop is also kept as a path of straights and arcs, so a distance along it gives a position and heading. The engine, the two carts and the two couplers are separate objects in the model and each is held on the track by two points (its first and last axles), so the train bends round the curves. Wheels roll without slipping. Speed, start piece, direction and the object names are under `track: train:` in the config.
- **Sleigh.** Santa rides in the sleigh behind three pairs of reindeer on a banked circle above the rooftops. The path rises and falls gently, and each reindeer bobs and nods out of step with the others. Everything is under `sleigh:` in the config. Santa moved from the plaza into the sleigh.
- **Atmosphere** (`ChristmasScene::drawEffects`). A see-through pass after the solid village: blending on, depth test on, depth writes off, so buildings hide what is behind them but see-through things never hide each other.
  - **Snow:** 1,400 camera-facing dots, each falling down its own column with a little sway and wrapping back to the top. It is worked out from the clock alone, so a snapshot at a given time always looks the same.
  - **Train smoke:** puffs left behind at the chimney's position at the moment each was puffed, rising, growing and fading.
  - **Aurora** (`shaders/aurora.vs`, `shaders/aurora.fs`): four curtains, each a grid bent into a wavy arc in the northern sky by the vertex shader, green at the lower edge fading to violet, with shimmering rays, drawn with additive blending.
  - **Moon:** the Earth scene's moon model, drawn unlit in the north-west sky; it picks up the bloom halo.
- **Tree lights.** A string of coloured bulbs spirals round every pine (1,120 bulbs on 28 trees). The string is fitted to each tree model at startup by casting rays out from the trunk line to find the surface, so it follows the tiers of branches. Each string steps through six patterns (steady, alternate, chase, fade, twinkle, one colour at a time), six seconds each, and each tree starts at a different point in the cycle. The bulbs are camera-facing dots drawn in both the main and bloom passes, so they get a halo. Settings are under `tree_lights:` in the config.
- **Big tree lights.** The pack's decorated tree has its star and its string of lights as separate parts. The star is drawn glowing, with a slow pulse. The string is split at startup into its 192 separate bulbs (triangles that share a corner belong to the same bulb; the one much larger piece is the wire), ordered from the bottom of the tree up, and each bulb is switched by the same patterns as the pines. A bulb that is on keeps its own warm white colour and gets a halo. Settings are under `big_tree:` in the config.
- **Sleigh lights.** Four warm lamps down each side of the sleigh, each with a soft pool of light hanging beneath it, and extra warm light on the sleigh, Santa and the reindeer so they stand out against the night. A rope runs from each front corner of the sleigh along its line of reindeer, sagging between them and following each reindeer's gallop, strung with coloured bulbs that blink through the same patterns as the trees. Settings are under `sleigh: lights:` in the config.
- **Sleigh trail.** About 260 golden sparkles shed from the back of the sleigh. Each one stays where the sleigh was when it was shed, sinks slowly, shrinks and fades over 2.8 seconds, and flickers at its own rate; a few are nearly white. Settings are under `sleigh: trail:`.
- **Train lights.** Coloured bulbs along both sides of the engine and both carts (placed on the bodywork by ray casts, blinking with the tree patterns), a warm headlamp on the engine's front with a glow thrown ahead, and extra warm light on the train. Settings are under `track: train: lights:`.
- **Lamp light.** Every lamp post in the layout is now a real light: the village shader takes up to 32 lamp positions and adds warm light that fades smoothly to nothing at a set reach, so the plaza and anything beside a lamp is lit, not just the lantern glowing. Reach, strength and colour are under `lamp_light:` in the config.
- **Presents on the outskirts.** Five piles of gifts outside the track, in the gaps between the outer pines, each with a snowman and a lamp post beside it.
- **Rink and skaters.** The skate park is gone and the rink is now a 7 m wide arc of ice across the front of the village (from 232 to 338 degrees round the centre). Five skaters, two of them child-sized, circle a loop on it at their own speeds and in their own lanes, swaying from foot to foot. The fisherman sits at the west end, clear of the loop. Three lamp posts on the plaza side light the ice. Settings are under `skaters:` in the config; the rink's shape is `RINK_*` in the Blender script, and the two have to agree.
- **Shooting star.** Every 10 seconds (the first one 10 seconds in) a bright streak crosses the sky: a white head with a light blue tail that shrinks and fades behind it. Each one starts somewhere new high in the dome, heads in a new compass direction and falls at a shallow angle between 8 and 20 degrees, so it stays in the upper sky. It gets the bloom halo. Settings are under `shooting_star:` in the config.
- **Onlookers.** Seventeen standing villagers: eight along the outside of the rink watching the skaters, three on the plaza side of it, and six in the plaza by the big tree and the market stalls. Some are child-sized. They are plain layout entries, so they can be moved or added to by hand. All the figures (skaters, fisherman, villagers) have eyes so it's clear which way they face.
- **Snow globe.** The whole village sits inside a glass sphere on a wooden base with gold bands. The glass (`shaders/globe.vs`, `shaders/globe.fs`) is nearly invisible looking straight through, brightens towards the edge of the sphere, and carries two soft reflections so it reads as glass. It is drawn last, over everything inside. The village is lifted by the height of the base so the base stands on the table. The globe is a tight dome over the village: 63 m across at its widest and 39 m tall, a little more than a hemisphere. To fit inside, the moon and the aurora were brought lower and closer to the middle, and snow and shooting stars are cut off at the glass. Settings are under `snow_globe:` in the config; removing the block gives the open village back.
- **Video recording** (`include/my_recorder.hpp`, `src/my_recorder.cpp`), for both scenes. The `r` key toggles it; frames are read back from the window and written as H.264 at the webcam's frame rate, repeating or skipping frames so the video plays at real speed.
- **Idle view.** With `anchor: marker`, whenever the marker isn't in sight (before it is first found, after it is lost, or with `--no_camera`) the village is shown in the middle of the screen, tipped 30 degrees towards the camera and turning once a minute about its own axis. It jumps onto the marker as soon as the marker is detected. Before this, nothing was drawn until the marker was found. Settings: `tilt_deg`, `spin_deg_per_sec`, `units_per_metre` and `idle_centre_height`.
- **Smoother rendering.** The window is anti-aliased (4 samples per pixel, `msaa_samples` in `config/config.yaml` or `--msaa_samples`; applies to both scenes), which smooths the edges of buildings, poles and track. Snowflakes, fairy lights and sparkles are never drawn smaller than 3 pixels across (`particle_min_pixels` in `config/christmas.yaml`): a smaller one is drawn at 3 pixels and fainter by as much as it was enlarged, so it stays steady as it moves without getting brighter. The same rule applies inside the bloom pass, where the image is a quarter of the size, so small lights get a steadier halo.
- **Development aids:** `--no_camera`, `--snapshot_path`, `--camera_image_path`, `--record_on_start` and `--fixed_time` (freezes the scene's clock so a snapshot can be repeated exactly).

### Still to do

4. **Marker tracking follow-ups.** Try it on the live webcam and tune `camera_fov_deg`; calibrate the camera properly if the estimate isn't good enough; consider a multi-marker board.
7. **Hand interaction.** Decide what the hand does once the village sits on the marker.

## Ideas not yet decided

- Sleigh follows the palm instead of flying a fixed loop, or switches between the two.
- The train slows for a station stop, or whistles as it passes the chapel.
- A faint green tint on snow and rooftops that pulses with the aurora.
- Fixed stars in the sky, and snow that settles or swirls when the sleigh passes.
- Warm light spilling from the windows onto the snow outside them (lamp posts do this now; windows only glow).
- Soft blob shadows under objects (cheap) instead of real shadow rendering.
- Chimney smoke puffs, carol singers by the tree.
- Skaters that steer round each other (they pass through one another if their lanes cross), a figure skater spinning in the middle, the pack's elf or gingerbread man on skates.
- The fisherman pulling a fish out now and then.
- Gifts dropping from the sleigh as it passes over houses.
- More generated assets: a bridge, a well, a gazebo for the plaza, a "North Pole" signpost.

## Open questions

- The marker is a single one on A4: an 8x8 grid of squares, labelled ID 30, 201.5 mm across the black square (being reprinted, the first print is scratched). The config assumes it is from `DICT_6X6_250`; this still needs confirming on the live webcam. If the terminal never prints "found marker 30", the dictionary is the first thing to check.
- Is the night tint on the webcam feed the right strength for the room it will be shown in? It is tuned on a flat grey test image, not a real room.
- The webcam's field of view is an estimate (55 degrees across the 640 x 480 frame). Is it close enough, or is a proper calibration needed?
- How big should the snow globe be on the table? It is 1:100 (`village_scale: 0.01`): about 63 cm wide and 43 cm tall including its base, three times the width of the marker.
- A single marker is lost as soon as a hand or the edge of the frame covers part of it. Worth printing a small board of several markers later?
- The aurora hangs on the north side, so it is behind the village only when the camera looks from the south (the bottom edge of the marker). Should it ring the whole village instead?

## Changelog

- **2026-12-02**
  - Split `ChristmasScene` (1,800 lines) into one class per part of the village under `include/christmas/` and `src/christmas/`; see "Code layout". No change in behaviour: snapshots before and after are identical.
  - Added `--fixed_time` for repeatable snapshots.
  - Idle view: the village turns slowly mid-screen until the marker is detected.
  - Smoother rendering: anti-aliased edges and a minimum on-screen size for particles.
- **2026-12-01**
  - A shooting star every 10 seconds.
  - Aurora made bigger (four taller, wider curtains); shooting stars kept high and made thinner.
  - The village is now inside a snow globe: first a tall sphere, then, at the user's request, a tighter dome. The village is back at 1:100 on the table.
  - Villagers watching the skaters and standing in the plaza.
  - Replaced the skate park and the small oval rink with a broad arc of ice across the front. Added skaters circling it and a man fishing through a hole in the ice at its west end. The townhouse moved a little north to make room.
  - macOS port: Apple Vision hand tracking, AVFoundation webcam, Retina fix (branch `macos-port`).
  - Chose the WillowBoxArt pack for characters, sleigh and train; added it locally and credited it.
  - Wrote `tools/blender/generate_village.py` and generated the first set of 16 village assets with preview renders.
  - Lamp posts cast real light; five piles of presents with snowmen and lamp posts outside the track.
  - Lit the sleigh: lamps down its sides and ropes of Christmas lights to the reindeer. Then turned those down a little, gave the sleigh a golden glitter trail, and lit the train (side bulbs, headlamp).
  - Blinking Christmas lights on all the pines, and on the big tree, whose star now glows.
  - Video recording with the `r` key.
  - Step 6: atmosphere. Falling snow, aurora curtains, the moon, and smoke from the train's chimney.
  - Step 5: motion. The train runs round the loop with its carts steering separately and its wheels turning; the sleigh, Santa and six reindeer circle overhead.
  - Step 3: night look. Moonlit village, darkened and cooled webcam feed, glowing windows, lanterns and fairy lights with a bloom halo.
  - Step 4: ArUco marker tracking. The village sits on the printed marker (`anchor: marker` in `config/christmas.yaml`); `anchor: hand` keeps the old view. Added `--camera_image_path`.
  - Steps 1 and 2: loader fixes, `Scene` classes, `scene` setting, `config/christmas.yaml` with the village layout and the train loop, village shader. Ground disc enlarged to 60 m with a level ring for the track.
