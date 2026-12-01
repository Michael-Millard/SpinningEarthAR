"""Generate the Christmas village assets (everything the WillowBoxArt pack doesn't cover).

Run from the repo root:

    /Applications/Blender.app/Contents/MacOS/Blender -b -P tools/blender/generate_village.py

Outputs:
    3d_models/christmas/village/<asset>.obj + .mtl   one file per asset
    textures/christmas/village_palette.png           shared colour atlas
    media/christmas/village_preview_*.png            preview renders (skip with --no-preview)

Conventions (chosen to match the WillowBoxArt pack so the two mix freely):
    - Modelled here in metres, Z-up; exported in centimetres, Y-up.
    - Bottom centre of every asset is at the origin.
    - One shared texture. Each part's UVs sit inside one colour cell of the atlas,
      running bottom-to-top through that cell's gradient.
    - Parts that should glow (windows, lanterns, fairy lights) are exported as a
      second object named "<asset>_glow" so the engine can pick them out by mesh name.
"""

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

# ----------------------------------------------------------------------------
# Paths / arguments
# ----------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.path.join(REPO_ROOT, "3d_models", "christmas", "village")
TEXTURE_DIR = os.path.join(REPO_ROOT, "textures", "christmas")
PREVIEW_DIR = os.path.join(REPO_ROOT, "media", "christmas")
PALETTE_FILE = "village_palette.png"
# Texture paths in the .mtl files are relative to the repo root (the app's working directory)
PALETTE_MTL_PATH = "./textures/christmas/" + PALETTE_FILE
MATERIAL_NAME = "village_palette"

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
RENDER_PREVIEW = "--no-preview" not in ARGS

# ----------------------------------------------------------------------------
# Palette: 8 x 4 cells, each a vertical gradient (bottom colour -> top colour)
# ----------------------------------------------------------------------------
PALETTE_SIZE = 512
PALETTE_COLS = 8
PALETTE_ROWS = 4


def rgb(hex_string):
    h = hex_string.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


# name: (bottom, top) in sRGB
PALETTE = {
    "snow":         (rgb("c9d9ef"), rgb("ffffff")),
    "snow_shadow":  (rgb("aebfdc"), rgb("e6eefb")),
    "ice":          (rgb("8fc4e4"), rgb("d3eefb")),
    "pine":         (rgb("14492f"), rgb("2f8f55")),
    "pine_dark":    (rgb("0e3524"), rgb("1f6b42")),
    "trunk":        (rgb("3f2a1c"), rgb("6b4a30")),
    "wood":         (rgb("7a5232"), rgb("b98654")),
    "wood_dark":    (rgb("3a2416"), rgb("5f3d25")),
    "wall_cream":   (rgb("d9c7a3"), rgb("f6ebd0")),
    "wall_red":     (rgb("7c1f1c"), rgb("b83a31")),
    "wall_teal":    (rgb("1f5560"), rgb("3f8f97")),
    "wall_mustard": (rgb("b07d22"), rgb("e3b548")),
    "roof_slate":   (rgb("2b3442"), rgb("505f74")),
    "roof_tile":    (rgb("6e2a1d"), rgb("a8492f")),
    "stone":        (rgb("6f7078"), rgb("a9abb3")),
    "brick":        (rgb("6b3024"), rgb("9a4a36")),
    "iron":         (rgb("15171c"), rgb("3a3f4a")),
    "concrete":     (rgb("7d8188"), rgb("b9bdc4")),
    "trim_white":   (rgb("d8dbe2"), rgb("fafbfd")),
    "red":          (rgb("9c1420"), rgb("e02b36")),
    "green":        (rgb("0f5a2c"), rgb("1f9a4b")),
    "gold":         (rgb("b8861b"), rgb("f6cf55")),
    "cobble":       (rgb("4c4a4f"), rgb("7f7c82")),
    "glass_dark":   (rgb("16263a"), rgb("2c4763")),
    # Glow colours: flat (same top and bottom) so emissive parts read evenly
    "glow_warm":    (rgb("ffd27a"), rgb("fff0b8")),
    "glow_red":     (rgb("ff3b30"), rgb("ff3b30")),
    "glow_green":   (rgb("39e75f"), rgb("39e75f")),
    "glow_blue":    (rgb("4aa8ff"), rgb("4aa8ff")),
    "glow_gold":    (rgb("ffc933"), rgb("ffc933")),
    # People and the fishing hole
    "skin":         (rgb("e2ad86"), rgb("f7d2b0")),
    "coat_blue":    (rgb("1f3f8a"), rgb("4474d6")),
    "water":        (rgb("06121f"), rgb("123049")),
}
PALETTE_INDEX = {name: i for i, name in enumerate(PALETTE)}
assert len(PALETTE) <= PALETTE_COLS * PALETTE_ROWS


def palette_uv(color, t):
    """UV for palette colour `color`, `t` in [0, 1] running bottom-to-top through its gradient."""
    index = PALETTE_INDEX[color]
    col, row = index % PALETTE_COLS, index // PALETTE_COLS
    # Stay inside the middle of the cell so mipmapping never bleeds into neighbours
    u = (col + 0.5) / PALETTE_COLS
    v = (row + 0.2 + 0.6 * max(0.0, min(1.0, t))) / PALETTE_ROWS
    return (u, v)


def write_palette_image():
    os.makedirs(TEXTURE_DIR, exist_ok=True)
    image = bpy.data.images.new("village_palette", PALETTE_SIZE, PALETTE_SIZE, alpha=False)
    cell_w = PALETTE_SIZE // PALETTE_COLS
    cell_h = PALETTE_SIZE // PALETTE_ROWS
    pixels = [0.0] * (PALETTE_SIZE * PALETTE_SIZE * 4)
    names = list(PALETTE)
    for y in range(PALETTE_SIZE):
        row = y // cell_h
        t = (y % cell_h) / (cell_h - 1)
        # Map the cell's middle 60% (the part UVs use) onto the full gradient
        t = max(0.0, min(1.0, (t - 0.2) / 0.6))
        for x in range(PALETTE_SIZE):
            index = row * PALETTE_COLS + x // cell_w
            if index < len(names):
                bottom, top = PALETTE[names[index]]
                color = [bottom[c] + (top[c] - bottom[c]) * t for c in range(3)]
            else:
                color = [1.0, 0.0, 1.0]
            offset = (y * PALETTE_SIZE + x) * 4
            pixels[offset:offset + 4] = [color[0], color[1], color[2], 1.0]
    image.pixels.foreach_set(pixels)
    image.filepath_raw = os.path.join(TEXTURE_DIR, PALETTE_FILE)
    image.file_format = "PNG"
    image.save()
    return image


# ----------------------------------------------------------------------------
# Asset builder
# ----------------------------------------------------------------------------
UV_NAME = "UVMap"
SHARP_ANGLE = math.radians(40.0)


def rotation_matrix(rot):
    """Euler XYZ rotation in degrees -> 4x4 matrix."""
    rx, ry, rz = (math.radians(a) for a in rot)
    return (Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X"))


class Asset:
    """Accumulates parts into a main mesh and a glow mesh."""

    def __init__(self, name):
        self.name = name
        self.targets = {False: bmesh.new(), True: bmesh.new()}
        for bm in self.targets.values():
            bm.loops.layers.uv.new(UV_NAME)

    # -- core ---------------------------------------------------------------
    def add(self, bm, color, glow=False, bevel=0.0, bevel_segments=2, gradient=True, smooth=True):
        """Finish a part (bevel, shading, UVs) and merge it into the asset. Consumes `bm`."""
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        if bevel > 0.0:
            edges = [e for e in bm.edges
                     if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(30.0)]
            if edges:
                bmesh.ops.bevel(bm, geom=edges, offset=bevel, offset_type="OFFSET",
                                segments=bevel_segments, profile=0.5, affect="EDGES",
                                clamp_overlap=True)

        for face in bm.faces:
            face.smooth = smooth
        for edge in bm.edges:
            if len(edge.link_faces) == 2:
                edge.smooth = edge.calc_face_angle(0.0) < SHARP_ANGLE
            else:
                edge.smooth = False

        uv_layer = bm.loops.layers.uv.verify()
        zs = [v.co.z for v in bm.verts]
        z_min, z_max = min(zs), max(zs)
        span = z_max - z_min
        for face in bm.faces:
            for loop in face.loops:
                t = (loop.vert.co.z - z_min) / span if (gradient and span > 1e-5) else 0.6
                loop[uv_layer].uv = palette_uv(color, t)

        mesh = bpy.data.meshes.new("part")
        bm.to_mesh(mesh)
        bm.free()
        # to_mesh names the layer after the bmesh layer; make sure it matches the target
        if mesh.uv_layers:
            mesh.uv_layers[0].name = UV_NAME
        self.targets[glow].from_mesh(mesh)
        bpy.data.meshes.remove(mesh)

    # -- primitives (all positioned by their bottom centre unless stated) ----
    def box(self, size, loc, color, rot=(0, 0, 0), centered=False, **kw):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        offset = Vector((0, 0, 0)) if centered else Vector((0, 0, size[2] / 2))
        m = (Matrix.Translation(Vector(loc)) @ rotation_matrix(rot)
             @ Matrix.Translation(offset) @ Matrix.Diagonal((*size, 1.0)))
        bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
        self.add(bm, color, **kw)

    def cylinder(self, radius, height, loc, color, radius_top=None, segments=16,
                 rot=(0, 0, 0), scale=(1, 1, 1), **kw):
        bm = bmesh.new()
        r_top = radius if radius_top is None else radius_top
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                              radius1=radius, radius2=r_top, depth=height)
        m = (Matrix.Translation(Vector(loc)) @ rotation_matrix(rot)
             @ Matrix.Diagonal((*scale, 1.0)) @ Matrix.Translation((0, 0, height / 2)))
        bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
        self.add(bm, color, **kw)

    def sphere(self, radius, loc, color, subdivisions=2, scale=(1, 1, 1), flat_base=False,
               bumpiness=0.0, seed=0.0, **kw):
        """Icosphere positioned by its centre. flat_base clamps everything below loc.z."""
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
        for v in bm.verts:
            if bumpiness > 0.0:
                n = noise.noise(v.co * (1.3 / radius) + Vector((seed, seed * 0.37, seed * 1.91)))
                v.co *= 1.0 + bumpiness * n
            v.co = Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2]))
            if flat_base and v.co.z < 0.0:
                v.co.z = 0.0
        if flat_base:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
        self.add(bm, color, **kw)

    def mound(self, radius_x, radius_y, height, loc, color="snow", seed=0.0, bumpiness=0.25,
              rings=6, segments=18, **kw):
        """Soft heap that eases into the ground at its rim (loc = centre of its footprint)."""
        bm = bmesh.new()
        top = bm.verts.new((0, 0, height))
        grid = []
        for r in range(1, rings + 1):
            f = r / rings
            ring = []
            for s in range(segments):
                ang = 2 * math.pi * s / segments
                n = noise.noise(Vector((math.cos(ang) * f * 1.7 + seed, math.sin(ang) * f * 1.7, seed * 0.53)))
                # Wobble the outline and the height; both fade out at the centre and the rim
                reach = f * (1.0 + bumpiness * 0.6 * n)
                z = height * (1.0 - f * f) ** 2 * (1.0 + bumpiness * n * (1.0 - f))
                ring.append(bm.verts.new((radius_x * reach * math.cos(ang), radius_y * reach * math.sin(ang), z)))
            grid.append(ring)
        for s in range(segments):
            bm.faces.new((top, grid[0][s], grid[0][(s + 1) % segments]))
        for r in range(rings - 1):
            for s in range(segments):
                s2 = (s + 1) % segments
                bm.faces.new((grid[r][s], grid[r + 1][s], grid[r + 1][s2], grid[r][s2]))
        bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
        self.add(bm, color, **kw)

    def torus(self, major_radius, minor_radius, loc, color, rot=(0, 0, 0),
              major_segments=20, minor_segments=8, scale=(1, 1, 1), **kw):
        """Torus positioned by its centre, lying in the XY plane before rotation."""
        bm = bmesh.new()
        rings = []
        for i in range(major_segments):
            a = 2 * math.pi * i / major_segments
            ring = []
            for j in range(minor_segments):
                b = 2 * math.pi * j / minor_segments
                r = major_radius + minor_radius * math.cos(b)
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), minor_radius * math.sin(b))))
            rings.append(ring)
        for i in range(major_segments):
            for j in range(minor_segments):
                i2, j2 = (i + 1) % major_segments, (j + 1) % minor_segments
                bm.faces.new((rings[i][j], rings[i2][j], rings[i2][j2], rings[i][j2]))
        m = Matrix.Translation(Vector(loc)) @ rotation_matrix(rot) @ Matrix.Diagonal((*scale, 1.0))
        bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
        self.add(bm, color, **kw)

    def extrusion(self, profile_xz, y_min, y_max, color, loc=(0, 0, 0), rot=(0, 0, 0), **kw):
        """Extrude a closed (x, z) outline along Y."""
        bm = bmesh.new()
        front = [bm.verts.new((x, y_min, z)) for x, z in profile_xz]
        back = [bm.verts.new((x, y_max, z)) for x, z in profile_xz]
        bm.faces.new(front)
        bm.faces.new(list(reversed(back)))
        n = len(profile_xz)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((front[i], back[i], back[j], front[j]))
        # Split the (possibly concave) end caps into triangles so they shade predictably
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        m = Matrix.Translation(Vector(loc)) @ rotation_matrix(rot)
        bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
        self.add(bm, color, **kw)

    def limb(self, start, end, radius, color, radius_end=None, segments=10, **kw):
        """A (possibly tapering) rod between two points: arms, legs, a fishing rod."""
        start, end = Vector(start), Vector(end)
        axis = end - start
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius,
                              radius2=radius if radius_end is None else radius_end, depth=axis.length)
        m = (Matrix.Translation(start) @ axis.to_track_quat("Z", "Y").to_matrix().to_4x4()
             @ Matrix.Translation((0, 0, axis.length / 2)))
        bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
        self.add(bm, color, **kw)

    def prism(self, outline_xy, z_min, z_max, color, **kw):
        """A flat slab with the given (x, y) outline (anticlockwise seen from above)."""
        bm = bmesh.new()
        bottom = [bm.verts.new((x, y, z_min)) for x, y in outline_xy]
        top = [bm.verts.new((x, y, z_max)) for x, y in outline_xy]
        bm.faces.new(top)
        bm.faces.new(list(reversed(bottom)))
        n = len(outline_xy)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((bottom[i], bottom[j], top[j], top[i]))
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        self.add(bm, color, **kw)

    def ridge(self, outline_xy, z, width, height, color, segments=8, **kw):
        """A rounded bank following a closed (x, y) outline, sitting on height z."""
        bm = bmesh.new()
        n = len(outline_xy)
        rings = []
        for i in range(n):
            here = Vector((*outline_xy[i], 0.0))
            before = Vector((*outline_xy[i - 1], 0.0))
            after = Vector((*outline_xy[(i + 1) % n], 0.0))
            tangent = (after - before).normalized()
            across = Vector((tangent.y, -tangent.x, 0.0))
            ring = []
            for j in range(segments):
                b = 2 * math.pi * j / segments
                ring.append(bm.verts.new(here + across * (width * math.cos(b))
                                         + Vector((0, 0, z + height * math.sin(b)))))
            rings.append(ring)
        for i in range(n):
            for j in range(segments):
                i2, j2 = (i + 1) % n, (j + 1) % segments
                bm.faces.new((rings[i][j], rings[i2][j], rings[i2][j2], rings[i][j2]))
        self.add(bm, color, **kw)

    # -- output -------------------------------------------------------------
    def build_objects(self, collection):
        """Create Blender objects (main + optional glow) and return them."""
        objects = []
        for glow, bm in self.targets.items():
            if not bm.faces:
                bm.free()
                continue
            name = self.name + ("_glow" if glow else "")
            mesh = bpy.data.meshes.new(name)
            bm.to_mesh(mesh)
            bm.free()
            obj = bpy.data.objects.new(name, mesh)
            collection.objects.link(obj)
            # Area-weighted normals keep bevelled flat faces looking flat
            modifier = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
            modifier.keep_sharp = True
            modifier.weight = 100
            obj["glow"] = glow
            objects.append(obj)
        return objects


# ----------------------------------------------------------------------------
# Shared building blocks
# ----------------------------------------------------------------------------
LIGHT_COLORS = ["glow_red", "glow_gold", "glow_green", "glow_blue"]


def fairy_lights(asset, start, end, count, sag=0.12, radius=0.055):
    """A sagging string of coloured bulbs between two points."""
    start, end = Vector(start), Vector(end)
    for i in range(count):
        t = (i + 0.5) / count
        p = start.lerp(end, t)
        p.z -= sag * 4 * t * (1 - t)
        asset.sphere(radius, p, LIGHT_COLORS[i % len(LIGHT_COLORS)], subdivisions=1, glow=True)


def wreath(asset, loc, facing_rot, radius=0.26):
    """Green wreath with a red bow; facing_rot orients the ring (it lies in XY by default)."""
    asset.torus(radius, radius * 0.3, loc, "pine", rot=facing_rot, major_segments=14, minor_segments=6)
    m = rotation_matrix(facing_rot)
    bow = Vector(loc) + m @ Vector((0, -radius, radius * 0.25))
    asset.sphere(radius * 0.3, bow, "red", subdivisions=1, scale=(1.5, 0.8, 0.8))


def snow_cap(asset, size_xy, loc, thickness=0.12, seed=1.0):
    """A soft mound of snow sitting on a flat top (loc = centre of the surface)."""
    asset.sphere(0.5, loc, "snow", subdivisions=2,
                 scale=(size_xy[0] * 1.08, size_xy[1] * 1.08, thickness * 2), flat_base=True,
                 bumpiness=0.12, seed=seed, gradient=False)


class House:
    """Box house with a gable roof. Ridge runs along X; the front is the -Y side."""

    def __init__(self, asset, width, depth, wall_height, roof_height,
                 wall_color, roof_color, overhang=0.35):
        self.a = asset
        self.w, self.d = width, depth
        self.wall_h, self.roof_h = wall_height, roof_height
        self.overhang = overhang
        a = asset

        # Stone footing (sunk below ground so it hides uneven snow) and walls
        a.box((width + 0.2, depth + 0.2, 0.7), (0, 0, -0.4), "stone", bevel=0.04)
        a.box((width, depth, wall_height), (0, 0, 0.3), wall_color, bevel=0.03)
        self.wall_top = wall_height + 0.3

        # Gable ends: triangular prism under the roof
        bm = bmesh.new()
        tri = [(-depth / 2, 0.0), (depth / 2, 0.0), (0.0, roof_height)]
        left = [bm.verts.new((-width / 2, y, self.wall_top + z)) for y, z in tri]
        right = [bm.verts.new((width / 2, y, self.wall_top + z)) for y, z in tri]
        bm.faces.new(left)
        bm.faces.new(list(reversed(right)))
        for i in range(3):
            j = (i + 1) % 3
            bm.faces.new((left[i], right[i], right[j], left[j]))
        a.add(bm, wall_color)

        # Roof slabs with a blanket of snow on top
        angle = math.atan2(roof_height, depth / 2)
        slope = (depth / 2) / math.cos(angle) + overhang
        for side in (-1, 1):
            down = Vector((0, side * math.cos(angle), -math.sin(angle)))
            normal = Vector((0, side * math.sin(angle), math.cos(angle)))
            ridge = Vector((0, 0, self.wall_top + roof_height))
            rot_x = -side * math.degrees(angle)
            a.box((width + 2 * overhang, slope, 0.14), ridge + down * (slope / 2) + normal * 0.07,
                  roof_color, rot=(rot_x, 0, 0), centered=True, bevel=0.03)
            snow_len = slope - 0.1
            a.box((width + 2 * overhang - 0.12, snow_len, 0.2),
                  ridge + down * (snow_len / 2 - 0.08) + normal * 0.22,
                  "snow", rot=(rot_x, 0, 0), centered=True, bevel=0.085, bevel_segments=3)
        # Rounded snow along the ridge closes the gap between the two blankets
        a.cylinder(0.16, width + 2 * overhang - 0.2, (-(width / 2 + overhang - 0.1), 0, self.wall_top + roof_height + 0.2),
                   "snow", rot=(0, 90, 0), segments=10)
        self.roof_angle = angle

    # Position helpers -------------------------------------------------------
    def _wall_box(self, face, u, z, width, height, depth, color, proud=0.0, **kw):
        """Box centred at (u, z) on a wall. face: 'front' (-Y), 'back' (+Y), 'left' (-X), 'right' (+X)."""
        if face in ("front", "back"):
            sign = -1 if face == "front" else 1
            loc = (u, sign * (self.d / 2 + proud + depth / 2 - 0.01), z)
            size = (width, depth, height)
        else:
            sign = -1 if face == "left" else 1
            loc = (sign * (self.w / 2 + proud + depth / 2 - 0.01), u, z)
            size = (depth, width, height)
        self.a.box(size, loc, color, centered=True, **kw)

    def window(self, face, u, z, width=0.9, height=1.1, shutters=None, lit=True):
        self._wall_box(face, u, z, width + 0.16, height + 0.16, 0.06, "trim_white", bevel=0.015)
        self._wall_box(face, u, z, width, height, 0.05, "glow_warm" if lit else "glass_dark",
                       proud=0.03, glow=lit, gradient=True)
        self._wall_box(face, u, z, 0.05, height, 0.04, "trim_white", proud=0.06)
        self._wall_box(face, u, z, width, 0.05, 0.04, "trim_white", proud=0.06)
        # Sill with a little snow on it
        self._wall_box(face, u, z - height / 2 - 0.11, width + 0.3, 0.07, 0.2, "trim_white", bevel=0.015)
        self._wall_box(face, u, z - height / 2 - 0.045, width + 0.24, 0.08, 0.17, "snow", bevel=0.03)
        if shutters:
            for side in (-1, 1):
                self._wall_box(face, u + side * (width / 2 + 0.26), z, 0.3, height + 0.1, 0.05,
                               shutters, bevel=0.012)

    def door(self, face, u, color="red", width=1.0, height=2.0, with_wreath=True):
        z = 0.3 + height / 2
        self._wall_box(face, u, z + 0.05, width + 0.22, height + 0.1, 0.07, "trim_white", bevel=0.015)
        self._wall_box(face, u, z, width, height, 0.06, color, proud=0.04, bevel=0.015)
        self._wall_box(face, u + width * 0.33, z - 0.05, 0.08, 0.08, 0.06, "gold", proud=0.09, bevel=0.02)
        # Doorstep with snow
        self._wall_box(face, u, 0.2, width + 0.6, 0.22, 0.7, "stone", bevel=0.03)
        self._wall_box(face, u, 0.34, width + 0.5, 0.08, 0.6, "snow", bevel=0.035)
        if with_wreath and face in ("front", "back"):
            sign = -1 if face == "front" else 1
            wreath(self.a, (u, sign * (self.d / 2 + 0.16), z + height * 0.22),
                   (90, 0, 0) if face == "front" else (-90, 0, 0), radius=0.24)
        # Warm lantern above the door
        self._wall_box(face, u, 0.3 + height + 0.35, 0.16, 0.22, 0.16, "glow_warm", proud=0.02, glow=True)
        self._wall_box(face, u, 0.3 + height + 0.49, 0.22, 0.05, 0.22, "iron", proud=0.0)

    def chimney(self, x, y, color="brick", width=0.7, top_above_ridge=0.6):
        top = self.wall_top + self.roof_h + top_above_ridge
        base = self.wall_top + self.roof_h * (1 - abs(y) / (self.d / 2)) - 0.4
        self.a.box((width, width, top - base), (x, y, base), color, bevel=0.03)
        self.a.box((width + 0.16, width + 0.16, 0.14), (x, y, top - 0.05), "stone", bevel=0.03)
        snow_cap(self.a, (width + 0.1, width + 0.1), (x, y, top + 0.09), thickness=0.14, seed=x + y)

    def eave_lights(self, face="front", count=None):
        sign = -1 if face == "front" else 1
        y = sign * (self.d / 2 + self.overhang * 0.75)
        z = self.wall_top - self.overhang * math.tan(self.roof_angle) * 0.75 - 0.05
        half = self.w / 2 + self.overhang - 0.15
        count = count or int(self.w * 2.2)
        # Several short swags read better than one long droop
        swags = max(2, int(self.w // 2.2))
        per = max(3, count // swags)
        for i in range(swags):
            x0 = -half + 2 * half * i / swags
            x1 = -half + 2 * half * (i + 1) / swags
            fairy_lights(self.a, (x0, y, z), (x1, y, z), per, sag=0.14)


# ----------------------------------------------------------------------------
# Assets
# ----------------------------------------------------------------------------
def make_pine_tree(name, height, radius, tiers, seed):
    rng = random.Random(seed)
    a = Asset(name)
    trunk_h = height * 0.16
    a.cylinder(radius * 0.13, trunk_h + 0.3, (0, 0, -0.1), "trunk", radius_top=radius * 0.09, segments=10)
    # Snow drift around the base of the trunk
    a.mound(radius * 0.7, radius * 0.7, 0.22, (0, 0, 0), seed=seed)

    segments = 11
    crown_h = height - trunk_h
    tier_h = crown_h / tiers * 1.75   # tiers overlap
    for t in range(tiers):
        f = t / max(1, tiers - 1)
        tier_r = radius * (1.0 - 0.68 * f)
        z0 = trunk_h + (crown_h - tier_h) * f
        twist = rng.uniform(0, 360)
        for layer in ("pine", "snow"):
            bm = bmesh.new()
            snowy = layer == "snow"
            # Snow sits on the upper part of each tier, slightly proud of the branches
            snow_part = 0.5 - 0.14 * f   # fraction of the tier the snow covers
            r1 = tier_r * (snow_part + 0.04 if snowy else 1.0) + (0.035 if snowy else 0.0)
            depth = tier_h * (snow_part if snowy else 1.0)
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments * 2,
                                  radius1=r1, radius2=tier_r * 0.06 + (0.02 if snowy else 0.0), depth=depth)
            z_shift = z0 + tier_h - depth / 2 + (0.03 if snowy else 0.0)
            for v in bm.verts:
                if v.co.z < 0.0:   # bottom ring: scallop it into drooping branch tips
                    index = round(math.atan2(v.co.y, v.co.x) / (math.pi / segments)) % (segments * 2)
                    if index % 2:
                        v.co.x *= 0.74
                        v.co.y *= 0.74
                        v.co.z += depth * 0.10
                    else:
                        v.co.z -= depth * (0.03 if snowy else 0.07)
            m = Matrix.Translation((0, 0, z_shift)) @ Matrix.Rotation(math.radians(twist), 4, "Z")
            bmesh.ops.transform(bm, matrix=m, verts=bm.verts)
            a.add(bm, "snow" if snowy else ("pine" if t % 2 == 0 else "pine_dark"))
    return a


def make_lamp_post():
    a = Asset("lamp_post")
    a.cylinder(0.2, 0.12, (0, 0, 0), "iron", segments=12, bevel=0.015)
    a.cylinder(0.15, 0.4, (0, 0, 0.1), "iron", radius_top=0.07, segments=12)
    a.cylinder(0.05, 2.5, (0, 0, 0.45), "iron", segments=10)
    a.cylinder(0.085, 0.07, (0, 0, 1.2), "iron", segments=10)
    a.cylinder(0.05, 0.12, (0, 0, 2.93), "iron", radius_top=0.16, segments=10)
    # Lantern
    a.box((0.34, 0.34, 0.04), (0, 0, 3.05), "iron", bevel=0.01)
    a.box((0.26, 0.26, 0.4), (0, 0, 3.09), "glow_warm", glow=True)
    for sx in (-1, 1):
        for sy in (-1, 1):
            a.box((0.03, 0.03, 0.42), (sx * 0.14, sy * 0.14, 3.08), "iron")
    a.cylinder(0.3, 0.2, (0, 0, 3.49), "iron", radius_top=0.05, segments=4, rot=(0, 0, 45))
    a.sphere(0.045, (0, 0, 3.72), "gold", subdivisions=1)
    a.sphere(0.5, (0, 0, 3.58), "snow", subdivisions=2, scale=(0.5, 0.5, 0.2), flat_base=True,
             bumpiness=0.15, seed=4.2, gradient=False)
    # Cross arm with a wreath
    a.cylinder(0.022, 0.7, (-0.35, 0, 2.55), "iron", rot=(0, 90, 0), segments=8)
    wreath(a, (0, -0.09, 2.2), (90, 0, 0), radius=0.22)
    # Snow drift at the foot
    a.mound(0.6, 0.6, 0.16, (0, 0, 0), seed=7.7)
    return a


def make_house_cottage():
    a = Asset("house_cottage")
    h = House(a, width=7.0, depth=5.0, wall_height=2.7, roof_height=2.5,
              wall_color="wall_cream", roof_color="roof_tile")
    h.door("front", -0.2, color="red")
    h.window("front", -2.3, 1.75, shutters="wall_red")
    h.window("front", 2.2, 1.75, shutters="wall_red")
    h.window("back", -1.8, 1.75)
    h.window("back", 1.8, 1.75)
    h.window("left", 0.0, 1.75)
    h.window("right", 0.0, 1.75)
    h.window("left", 0.0, 3.9, width=0.6, height=0.7)
    h.window("right", 0.0, 3.9, width=0.6, height=0.7)
    h.chimney(2.2, 0.9)
    h.eave_lights("front")
    return a


def make_house_townhouse():
    a = Asset("house_townhouse")
    h = House(a, width=5.6, depth=5.4, wall_height=5.2, roof_height=3.0,
              wall_color="wall_teal", roof_color="roof_slate")
    h.door("front", -1.3, color="wall_mustard")
    h.window("front", 1.2, 1.7, width=1.3, height=1.2)
    for x in (-1.5, 1.5):
        h.window("front", x, 4.2, shutters="trim_white")
        h.window("back", x, 4.2)
        h.window("back", x, 1.7)
    for face in ("left", "right"):
        h.window(face, -1.2, 1.7)
        h.window(face, 1.2, 4.2)
        h.window(face, 0.0, 6.6, width=0.6, height=0.7)
    # Band between the two storeys
    a.box((5.72, 5.52, 0.14), (0, 0, 2.95), "trim_white", bevel=0.03)
    h.chimney(-1.6, -0.8, color="stone")
    h.eave_lights("front")
    return a


def make_house_bakery():
    a = Asset("house_bakery")
    h = House(a, width=9.0, depth=5.2, wall_height=3.0, roof_height=2.4,
              wall_color="wall_red", roof_color="roof_slate")
    h.door("front", 3.0, color="wood_dark")
    # Big shopfront window with a striped awning
    h.window("front", -1.6, 1.75, width=4.0, height=1.5)
    for i in range(8):
        a.box((0.56, 1.25, 0.06), (-3.56 + i * 0.56, -3.1, 2.98), "red" if i % 2 == 0 else "trim_white",
              rot=(-22, 0, 0), centered=True)
    a.box((4.5, 1.1, 0.1), (-1.6, -3.12, 3.07), "snow", rot=(-22, 0, 0), centered=True,
          bevel=0.045, bevel_segments=3)
    # Hanging sign
    a.box((0.06, 0.9, 0.06), (4.2, -3.0, 2.9), "iron", centered=True)
    a.box((0.06, 0.7, 0.5), (4.2, -3.05, 2.55), "wall_mustard", centered=True, bevel=0.02)
    h.window("back", -2.5, 1.8)
    h.window("back", 2.5, 1.8)
    h.window("left", 0.0, 1.8)
    h.window("right", 0.0, 1.8)
    h.window("left", 0.0, 4.1, width=0.6, height=0.7)
    h.window("right", 0.0, 4.1, width=0.6, height=0.7)
    h.chimney(-2.8, 1.0)
    h.chimney(1.2, -0.9, width=0.55)
    h.eave_lights("front")
    return a


def make_chapel():
    a = Asset("chapel")
    h = House(a, width=9.0, depth=5.5, wall_height=4.2, roof_height=3.6,
              wall_color="wall_cream", roof_color="roof_slate", overhang=0.3)
    for x in (-2.8, -0.6, 1.6):
        h.window("front", x, 2.5, width=0.7, height=2.0)
        h.window("back", x, 2.5, width=0.7, height=2.0)
    h.window("right", 0.0, 3.2, width=1.0, height=2.4)
    # Bell tower at the left end, with the entrance
    tx = -4.5 - 1.3
    a.box((3.2, 3.2, 0.7), (tx, 0, -0.4), "stone", bevel=0.04)
    a.box((3.0, 3.0, 9.0), (tx, 0, 0.3), "wall_cream", bevel=0.03)
    a.box((3.2, 3.2, 0.2), (tx, 0, 6.6), "stone", bevel=0.04)
    a.box((3.3, 3.3, 0.25), (tx, 0, 9.3), "stone", bevel=0.04)
    # Spire with snow
    a.cylinder(2.25, 4.2, (tx, 0, 9.5), "roof_slate", radius_top=0.06, segments=4, rot=(0, 0, 45))
    a.cylinder(1.3, 2.45, (tx, 0, 11.35), "snow", radius_top=0.1, segments=4, rot=(0, 0, 45), bevel=0.05)
    a.box((0.08, 0.08, 0.8), (tx, 0, 13.6), "gold")
    a.box((0.45, 0.08, 0.08), (tx, 0, 14.05), "gold")
    # Belfry openings (lit) and a round window
    for face_rot, off in (((0, 0, 0), (0, -1.5)), ((0, 0, 0), (0, 1.5)), ((0, 0, 90), (-1.5, 0)), ((0, 0, 90), (1.5, 0))):
        loc = (tx + off[0], off[1], 7.9)
        a.box((0.8, 0.12, 1.4), loc, "trim_white", rot=face_rot, centered=True, bevel=0.02)
        a.box((0.6, 0.16, 1.2), loc, "glow_warm", rot=face_rot, centered=True, glow=True)
    a.cylinder(0.62, 0.1, (tx, -1.48, 5.2), "trim_white", rot=(90, 0, 0), segments=20)
    a.cylinder(0.5, 0.14, (tx, -1.47, 5.2), "glow_gold", rot=(90, 0, 0), segments=20, glow=True)
    # Double doors on the tower front
    a.box((1.9, 0.1, 2.7), (tx, -1.5, 1.65), "trim_white", centered=True, bevel=0.02)
    for side in (-1, 1):
        a.box((0.82, 0.1, 2.5), (tx + side * 0.43, -1.54, 1.55), "wood_dark", centered=True, bevel=0.02)
    a.box((2.6, 0.9, 0.22), (tx, -1.9, 0.2), "stone", centered=True, bevel=0.03)
    a.box((2.5, 0.8, 0.08), (tx, -1.9, 0.34), "snow", centered=True, bevel=0.035)
    wreath(a, (tx, -1.66, 3.35), (90, 0, 0), radius=0.34)
    return a


# The rink is a broad arc of ice curving round the front (south side) of the village.
# It is modelled around the village centre, so it is placed at [0, 0] with no rotation.
# Angles are map angles: 0 is east, 90 north, 270 south. The skaters' loop in
# config/christmas.yaml is laid out inside these numbers.
RINK_INNER, RINK_OUTER = 9.5, 16.5
RINK_START_DEG, RINK_END_DEG = 232.0, 338.0


def rink_outline(grow=0.0, step_deg=2.0):
    """The rink's outline, anticlockwise: outer edge, rounded east end, inner edge, rounded west end."""
    mid = (RINK_INNER + RINK_OUTER) / 2
    half = (RINK_OUTER - RINK_INNER) / 2 + grow
    points = []
    steps = int(round((RINK_END_DEG - RINK_START_DEG) / step_deg))
    for i in range(steps + 1):
        a = math.radians(RINK_START_DEG + (RINK_END_DEG - RINK_START_DEG) * i / steps)
        points.append(((mid + half) * math.cos(a), (mid + half) * math.sin(a)))
    for end_deg, sign in ((RINK_END_DEG, 1.0), (RINK_START_DEG, -1.0)):
        a = math.radians(end_deg)
        radial = Vector((math.cos(a), math.sin(a)))
        along = Vector((-math.sin(a), math.cos(a))) * sign
        centre = radial * mid
        # Half circle from the edge just drawn round to the other edge
        for k in range(1, 12):
            b = math.pi * k / 12
            p = centre + radial * (sign * half * math.cos(b)) + along * (half * math.sin(b))
            points.append((p.x, p.y))
        if sign > 0:
            for i in range(steps + 1):
                a2 = math.radians(RINK_END_DEG - (RINK_END_DEG - RINK_START_DEG) * i / steps)
                points.append(((mid - half) * math.cos(a2), (mid - half) * math.sin(a2)))
    return points


def make_ice_rink():
    a = Asset("ice_rink")
    a.prism(rink_outline(), 0.0, 0.06, "ice", gradient=False)
    # Snow bank around the ice
    a.ridge(rink_outline(grow=0.2, step_deg=3.0), 0.02, 0.26, 0.27, "snow")
    # Lantern posts along the outer edge with fairy lights strung between them
    posts = []
    count = 10
    for i in range(count):
        ang = math.radians(RINK_START_DEG + (RINK_END_DEG - RINK_START_DEG) * i / (count - 1))
        p = Vector(((RINK_OUTER + 0.6) * math.cos(ang), (RINK_OUTER + 0.6) * math.sin(ang), 0))
        posts.append(p)
        a.cylinder(0.06, 2.4, p, "wood_dark", segments=8)
        a.sphere(0.1, p + Vector((0, 0, 2.45)), "glow_warm", subdivisions=1, glow=True)
        a.mound(0.4, 0.4, 0.14, p, seed=i * 1.7, segments=10, rings=4)
    for p, q in zip(posts, posts[1:]):
        fairy_lights(a, p + Vector((0, 0, 2.3)), q + Vector((0, 0, 2.3)), 10, sag=0.45, radius=0.06)
    return a


def make_skater(name, coat, hat, scarf, legs="roof_slate"):
    """A skater mid-glide: weight on one leg, the other trailing, arms out for balance.
    Faces -Y, standing on the blade under the origin."""
    a = Asset(name)
    # Standing leg and its skate
    a.limb((0.1, -0.03, 0.14), (0.1, 0.0, 0.84), 0.075, legs, radius_end=0.095)
    a.box((0.11, 0.27, 0.13), (0.1, -0.07, 0.03), "trim_white", bevel=0.02)
    a.box((0.022, 0.31, 0.035), (0.1, -0.07, 0.0), "iron")
    # Trailing leg, lifted behind
    a.limb((-0.12, 0.52, 0.42), (-0.1, 0.02, 0.84), 0.07, legs, radius_end=0.095)
    a.box((0.11, 0.27, 0.13), (-0.12, 0.62, 0.36), "trim_white", rot=(-38, 0, 0), bevel=0.02)
    a.box((0.022, 0.31, 0.035), (-0.12, 0.64, 0.325), "iron", rot=(-38, 0, 0))
    # Coat: leaning into the glide, flaring a little at the hem
    a.limb((0.0, 0.03, 0.74), (0.0, -0.13, 1.4), 0.25, coat, radius_end=0.17, segments=14)
    # Arms out to the sides, mittens on the ends
    for sx, hand in ((1, (0.5, -0.28, 1.08)), (-1, (-0.47, 0.12, 1.14))):
        shoulder = (sx * 0.19, -0.11, 1.33)
        a.limb(shoulder, hand, 0.07, coat, radius_end=0.055)
        a.sphere(0.07, hand, scarf, subdivisions=1)
    # Head, bobble hat, scarf with a tail streaming behind
    head = Vector((0.0, -0.16, 1.58))
    a.sphere(0.16, head, "skin", subdivisions=2)
    for sx in (-1, 1):  # eyes, so it's clear which way they're looking
        a.sphere(0.024, head + Vector((sx * 0.06, -0.147, 0.0)), "iron", subdivisions=1)
    a.sphere(0.175, head + Vector((0, 0.01, 0.06)), hat, subdivisions=2, flat_base=True, scale=(1, 1, 0.95))
    a.torus(0.165, 0.035, head + Vector((0, 0.01, 0.075)), "trim_white", major_segments=14, minor_segments=6)
    a.sphere(0.06, head + Vector((0, 0.01, 0.25)), "trim_white", subdivisions=1)
    a.torus(0.13, 0.055, (0.0, -0.13, 1.42), scarf, major_segments=12, minor_segments=6)
    a.limb((0.06, -0.02, 1.42), (0.12, 0.42, 1.36), 0.05, scarf, radius_end=0.035, segments=6)
    return a


def make_villager(name, coat, hat, scarf, pose="down", legs="roof_slate"):
    """Someone standing and watching. Faces -Y. Poses: "down" (arms by their sides),
    "wave" (one arm up), "mug" (both hands round a hot drink)."""
    a = Asset(name)
    for sx in (-1, 1):
        a.limb((sx * 0.1, 0.0, 0.1), (sx * 0.1, 0.0, 0.84), 0.08, legs, radius_end=0.095)
        a.box((0.12, 0.28, 0.13), (sx * 0.1, -0.04, 0.0), "wood_dark", bevel=0.025)
    a.limb((0.0, 0.0, 0.72), (0.0, -0.02, 1.4), 0.26, coat, radius_end=0.17, segments=14)

    hands = {
        "down": ((0.31, -0.02, 0.95), (-0.31, -0.02, 0.95)),
        "wave": ((0.31, -0.02, 0.95), (-0.44, -0.1, 1.74)),
        "mug": ((0.07, -0.3, 1.16), (-0.07, -0.3, 1.16)),
    }[pose]
    for sx, hand in zip((1, -1), hands):
        a.limb((sx * 0.19, -0.02, 1.33), hand, 0.07, coat, radius_end=0.055)
        a.sphere(0.07, hand, scarf, subdivisions=1)
    if pose == "mug":
        a.cylinder(0.055, 0.11, (0.0, -0.34, 1.13), "trim_white", segments=10)

    head = Vector((0.0, -0.03, 1.58))
    a.sphere(0.16, head, "skin", subdivisions=2)
    for sx in (-1, 1):  # eyes, so it's clear which way they're looking
        a.sphere(0.024, head + Vector((sx * 0.06, -0.147, 0.0)), "iron", subdivisions=1)
    a.sphere(0.175, head + Vector((0, 0.01, 0.06)), hat, subdivisions=2, flat_base=True, scale=(1, 1, 0.95))
    a.torus(0.165, 0.035, head + Vector((0, 0.01, 0.075)), "trim_white", major_segments=14, minor_segments=6)
    a.sphere(0.06, head + Vector((0, 0.01, 0.25)), "trim_white", subdivisions=1)
    a.torus(0.13, 0.055, (0.0, -0.02, 1.42), scarf, major_segments=12, minor_segments=6)
    a.limb((0.07, -0.15, 1.42), (0.08, -0.2, 1.08), 0.05, scarf, radius_end=0.04, segments=6)
    return a


def make_ice_fisher():
    """A man sitting on a ball of snow, fishing through a hole in the ice 1.7 m in front of
    him. Faces -Y; the origin is on the ice under the snowball."""
    a = Asset("ice_fisher")
    a.sphere(0.52, (0, 0.05, 0.4), "snow", subdivisions=3, bumpiness=0.1, seed=4.2, scale=(1.0, 1.0, 0.9))
    # Legs: thighs out in front, shins down to his boots
    for sx in (-1, 1):
        a.limb((sx * 0.11, -0.02, 0.9), (sx * 0.14, -0.5, 0.86), 0.1, "roof_slate", radius_end=0.085)
        a.limb((sx * 0.14, -0.5, 0.86), (sx * 0.14, -0.56, 0.16), 0.085, "roof_slate", radius_end=0.075)
        a.box((0.13, 0.3, 0.15), (sx * 0.14, -0.62, 0.0), "wood_dark", bevel=0.03)
    # Coat, hunched a little over the rod
    a.limb((0.0, 0.04, 0.84), (0.0, -0.1, 1.42), 0.27, "wall_mustard", radius_end=0.19, segments=14)
    hands = Vector((0.0, -0.46, 1.04))
    for sx in (-1, 1):
        a.limb((sx * 0.2, -0.1, 1.34), hands + Vector((sx * 0.07, 0, 0)), 0.075, "wall_mustard", radius_end=0.06)
        a.sphere(0.07, hands + Vector((sx * 0.07, 0, 0)), "wood_dark", subdivisions=1)
    # Head, trapper hat with ear flaps, scarf
    head = Vector((0.0, -0.15, 1.6))
    a.sphere(0.16, head, "skin", subdivisions=2)
    for sx in (-1, 1):  # eyes, so it's clear which way they're looking
        a.sphere(0.024, head + Vector((sx * 0.06, -0.147, 0.0)), "iron", subdivisions=1)
    a.sphere(0.18, head + Vector((0, 0.01, 0.06)), "wood", subdivisions=2, flat_base=True)
    for sx in (-1, 1):
        a.box((0.05, 0.17, 0.2), head + Vector((sx * 0.165, 0.02, -0.14)), "wood", bevel=0.02)
    a.box((0.3, 0.05, 0.09), head + Vector((0, -0.165, 0.06)), "trim_white", bevel=0.02)
    a.torus(0.13, 0.055, (0.0, -0.12, 1.44), "red", major_segments=12, minor_segments=6)
    # Rod and line down to the hole
    tip = Vector((0.0, -1.62, 1.72))
    hole = Vector((0.0, -1.7, 0.0))
    a.limb(hands + Vector((0, 0.12, -0.06)), tip, 0.022, "wood_dark", radius_end=0.008, segments=6)
    a.limb(tip, hole + Vector((0, 0, 0.02)), 0.006, "iron", segments=4)
    a.sphere(0.035, hole + Vector((0, 0, 0.05)), "red", subdivisions=1)     # float
    # The hole: dark water with a rim of chipped ice and snow
    a.cylinder(0.4, 0.012, hole + Vector((0, 0, 0.004)), "water", segments=20, gradient=False)
    a.torus(0.44, 0.06, hole + Vector((0, 0, 0.02)), "snow", major_segments=20, minor_segments=6,
            scale=(1, 1, 0.8))
    # Bucket for the catch, and one already landed
    a.cylinder(0.15, 0.3, (0.72, -0.45, 0.0), "wall_teal", radius_top=0.19, segments=14)
    a.torus(0.19, 0.015, (0.72, -0.45, 0.3), "iron", major_segments=14, minor_segments=5)
    a.sphere(0.07, (0.62, -1.0, 0.05), "concrete", subdivisions=1, scale=(2.6, 0.9, 0.7))
    a.limb((0.8, -1.0, 0.05), (0.9, -1.0, 0.05), 0.012, "concrete", radius_end=0.07, segments=6)
    return a


def make_market_stall():
    a = Asset("market_stall")
    a.box((2.6, 1.2, 0.95), (0, 0, 0), "wood", bevel=0.03)
    a.box((2.8, 1.4, 0.07), (0, 0, 0.95), "wood_dark", bevel=0.02)
    for sx in (-1, 1):
        for sy, top in ((-1, 2.25), (1, 2.75)):
            a.box((0.1, 0.1, top), (sx * 1.25, sy * 0.6, 0), "wood_dark", bevel=0.015)
    # Striped, sloping canopy with snow on it
    for i in range(8):
        a.box((0.375, 1.9, 0.05), (-1.3125 + i * 0.375, 0, 2.52), "red" if i % 2 == 0 else "trim_white",
              rot=(-22.6, 0, 0), centered=True)
    a.box((2.85, 1.7, 0.12), (0, 0.03, 2.61), "snow", rot=(-22.6, 0, 0), centered=True,
          bevel=0.05, bevel_segments=3)
    # Goods on the counter
    rng = random.Random(11)
    for i in range(6):
        size = rng.uniform(0.18, 0.3)
        a.box((size, size, size), (-1.0 + i * 0.4, rng.uniform(-0.25, 0.25), 1.02),
              rng.choice(["red", "green", "gold", "wall_teal"]), rot=(0, 0, rng.uniform(0, 45)), bevel=0.02)
    # Lantern and lights
    a.sphere(0.13, (0, -0.55, 2.0), "glow_warm", subdivisions=2, glow=True)
    a.cylinder(0.012, 0.25, (0, -0.55, 2.1), "iron", segments=6)
    fairy_lights(a, (-1.25, -0.68, 2.2), (1.25, -0.68, 2.2), 11, sag=0.2)
    return a


def make_fence():
    a = Asset("fence")
    length = 2.4
    for x in (-length / 2, length / 2):
        a.box((0.14, 0.14, 1.15), (x, 0, -0.1), "wood_dark", bevel=0.02)
        snow_cap(a, (0.2, 0.2), (x, 0, 1.05), thickness=0.1, seed=x)
    for z in (0.35, 0.8):
        a.box((length, 0.05, 0.12), (0, 0, z), "wood", bevel=0.015)
    for i in range(5):
        x = -length / 2 + length * (i + 1) / 6
        a.box((0.12, 0.04, 0.95), (x, -0.045, 0.05), "wood", bevel=0.015)
    a.box((length - 0.2, 0.09, 0.06), (0, 0, 0.92), "snow", bevel=0.028)
    return a


def make_bench():
    a = Asset("bench")
    for x in (-0.7, 0.7):
        a.box((0.07, 0.5, 0.45), (x, 0, 0), "iron", bevel=0.015)
        a.box((0.07, 0.07, 0.5), (x, 0.24, 0.42), "iron", rot=(-12, 0, 0), bevel=0.015)
    for i in range(3):
        a.box((1.7, 0.13, 0.04), (0, -0.17 + i * 0.16, 0.45), "wood", bevel=0.012)
    for i in range(2):
        a.box((1.7, 0.04, 0.13), (0, 0.29 + i * 0.035, 0.6 + i * 0.17), "wood", rot=(-12, 0, 0), bevel=0.012)
    a.box((1.6, 0.42, 0.07), (0, -0.02, 0.49), "snow", bevel=0.03, bevel_segments=3)
    a.box((1.6, 0.07, 0.05), (0, 0.33, 0.93), "snow", bevel=0.022)
    return a


def make_snow_pile(name, size, seed):
    a = Asset(name)
    a.mound(size[0], size[1], size[2], (0, 0, 0), seed=seed, bumpiness=0.35, rings=9, segments=28)
    # A second, smaller heap off to one side breaks up the silhouette
    a.mound(size[0] * 0.55, size[1] * 0.6, size[2] * 0.7, (size[0] * 0.45, -size[1] * 0.3, 0),
            seed=seed + 4.0, bumpiness=0.35, rings=7, segments=22)
    return a


def make_snow_ground():
    """Gently rolling disc of snow for the village to sit on, with a cobbled plaza in the middle
    and a level ring for the train track."""
    a = Asset("snow_ground")
    radius, rings, segments = 30.0, 30, 80
    # The train track circles the village in this band (metres from the centre): keep it level
    track_band = (19.0, 24.5)

    def smoothstep(edge0, edge1, value):
        t = max(0.0, min(1.0, (value - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)

    bm = bmesh.new()
    centre = bm.verts.new((0, 0, 0))
    grid = []
    for r in range(1, rings + 1):
        rr = radius * r / rings
        ring = []
        for s in range(segments):
            ang = 2 * math.pi * s / segments
            x, y = rr * math.cos(ang), rr * math.sin(ang)
            edge = r / rings
            # Low bumps that grow towards the rim, then fall away at the very edge
            bump = 0.22 * noise.noise(Vector((x * 0.11, y * 0.11, 3.3))) * min(1.0, edge * 1.6)
            bump *= 1.0 - smoothstep(track_band[0] - 2.0, track_band[0], rr) * (1.0 - smoothstep(track_band[1], track_band[1] + 2.0, rr))
            z = bump - 0.5 * max(0.0, edge - 0.9) ** 2 * 100 * 0.12
            ring.append(bm.verts.new((x, y, z)))
        grid.append(ring)
    for s in range(segments):
        bm.faces.new((centre, grid[0][s], grid[0][(s + 1) % segments]))
    for r in range(rings - 1):
        for s in range(segments):
            s2 = (s + 1) % segments
            bm.faces.new((grid[r][s], grid[r + 1][s], grid[r + 1][s2], grid[r][s2]))
    a.add(bm, "snow_shadow", gradient=True)
    # Cobbled plaza, just proud of the snow
    a.cylinder(4.5, 0.1, (0, 0, -0.02), "cobble", segments=40, bevel=0.03, gradient=False)
    return a


def make_globe_base():
    """The wooden stand under the snow globe. Unlike the other assets its top, not its bottom,
    is at the origin: it hangs below the village, which the app lifts to make room."""
    a = Asset("globe_base")
    height, top, bottom = 4.0, 31.6, 33.4
    a.cylinder(bottom, height, (0, 0, -height - 0.2), "wood_dark", radius_top=top, segments=96)
    a.torus(top + 0.05, 0.4, (0, 0, -0.35), "gold", major_segments=96, minor_segments=8)
    a.torus(bottom, 0.5, (0, 0, -height + 0.2), "gold", major_segments=96, minor_segments=8)
    return a


def build_all_assets():
    return [
        make_pine_tree("pine_tree_small", height=3.2, radius=1.15, tiers=3, seed=1),
        make_pine_tree("pine_tree_medium", height=5.0, radius=1.6, tiers=4, seed=2),
        make_pine_tree("pine_tree_tall", height=7.5, radius=2.1, tiers=5, seed=3),
        make_lamp_post(),
        make_house_cottage(),
        make_house_townhouse(),
        make_house_bakery(),
        make_chapel(),
        make_market_stall(),
        make_ice_rink(),
        make_skater("skater_red", coat="red", hat="green", scarf="trim_white"),
        make_skater("skater_blue", coat="coat_blue", hat="red", scarf="gold"),
        make_skater("skater_green", coat="green", hat="gold", scarf="red"),
        make_ice_fisher(),
        make_villager("villager_red", coat="red", hat="green", scarf="trim_white", pose="down"),
        make_villager("villager_blue", coat="coat_blue", hat="gold", scarf="red", pose="wave"),
        make_villager("villager_teal", coat="wall_teal", hat="red", scarf="gold", pose="mug"),
        make_villager("villager_mustard", coat="wall_mustard", hat="coat_blue", scarf="green", pose="down"),
        make_villager("villager_green", coat="green", hat="red", scarf="gold", pose="wave"),
        make_fence(),
        make_bench(),
        make_snow_pile("snow_pile_a", (1.6, 1.3, 0.9), seed=5.0),
        make_snow_pile("snow_pile_b", (2.6, 1.7, 0.7), seed=9.0),
        make_snow_ground(),
        make_globe_base(),
    ]


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def export_asset(objects, name):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    path = os.path.join(MODEL_DIR, name + ".obj")
    bpy.ops.wm.obj_export(
        filepath=path,
        export_selected_objects=True,
        apply_modifiers=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        global_scale=100.0,          # metres -> centimetres, like the WillowBoxArt pack
        export_uv=True,
        export_normals=True,
        export_materials=True,
        export_triangulated_mesh=True,
        path_mode="STRIP",
    )
    # Replace Blender's .mtl with a minimal one whose texture path is relative to the repo root
    with open(os.path.join(MODEL_DIR, name + ".mtl"), "w") as f:
        f.write("# Generated by tools/blender/generate_village.py\n\n"
                f"newmtl {MATERIAL_NAME}\n"
                "Ka 1.000000 1.000000 1.000000\n"
                "Kd 1.000000 1.000000 1.000000\n"
                "Ks 0.000000 0.000000 0.000000\n"
                "illum 1\n"
                f"map_Kd {PALETTE_MTL_PATH}\n")
    return path


def triangle_count(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    count = sum(len(p.vertices) - 2 for p in mesh.polygons)
    obj.to_mesh_clear()
    return count


# ----------------------------------------------------------------------------
# Preview renders
# ----------------------------------------------------------------------------
def make_material(name, image, emission_strength=0.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    if emission_strength > 0.0:
        links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return material


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_previews(placed):
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    scene = bpy.context.scene
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("Night")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.02, 0.035, 0.08, 1.0)
    background.inputs["Strength"].default_value = 1.0
    scene.world = world

    moon = bpy.data.objects.new("Moonlight", bpy.data.lights.new("Moonlight", "SUN"))
    moon.data.energy = 2.2
    moon.data.color = (0.72, 0.82, 1.0)
    moon.rotation_euler = (math.radians(52), 0, math.radians(35))
    scene.collection.objects.link(moon)

    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.lens = 40
    scene.collection.objects.link(camera)
    scene.camera = camera

    shots = {
        "overview": ((30, -46, 26), (0, 2, 2)),
        "street": ((-2, -24, 5.5), (-3, 4, 3.5)),
        "details": ((-1, -9, 3.2), (-11, 3, 2.6)),
    }
    for name, (position, target) in shots.items():
        camera.location = position
        look_at(camera, target)
        scene.render.filepath = os.path.join(PREVIEW_DIR, f"village_preview_{name}.png")
        bpy.ops.render.render(write_still=True)
        print("Rendered", scene.render.filepath)


# Where each asset goes in the preview scene: (x, y, rotation about Z in degrees)
PREVIEW_LAYOUT = {
    "snow_ground": [(0, 0, 0)],
    "globe_base": [(0, 0, 0)],
    "chapel": [(1, 15, 0)],
    "house_cottage": [(-13, 6, 20)],
    "house_townhouse": [(-13, -4, 75)],
    "house_bakery": [(13, 9, -25)],
    "market_stall": [(-5, -1, 20), (5.5, 0.5, -25)],
    "ice_rink": [(0, 0, 0)],
    "skater_red": [(-4, -12.5, 80)],
    "skater_blue": [(3, -13.5, 100)],
    "skater_green": [(9, -9.5, 130)],
    "ice_fisher": [(-10.17, -8.42, 50)],
    "villager_red": [(-2.0, -17.8, 0)],
    "villager_blue": [(2.5, 5.2, 180)],
    "villager_teal": [(-0.8, -8.7, 180)],
    "lamp_post": [(-3, 4, 0), (3, 4, 0), (-7, -6, 0), (3.5, -4, 0), (17, -1, 0)],
    "pine_tree_tall": [(-8, 16, 0), (10, 18, 40), (-19, 1, 80), (19, 3, 10)],
    "pine_tree_medium": [(-17, 11, 0), (19, 14, 30), (-16, -11, 60), (4, -19, 0), (20, -10, 0)],
    "pine_tree_small": [(-9, 0, 0), (7, 5, 50), (-1, -8, 0), (15, -16, 20), (-14, -17, 0)],
    "fence": [(-1.2, -9.5, 0), (1.2, -9.5, 0), (3.6, -9.5, 0)],
    "bench": [(0, 5.2, 0), (4.5, -3.2, -150)],
    "snow_pile_a": [(-4, 7, 0), (8, 1, 60)],
    "snow_pile_b": [(-10, -8, 30), (6, 12, 0)],
}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    palette = write_palette_image()

    export_material = bpy.data.materials.new(MATERIAL_NAME)
    main_material = make_material("preview_main", palette)
    glow_material = make_material("preview_glow", palette, emission_strength=2.2)

    print(f"\n{'asset':<20}{'triangles':>10}{'glow tris':>11}")
    built = {}
    for asset in build_all_assets():
        objects = asset.build_objects(scene.collection)
        for obj in objects:
            obj.data.materials.append(export_material)
        export_asset(objects, asset.name)
        tris = {bool(o["glow"]): triangle_count(o) for o in objects}
        print(f"{asset.name:<20}{tris.get(False, 0):>10}{tris.get(True, 0):>11}")
        built[asset.name] = objects

    if not RENDER_PREVIEW:
        return

    # Lay the assets out as a little village and render it
    for name, objects in built.items():
        placements = PREVIEW_LAYOUT.get(name, [])
        for obj in objects:
            obj.data.materials.clear()
            obj.data.materials.append(glow_material if obj["glow"] else main_material)
            for i, (x, y, rz) in enumerate(placements):
                instance = obj if i == 0 else obj.copy()
                if i > 0:
                    scene.collection.objects.link(instance)
                instance.location = (x, y, 0)
                instance.rotation_euler = (0, 0, math.radians(rz))
            if not placements:
                obj.hide_render = True
    render_previews(built)


if __name__ == "__main__":
    main()
