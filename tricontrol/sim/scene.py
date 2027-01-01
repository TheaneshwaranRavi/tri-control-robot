"""Primitive-only MJCF for a sorting station. Dimensions in metres, angles in radians."""
from math import cos, sin, pi
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

TABLE_Z = .52
CAN_RADIUS = .046
CAN_HALF = .055
CANS = ("coral", "blue", "yellow")
BIN = (.10, .775)
BIN_HALF = (.247, .152)
BIN_FLOOR = TABLE_Z + .016
TABLES = ((.772, 0, .24, .405), (*BIN, .34, .232))
OBSTACLES = ((-1.42, 1.05, .26, .24), (1.55, -1.12, .32, .24),
             (-.54, -1.52, .23, .23), (2.43, 1.5, .38, .32))
ROOM = (3.4, 2.85)
SENSOR = (.56, .84, 1.12)           # lens of the counting sensor

PALETTE = {
    "ivory": "e9eee9", "fog": "bccdd1", "navy": "203546", "slate": "395668",
    "ink": "15232f", "alloy": "81949d", "rubber": "17202a", "mint": "17c5a6",
    "teal": "007f80", "timber": "d6a46b", "copper": "c56a33", "white": "f2f5f6", "graphite": "3a4650", "sky": "3fa9f5",
    "go": "2fd67b", "halt": "ff4b4b", "edge": "a8734c", "orange": "ff792c",
    "coral": "ee3548", "blue": "2472ef", "yellow": "ffca19", "lamp": "b9fff4",
}


def vec(values):
    return " ".join(f"{n:.8g}" for n in values)


def shape(parent, kind, pos, size, material, *, solid=False, **attrs):
    if not solid:
        attrs.update(contype="0", conaffinity="0", mass="0")
    return ET.SubElement(parent, "geom", type=kind, pos=vec(pos), size=vec(size),
                         material=material, **attrs)


def room(world):
    def box(pos, size, mat, **attrs):
        return shape(world, "box", pos, size, mat, **attrs)

    rx, ry = ROOM
    box((0, 0, -.042), (rx, ry, .042), "tiles", name="floor", solid=True)
    for sign in (-1, 1):
        for axis, extent in enumerate(ROOM):
            for z, h, color in ((1.15, 1.15, "fog"), (.20, .20, "slate"),
                                (.427, .027, "teal"), (.051, .051, "navy")):
                pos, size = [0, 0, z], [rx, ry, h]
                size[axis] = .05
                pos[axis] = sign * (extent + .05 - (.006 if z != 1.15 else 0)
                                    - (.007 if z == .051 else 0))
                box(pos, size, color, solid=z == 1.15, group=str(1 + 2*axis + (sign > 0)))
    # Recessed-looking illuminated panels along the far wall.
    def window(pos, size, mat):
        box(pos, size, mat, group="2")

    for y in (-1.83, 0, 1.83):
        window((rx-.025, y, 1.38), (.03, .76, .52), "slate")
        window((rx-.058, y, 1.38), (.005, .715, .475), "ivory")
        for dy in (-.24, .24):
            window((rx-.07, y+dy, 1.38), (.015, .016, .475), "alloy")
        window((rx-.08, y, .86), (.088, .78, .025), "navy")
    # Broken lane markings and corner brackets around the two workstations.
    for x in np.arange(-2.95, 3.05, .47):
        for y in (-.80, 1.29):
            box((x, y, .001), (.15, .012, .001), "ivory")
    for i, (x, y, a, b) in enumerate(TABLES):
        box((x, y, TABLE_Z-.032), (a, b, .032), "timber", name=f"bench{i}", solid=True)
        box((x, y, TABLE_Z-.077), (a-.012, b-.012, .013), "edge")
        for u in (-1, 1):
            for v in (-1, 1):
                p = (x+u*(a-.05), y+v*(b-.05))
                box((*p, .228), (.026, .026, .228), "slate", solid=True)
                box((*p, .027), (.033, .033, .027), "navy")
                color = "orange" if i == 0 else "teal"
                box((x+u*(a+.01), y+v*(b+.07), .002), (.08, .01, .002), color)
                box((x+u*(a+.08), y+v*(b+.01), .002), (.01, .06, .002), color)
    x, y = BIN
    a, b = BIN_HALF
    box((x, y, TABLE_Z+.008), (a+.016, b+.016, .008), "teal",
        name="bin_floor", solid=True)
    for sign in (-1, 1):
        for cx, cy, dx, dy in ((x+sign*(a+.008), y, .008, b),
                               (x, y+sign*(b+.008), a+.016, .008)):
            box((cx, cy, .571), (dx, dy, .04), "teal", solid=True)
            box((cx, cy, .611), (dx+.002, dy+.002, .004), "mint")
    # High contrast drop target and a white downward arrow on the front.
    for r, color, dz in ((.111, "ivory", 0), (.092, "mint", .0003), (.045, "ivory", .0006)):
        shape(world, "cylinder", (x, y, BIN_FLOOR+dz), (r, .0002), color)
    box((x, y-b-.017, .579), (.006, .002, .021), "ivory")
    for s in (-1, 1):
        box((x+s*.011, y-b-.017, .561), (.017, .002, .005), "ivory",
            euler=vec((0, -s*.72, 0)))
    # Counting sensor: a post outside the arm's reach, with the head above the lens.
    x, y, z = SENSOR
    shape(world, "cylinder", (x, y, .01), (.10, .01), "navy")
    shape(world, "cylinder", (x+.05, y+.05, z/2+.03), (.018, z/2+.03), "graphite")
    box((x+.015, y+.015, z+.045), (.065, .065, .035), "white", name="sensor_head")
    shape(world, "cylinder", (x, y, z+.006), (.032, .004), "sky", name="sensor_lens")
    for i, (x, y, a, b) in enumerate(OBSTACLES):
        h = (.45, .34, .29, .61)[i]
        box((x, y, h/2), (a, b, h/2), "slate", name=f"crate{i}", solid=True)
        for z in (.03, h-.03):
            box((x, y, z), (a+.01, b+.01, .024), "navy")
        for s in (-1, 1):
            box((x+s*.62*a, y, h/2), (.023, b+.006, h/2+.006), "orange")
        box((x, y, h+.003), (.08, .055, .004), "ivory")


def scene_xml(seed):
    root = ET.parse(Path(__file__).with_name("robot.xml")).getroot()
    asset, world = root.find("asset"), root.find("worldbody")
    for name, hex_color in PALETTE.items():
        rgb = [v/255 for v in bytes.fromhex(hex_color)]
        ET.SubElement(asset, "material", name=name, rgba=vec((*rgb, 1)),
                      emission=".4" if name in ("lamp", "go", "halt") else "0")
    room(world)
    rng = np.random.default_rng(seed)
    equality = ET.SubElement(root, "equality")
    for color, y in zip(CANS, (0, .234, -.234)):
        body = ET.SubElement(world, "body", name=color, pos=vec((.69, y, TABLE_Z+CAN_HALF)))
        ET.SubElement(body, "freejoint")
        shape(body, "cylinder", (0, 0, 0), (CAN_RADIUS, CAN_HALF), color,
              solid=True, mass=".135", name=color, friction=".9 .005 .001")
        for z in (-.041, .041):
            shape(body, "cylinder", (0, 0, z), (.0464, .004), "ivory")
        shape(body, "cylinder", (0, 0, .055), (.032, .0006), "ivory")
        theta = rng.uniform(-pi, pi)
        for j in range(3):
            phi = theta + j*2*pi/3
            shape(body, "cylinder", (.015*cos(phi), .015*sin(phi), .056), (.007, .0005), color)
        ET.SubElement(equality, "weld", name=color, body1="wrist", body2=color,
                      active="false", solref=".012 1", torquescale="1")
    return ET.tostring(root, encoding="unicode")
