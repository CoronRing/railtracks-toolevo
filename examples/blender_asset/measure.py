"""Blender-side check: import a GLB, measure it, render a preview, write a JSON report.

Run: blender -b --factory-startup --python measure.py -- <asset.glb> <preview.png> <report.json> <view>
"""

import json
import math
import sys

import bpy
from mathutils import Vector

VIEWS = {
    "three_quarter": (1.0, -1.25, 0.8),
    "front": (0.0, -1.0, 0.12),
    "side": (1.0, 0.0, 0.12),
    "top": (0.02, -0.02, 1.0),
}

glb, preview, report_path, view = sys.argv[sys.argv.index("--") + 1 :][:4]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
depsgraph = bpy.context.evaluated_depsgraph_get()
tris = 0
lo = Vector((math.inf,) * 3)
hi = Vector((-math.inf,) * 3)
for obj in meshes:
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    mesh.calc_loop_triangles()
    tris += len(mesh.loop_triangles)
    for v in mesh.vertices:
        w = ev.matrix_world @ v.co
        lo = Vector(map(min, lo, w))
        hi = Vector(map(max, hi, w))
    ev.to_mesh_clear()

report = {"meshes": len(meshes), "triangles": tris}
if meshes:
    size = hi - lo
    center = (lo + hi) / 2
    report |= {"size_m": [round(x, 3) for x in size], "min_z": round(lo.z, 3)}
    radius = max(size.length, 0.01)
    direction = Vector(VIEWS[view]).normalized()
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    bpy.context.scene.collection.objects.link(camera)
    camera.location = center + direction * radius * 1.9
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.filepath = preview
    bpy.ops.render.render(write_still=True)

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f)
