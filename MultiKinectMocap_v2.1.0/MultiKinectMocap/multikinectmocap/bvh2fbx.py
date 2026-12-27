"""Runs inside Blender: BVH -> FBX (armature + simple skinned body) for Unity / Unreal Engine."""
import sys

import bpy
from mathutils import Vector


def convert(src, dst, fps):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = int(round(fps))
    sc.render.fps_base = sc.render.fps / fps
    bpy.ops.import_anim.bvh(filepath=src, global_scale=0.01, frame_start=1, use_fps_scale=False,
                            update_scene_fps=False, update_scene_duration=True, rotate_mode="QUATERNION",
                            axis_forward="-Z", axis_up="Y")
    arm = bpy.context.object
    arm.name = arm.data.name = "Armature"
    act = arm.animation_data.action
    sc.frame_start, sc.frame_end = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    act.name = "Mocap"
    # a light box-man: Unreal only builds a Skeleton asset when there is a skinned mesh
    verts, faces, groups = [], [], {}
    for b in arm.data.bones:
        a, c = b.head_local.copy(), b.tail_local.copy()
        d = c - a
        if d.length < 1e-4:
            continue
        finger = any(f in b.name for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"))
        r = .009 if finger else {"Hips": .11, "Spine": .11, "Chest": .12, "Neck": .045, "Head": .085}.get(
            b.name, .04 if "Arm" in b.name or "Hand" in b.name or "Shoulder" in b.name else .055)
        z = d.normalized()
        x = z.cross(Vector((0, 1, 0)) if abs(z.y) < .9 else Vector((1, 0, 0))).normalized() * r
        y = z.cross(x).normalized() * r * .8
        n = len(verts)
        for e in (a, c):
            verts += [e + x * i + y * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces += [(n, n + 3, n + 2, n + 1), (n + 4, n + 5, n + 6, n + 7)] + [(n + i, n + (i + 1) % 4, n + 4 + (i + 1) % 4, n + 4 + i) for i in range(4)]
        groups[b.name] = list(range(n, n + 8))
    me = bpy.data.meshes.new("Mannequin")
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    ob = bpy.data.objects.new("Mannequin", me)
    sc.collection.objects.link(ob)
    ob.matrix_world = arm.matrix_world
    for k, v in groups.items():
        ob.vertex_groups.new(name=k).add(v, 1.0, "REPLACE")
    ob.parent = arm
    ob.matrix_parent_inverse = arm.matrix_world.inverted()
    ob.modifiers.new("Armature", "ARMATURE").object = arm
    me.materials.append(bpy.data.materials.new("Mannequin"))
    bpy.ops.export_scene.fbx(filepath=dst, object_types={"ARMATURE", "MESH"}, add_leaf_bones=False, bake_anim=True,
                             bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0,
                             primary_bone_axis="Y", secondary_bone_axis="X", apply_scale_options="FBX_SCALE_ALL",
                             mesh_smooth_type="FACE")


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    convert(a[0], a[1], float(a[2]))
