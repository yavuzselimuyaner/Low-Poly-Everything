"""
Blender 5.3+ Authentic 1998 PlayStation 1 (PS1) 3D Scene & Shader Builder.

Can be executed:
  1. Directly inside a live Blender Python environment (e.g. Scripting tab or Blender MCP)
     by calling `build_ps1_blender_scene(obj_path=...)`.
  2. From CLI / desktop_app.py:
     `blender.exe --python blender_ps1_scene.py -- --obj path/to/model.obj --save-blend path/to/scene.blend`

Implements genuine 1998 PS1 hardware characteristics in Blender:
  - Nearest-Neighbor ('Closest') VRAM texture sampling (zero bilinear blur)
  - Flat/Faceted low-poly triangle normals + quantized 15-bit stepped diffuse lighting (no PBR specular/Fresnel)
  - Live World-Space GTE Integer Vertex Snapping (Geometry Nodes) that jitters vertices as the 3D model rotates
  - Optional toggleable 2D Pre-Rendered PS1 Backdrop plate (Resident Evil / Silent Hill style)
  - 120-frame 360-degree linear turntable animation (Frame 1 = Front View, press Spacebar in Blender to spin)
"""

import argparse
import math
import os
import sys
from typing import Optional


def _ensure_collection(name: str, parent=None):
    import bpy

    if parent is None:
        parent = bpy.context.scene.collection

    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if col.name not in parent.children:
        parent.children.link(col)
    return col


def _clear_collection_objects(col) -> None:
    import bpy

    for obj in list(col.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and getattr(data, "users", 1) == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)


def create_ps1_vram_material(mat_name: str, texture_path: str, unlit: bool = False):
    """
    Builds a hardware-accurate PS1 VRAM material:
      - Closest (Nearest-Neighbor) texel filtering
      - Zero PBR specular/metallic gloss
      - Quantized 8-band stepped diffuse shading + high ambient floor via EEVEE ShaderToRGB
    """
    import bpy

    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False

    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (760, 0)

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.location = (-480, 140)
    tex_node.interpolation = "Closest"
    tex_node.extension = "EXTEND"

    if texture_path and os.path.exists(texture_path):
        abs_tex = os.path.abspath(texture_path)
        img = None
        for existing in bpy.data.images:
            try:
                if os.path.abspath(bpy.path.abspath(existing.filepath)) == abs_tex:
                    img = existing
                    img.reload()
                    break
            except Exception:
                pass
        if img is None:
            img = bpy.data.images.load(abs_tex)
        try:
            img.colorspace_settings.name = "sRGB"
        except Exception:
            pass
        tex_node.image = img

    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.location = (520, 0)
    emit_node.inputs["Strength"].default_value = 1.0

    if unlit or not hasattr(bpy.types, "ShaderNodeShaderToRGB"):
        nt.links.new(tex_node.outputs["Color"], emit_node.inputs["Color"])
        nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
        return mat

    # Quantized PS1 Gouraud/Flat diffuse lighting pipeline
    diff_bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff_bsdf.location = (-480, -180)
    diff_bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    diff_bsdf.inputs["Roughness"].default_value = 1.0

    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    s2rgb.location = (-260, -180)
    nt.links.new(diff_bsdf.outputs["BSDF"], s2rgb.inputs["Shader"])

    rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
    rgb2bw.location = (-80, -180)
    nt.links.new(s2rgb.outputs["Color"], rgb2bw.inputs["Color"])

    # Quantize lighting into discrete 15-bit PS1 steps (1/10th bands)
    snap_light = nt.nodes.new("ShaderNodeMath")
    snap_light.operation = "SNAP"
    snap_light.location = (90, -180)
    snap_light.inputs[1].default_value = 0.10
    nt.links.new(rgb2bw.outputs["Val"], snap_light.inputs[0])

    # Remap light intensity to [0.54 .. 1.16] so dark PS1 CLUT texels stay crisp & readable
    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.location = (270, -180)
    map_range.clamp = True
    map_range.inputs["From Min"].default_value = 0.0
    map_range.inputs["From Max"].default_value = 0.85
    map_range.inputs["To Min"].default_value = 0.54
    map_range.inputs["To Max"].default_value = 1.14
    nt.links.new(snap_light.outputs["Value"], map_range.inputs["Value"])

    # Multiply quantized shade * Closest VRAM texture
    mul_rgb = nt.nodes.new("ShaderNodeVectorMath")
    mul_rgb.operation = "SCALE"
    mul_rgb.location = (340, 80)
    nt.links.new(tex_node.outputs["Color"], mul_rgb.inputs[0])
    nt.links.new(map_range.outputs["Result"], mul_rgb.inputs["Scale"])

    nt.links.new(mul_rgb.outputs["Vector"], emit_node.inputs["Color"])
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
    return mat


def create_ps1_gte_vertex_snap_nodegroup(group_name: str = "PS1_GTE_Vertex_Snap"):
    """
    Creates a Blender 4.x/5.x Geometry Nodes modifier tree simulating the PlayStation 1
    Geometry Transformation Engine (GTE) integer coordinate grid snapping in WORLD space:
      1. Transforms local vertex Position -> World Space using live Self Object Rotation + Location
      2. Snaps 3D coordinates to discrete GTE grid increments (`Snap Grid`)
      3. Transforms back World Space -> Local Space so rotating the mesh causes authentic live PS1 vertex wobble!
    """
    import bpy

    ng = bpy.data.node_groups.get(group_name)
    if ng is not None:
        bpy.data.node_groups.remove(ng)

    ng = bpy.data.node_groups.new(group_name, "GeometryNodeTree")

    # Build Blender 4/5 interface sockets
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    sock_grid = ng.interface.new_socket(name="GTE Snap Grid (m)", in_out="INPUT", socket_type="NodeSocketFloat")
    sock_grid.default_value = 0.0075
    sock_grid.min_value = 0.0
    sock_grid.max_value = 0.10
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links

    n_in = nodes.new("NodeGroupInput")
    n_in.location = (-820, 0)

    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (760, 0)

    n_pos = nodes.new("GeometryNodeInputPosition")
    n_pos.location = (-820, -180)

    n_self = nodes.new("GeometryNodeSelfObject")
    n_self.location = (-820, -340)

    n_oinfo = nodes.new("GeometryNodeObjectInfo")
    n_oinfo.transform_space = "ORIGINAL"
    n_oinfo.location = (-620, -340)
    links.new(n_self.outputs["Self Object"], n_oinfo.inputs["Object"])

    # Local -> World: rotate by object Euler rotation, then add object location
    rot_fwd = nodes.new("ShaderNodeVectorRotate")
    rot_fwd.rotation_type = "EULER_XYZ"
    rot_fwd.invert = False
    rot_fwd.location = (-380, -180)
    links.new(n_pos.outputs["Position"], rot_fwd.inputs["Vector"])
    links.new(n_oinfo.outputs["Rotation"], rot_fwd.inputs["Rotation"])

    add_loc = nodes.new("ShaderNodeVectorMath")
    add_loc.operation = "ADD"
    add_loc.location = (-180, -180)
    links.new(rot_fwd.outputs["Vector"], add_loc.inputs[0])
    links.new(n_oinfo.outputs["Location"], add_loc.inputs[1])

    # Hardware GTE Discrete Grid Snap in World Space
    v_snap = nodes.new("ShaderNodeVectorMath")
    v_snap.operation = "SNAP"
    v_snap.location = (20, -120)
    links.new(add_loc.outputs["Vector"], v_snap.inputs[0])
    links.new(n_in.outputs["GTE Snap Grid (m)"], v_snap.inputs[1])

    # If Snap Grid <= 0.00001, bypass snapping cleanly
    gt_zero = nodes.new("ShaderNodeMath")
    gt_zero.operation = "GREATER_THAN"
    gt_zero.location = (20, 80)
    gt_zero.inputs[1].default_value = 0.00001
    links.new(n_in.outputs["GTE Snap Grid (m)"], gt_zero.inputs[0])

    # World -> Local: subtract object location, then inverse-rotate
    sub_loc = nodes.new("ShaderNodeVectorMath")
    sub_loc.operation = "SUBTRACT"
    sub_loc.location = (220, -180)
    links.new(v_snap.outputs["Vector"], sub_loc.inputs[0])
    links.new(n_oinfo.outputs["Location"], sub_loc.inputs[1])

    rot_inv = nodes.new("ShaderNodeVectorRotate")
    rot_inv.rotation_type = "EULER_XYZ"
    rot_inv.invert = True
    rot_inv.location = (400, -180)
    links.new(sub_loc.outputs["Vector"], rot_inv.inputs["Vector"])
    links.new(n_oinfo.outputs["Rotation"], rot_inv.inputs["Rotation"])

    set_pos = nodes.new("GeometryNodeSetPosition")
    set_pos.location = (580, 0)
    links.new(n_in.outputs["Geometry"], set_pos.inputs["Geometry"])
    links.new(gt_zero.outputs["Value"], set_pos.inputs["Selection"])
    links.new(rot_inv.outputs["Vector"], set_pos.inputs["Position"])

    links.new(set_pos.outputs["Geometry"], n_out.inputs["Geometry"])
    return ng


def build_ps1_blender_scene(
    obj_path: str,
    texture_path: Optional[str] = None,
    backdrop_path: Optional[str] = None,
    include_backdrop: bool = False,
    gte_snap_grid: float = 0.0075,
    turntable_frames: int = 120,
    render_res_short: int = 480,
) -> dict:
    """
    Imports the reconstructed volumetric PS1 `.obj` into Blender and configures an authentic
    1998 PlayStation 1 3D character showcase scene.
    """
    import bpy
    from mathutils import Vector

    abs_obj = os.path.abspath(obj_path)
    if not os.path.exists(abs_obj):
        raise FileNotFoundError(f"OBJ mesh not found: {abs_obj}")

    stem = os.path.splitext(abs_obj)[0]
    if texture_path is None:
        cand_tex = f"{stem}_vram.png"
        if os.path.exists(cand_tex):
            texture_path = cand_tex
    if backdrop_path is None:
        cand_bd = f"{stem}_backdrop.png"
        if os.path.exists(cand_bd):
            backdrop_path = cand_bd

    scene = bpy.context.scene

    # Remove default startup Cube if untouched so it doesn't block the character
    default_cube = bpy.data.objects.get("Cube")
    if default_cube is not None and default_cube.type == "MESH" and len(default_cube.data.vertices) == 8:
        cube_mesh = default_cube.data
        bpy.data.objects.remove(default_cube, do_unlink=True)
        if cube_mesh.users == 0:
            bpy.data.meshes.remove(cube_mesh)

    ps1_col = _ensure_collection("PS1_1998_Scene")
    _clear_collection_objects(ps1_col)

    bd_col = _ensure_collection("PS1_Backdrop_Plate", parent=ps1_col)
    _clear_collection_objects(bd_col)

    # Import Wavefront OBJ (Y-up, -Z forward -> stands upright along +Z facing -Y Front View in Blender)
    before_objs = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=abs_obj)
    imported_objs = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"]
    if not imported_objs:
        raise RuntimeError(f"Blender imported zero mesh objects from {abs_obj}")

    char_obj = imported_objs[0]
    char_obj.name = "PS1_3D_Character"

    # Move character exclusively into PS1_1998_Scene collection
    for c in list(char_obj.users_collection):
        c.objects.unlink(char_obj)
    ps1_col.objects.link(char_obj)

    # Normalize scale to ~1.8m character height and place base cleanly on Z=0 floor grid
    bpy.context.view_layer.objects.active = char_obj
    for o in bpy.context.selected_objects:
        o.select_set(False)
    char_obj.select_set(True)

    char_obj.scale = (1.85, 1.85, 1.85)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    bbox_world = [char_obj.matrix_world @ Vector(corner) for corner in char_obj.bound_box]
    min_z = min(v.z for v in bbox_world)
    max_z = max(v.z for v in bbox_world)
    min_x = min(v.x for v in bbox_world)
    max_x = max(v.x for v in bbox_world)
    height = max(0.2, max_z - min_z)
    width = max(0.2, max_x - min_x)

    # Center pivot at character center-of-mass so 360 turntable spins cleanly around spine
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    bbox_local = [Vector(corner) for corner in char_obj.bound_box]
    local_min_z = min(v.z for v in bbox_local)
    char_obj.location = (0.0, 0.0, -local_min_z)
    center_z = char_obj.location.z

    # Enforce hard flat faceted shading across all low-poly triangles
    mesh = char_obj.data
    for poly in mesh.polygons:
        poly.use_smooth = False

    # Assign Authentic PS1 VRAM Closest Shader
    ps1_mat = create_ps1_vram_material("PS1_VRAM_Shader", texture_path or "", unlit=False)
    mesh.materials.clear()
    mesh.materials.append(ps1_mat)

    # Attach PS1 GTE Integer Vertex Snapping Geometry Nodes Modifier
    gte_group = create_ps1_gte_vertex_snap_nodegroup("PS1_GTE_Vertex_Snap")
    gte_mod = char_obj.modifiers.new(name="PS1_GTE_Vertex_Wobble", type="NODES")
    gte_mod.node_group = gte_group
    for item in gte_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == "GTE Snap Grid (m)":
            try:
                gte_mod[item.identifier] = float(gte_snap_grid)
            except Exception:
                pass

    # Add 120-frame 360-degree linear turntable animation (Frame 1 = 0 deg Front View)
    if turntable_frames > 0:
        scene.frame_start = 1
        scene.frame_end = turntable_frames
        scene.frame_set(1)
        char_obj.rotation_mode = "XYZ"
        char_obj.rotation_euler = (0.0, 0.0, 0.0)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=1)
        char_obj.rotation_euler = (0.0, 0.0, math.radians(360.0))
        char_obj.keyframe_insert(data_path="rotation_euler", frame=turntable_frames + 1)

        # Make rotation curve strictly linear
        if char_obj.animation_data and char_obj.animation_data.action:
            action = char_obj.animation_data.action
            fcurves = getattr(action, "fcurves", None)
            if fcurves:
                for fc in fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
        scene.frame_set(1)

    # Optional 2D PS1 Pre-Rendered Backdrop Plane (placed behind the character at Y = +1.35m)
    backdrop_obj = None
    if backdrop_path and os.path.exists(backdrop_path):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 1.35, center_z))
        backdrop_obj = bpy.context.active_object
        backdrop_obj.name = "PS1_2D_Backdrop"
        backdrop_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
        bd_img = bpy.data.images.load(os.path.abspath(backdrop_path))
        bd_aspect = bd_img.size[0] / float(max(1, bd_img.size[1]))
        bd_h = height * 1.45
        bd_w = bd_h * bd_aspect
        backdrop_obj.scale = (bd_w, bd_h, 1.0)
        for c in list(backdrop_obj.users_collection):
            c.objects.unlink(backdrop_obj)
        bd_col.objects.link(backdrop_obj)
        bd_mat = create_ps1_vram_material("PS1_Backdrop_Shader", backdrop_path, unlit=True)
        backdrop_obj.data.materials.clear()
        backdrop_obj.data.materials.append(bd_mat)
        backdrop_obj.hide_viewport = not include_backdrop
        backdrop_obj.hide_render = not include_backdrop

    # Configure PS1 Directional Key + Cool Back-Rim Lights
    key_data = bpy.data.lights.new(name="PS1_Key_Sun", type="SUN")
    key_data.energy = 2.6
    key_data.color = (1.0, 0.98, 0.94)
    key_obj = bpy.data.objects.new(name="PS1_Key_Sun", object_data=key_data)
    key_obj.location = (-2.2, -2.8, center_z + 1.6)
    key_obj.rotation_euler = (math.radians(52.0), math.radians(-18.0), math.radians(-28.0))
    ps1_col.objects.link(key_obj)

    rim_data = bpy.data.lights.new(name="PS1_Back_Rim_Sun", type="SUN")
    rim_data.energy = 1.35
    rim_data.color = (0.86, 0.93, 1.0)
    rim_obj = bpy.data.objects.new(name="PS1_Back_Rim_Sun", object_data=rim_data)
    rim_obj.location = (2.0, 2.5, center_z + 1.2)
    rim_obj.rotation_euler = (math.radians(58.0), math.radians(15.0), math.radians(148.0))
    ps1_col.objects.link(rim_obj)

    # Dark retro PS1 studio world background so low-poly silhouette stands out cleanly
    if scene.world is None:
        scene.world = bpy.data.worlds.new("PS1_World")
    scene.world.use_nodes = True
    bg_node = scene.world.node_tree.nodes.get("Background")
    if bg_node is not None:
        bg_node.inputs[0].default_value = (0.045, 0.052, 0.070, 1.0)
        bg_node.inputs[1].default_value = 1.0

    # Configure PS1 Camera framing the character cleanly
    cam_data = bpy.data.cameras.new(name="PS1_Camera")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new(name="PS1_Camera", object_data=cam_data)
    cam_dist = max(height, width) * 1.65
    cam_obj.location = (0.0, -cam_dist, center_z + height * 0.04)
    cam_obj.rotation_euler = (math.radians(88.5), 0.0, 0.0)
    ps1_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Configure Authentic PS1 Render Settings (Standard sRGB colors, zero AA pixel blur!)
    scene.render.engine = "BLENDER_EEVEE"
    aspect = width / float(height)
    if aspect >= 1.0:
        scene.render.resolution_y = int(render_res_short)
        scene.render.resolution_x = int(round(render_res_short * max(1.25, min(1.78, aspect * 1.15))))
    else:
        scene.render.resolution_x = int(render_res_short)
        scene.render.resolution_y = int(round(render_res_short * 1.25))
    scene.render.resolution_percentage = 100
    if hasattr(scene.render, "filter_size"):
        scene.render.filter_size = 0.01  # Crisp nearest-pixel edges, no Gaussian anti-alias blur

    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except Exception:
        pass

    # Switch any open 3D Viewports to Material Preview + frame the new PS1 3D Character!
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        if hasattr(space.overlay, "show_wireframes"):
                            space.overlay.show_wireframes = False
                        # Frame camera/3/4 perspective nicely in viewport
                        if space.region_3d is not None:
                            from mathutils import Euler

                            space.region_3d.view_perspective = "PERSP"
                            space.region_3d.view_location = Vector((0.0, 0.0, center_z))
                            space.region_3d.view_distance = cam_dist * 1.10
                            space.region_3d.view_rotation = Euler(
                                (math.radians(82.0), 0.0, math.radians(24.0)), "XYZ"
                            ).to_quaternion()

    return {
        "character_object": char_obj.name,
        "vertices": len(mesh.vertices),
        "polygons": len(mesh.polygons),
        "texture_loaded": bool(texture_path and os.path.exists(texture_path)),
        "backdrop_created": backdrop_obj is not None,
        "gte_snap_grid": gte_snap_grid,
        "render_resolution": [scene.render.resolution_x, scene.render.resolution_y],
    }


def _cli_main() -> None:
    import bpy

    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Build an authentic 1998 PS1 3D scene in Blender.")
    parser.add_argument("--obj", required=True, help="Path to volumetric PS1 .obj mesh")
    parser.add_argument("--tex", default=None, help="Optional override path to _vram.png texture atlas")
    parser.add_argument("--backdrop", action="store_true", help="Make 2D PS1 backdrop visible behind 3D subject")
    parser.add_argument("--snap", type=float, default=0.0075, help="PS1 GTE world-space vertex snap grid (m)")
    parser.add_argument("--save-blend", default=None, help="Optional path to save .blend file")
    parser.add_argument("--render-out", default=None, help="Optional path to render a preview PNG")
    args = parser.parse_args(argv)

    info = build_ps1_blender_scene(
        obj_path=args.obj,
        texture_path=args.tex,
        include_backdrop=args.backdrop,
        gte_snap_grid=args.snap,
    )
    print(f"[Blender PS1] Built scene: {info}")

    if args.save_blend:
        blend_abs = os.path.abspath(args.save_blend)
        os.makedirs(os.path.dirname(blend_abs), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=blend_abs)
        print(f"[Blender PS1] Saved .blend to: {blend_abs}")

    if args.render_out:
        out_abs = os.path.abspath(args.render_out)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        bpy.context.scene.render.filepath = out_abs
        bpy.ops.render.render(write_still=True)
        print(f"[Blender PS1] Rendered preview to: {out_abs}")


if __name__ == "__main__":
    _cli_main()
