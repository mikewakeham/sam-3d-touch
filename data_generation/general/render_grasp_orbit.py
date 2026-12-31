"""Blender: orbit frames of one dataset grasp view on render_grasp_views.py's scene (make_grasp_orbit.py runs it)."""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_blender import clear_scene, load_object, freeze_geometry, normalize_scene, initialize_render, \
    initialize_lighting, initialize_camera  # noqa: E402
from render_grasp_views import add_hand, HAND_COLOR  # noqa: E402

# Frame folders each orbit is made from: a base, and the dots laid over it.
PASSES = {'input_mesh_hand_textured': ['rgb'], 'input_mesh_hand_contact': ['ghost', 'points'],
          'input_mesh_hand_handcontact': ['ghost', 'hand_points'], 'input_mesh_contact': ['mesh', 'points_on_mesh'],
          'input_hand_handcontact': ['hand', 'hand_points_on_hand']}
# Solid surfaces are rendered in Cycles as in the dataset; see-through surfaces and dots in EEVEE, which blends
# transparency exactly (Cycles leaves grain at these opacities) and needs no denoiser.
CYCLES = ('rgb', 'mesh', 'hand')


def material(name, color, opacity=1., emission=False):
    # Copied from render_contact_views_blender.py (plus the emission option it adds inline).
    result = bpy.data.materials.new(name); result.use_nodes = True
    nodes = result.node_tree.nodes; links = result.node_tree.links
    shader = nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = .6
    if opacity < 1:
        transparent = nodes.new('ShaderNodeBsdfTransparent')
        mix = nodes.new('ShaderNodeMixShader'); mix.inputs[0].default_value = opacity
        links.new(transparent.outputs[0], mix.inputs[1]); links.new(shader.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], nodes.get('Material Output').inputs['Surface'])
    if emission:
        node = nodes.new('ShaderNodeEmission'); node.inputs['Color'].default_value = (*color, 1)
        links.new(node.outputs[0], nodes.get('Material Output').inputs['Surface'])
    return result


def point_mesh(points, radius, mat):
    # One small octahedron per point, so the cloud renders as dots.
    offsets = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * radius
    tri = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    vertices = (points[:, None] + offsets).reshape(-1, 3)
    faces = (tri[None] + 6 * np.arange(len(points))[:, None, None]).reshape(-1, 3)
    mesh = bpy.data.meshes.new('contacts'); mesh.from_pydata(vertices.tolist(), [], faces.tolist()); mesh.update()
    obj = bpy.data.objects.new('contacts', mesh); bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--object', type=Path, required=True)
    p.add_argument('--views', type=Path, required=True)
    p.add_argument('--hand', type=Path, required=True)
    p.add_argument('--contacts', type=Path, required=True)
    p.add_argument('--hand-contacts', type=Path)
    p.add_argument('--view', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--orbits', nargs='+', default=list(PASSES), choices=list(PASSES))
    p.add_argument('--resolution', type=int, default=768)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--device', default='METAL')
    p.add_argument('--frames', type=int, default=120)
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--points', type=int, default=4096)
    args = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    args.output.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.views.read_text())
    view = next(v for v in spec['views'] if v['view'] == args.view)

    # Scene exactly as render_grasp_views.py: frozen, normalized object; hand bodies posed from views.json.
    bpy.context.scene.render.engine = 'CYCLES'
    clear_scene(); load_object(args.object)
    objects = freeze_geometry(1, [0, 0, 0])
    normalize_scene(objects, args.output)
    T = np.load(args.output / 'object_transform.npz')['T_normalized_from_source']
    diff = max(abs(float(T[0, 0]) - spec['s_render']), float(np.abs(T[:3, 3] - np.array(spec['offset_render'])).max()))
    assert diff < 1e-5, f'normalization differs from the hand placement by {diff:.2e}'
    hand = add_hand(args.hand)
    a, b = view['hand_a'], np.array(view['hand_b'])
    xmat, xpos = np.array(view['body_xmat']), np.array(view['body_xpos'])
    for obj, body in hand:
        if body < 0:  # MANO: the view's own vertices, already posed
            obj.data.vertices.foreach_set('co', (a * np.array(view['hand_vertices']) + b).ravel())
            obj.data.update()
            continue
        M = np.eye(4); M[:3, :3] = a * xmat[body].reshape(3, 3); M[:3, 3] = a * xpos[body] + b
        obj.matrix_world = Matrix(M.tolist())
    bpy.context.view_layer.update()

    def sample(path):
        points = np.load(path)['points_object']
        return points[np.random.default_rng(29).permutation(len(points))[:args.points]]

    points = sample(args.contacts)
    hand_points = sample(args.hand_contacts) if args.hand_contacts else None

    # Orbit: evaluation/geometry.camera_fit + make_orbit.orbit_eye (up z), 40° FOV, starting at the input camera direction.
    world = [np.array([obj.matrix_world @ v.co for v in obj.data.vertices]) for obj in objects + [h for h, _ in hand]]
    world = np.concatenate(world)
    lo, hi = world.min(0), world.max(0)
    center = (lo + hi) / 2
    fov = 40.
    distance = max(np.linalg.norm(hi - lo) / 2, 1e-3) / np.sin(np.radians(fov) / 2)
    # Turntable as seen from the input camera (make_orbit.input_orbit_extrinsic): keep its orientation, pivot on the
    # object + hand centre at camera_fit distance, and rotate the whole camera about its own up axis.
    start = np.array(view['camera_matrix_world'], float)
    start[:3, 3] = center + start[:3, 2] * distance  # Blender cameras look along -z
    up = start[:3, 1]
    poses = []
    for t in 2 * np.pi * np.arange(args.frames) / args.frames:
        K = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
        R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = center - R @ center
        poses.append(M @ start)

    hand_mat = material('Hand', HAND_COLOR[:3])
    hand_ghost = material('Hand ghost', HAND_COLOR[:3], .15)
    object_ghost = material('Object ghost', (.5, .55, .6), .10)
    point_mat = material('Contacts', (1., .22, .025), emission=True)
    hand_point_mat = material('Hand contacts', (.025, .22, 1.), emission=True)
    dots = point_mesh(points, .002, point_mat)
    hand_dots = point_mesh(hand_points, .002, hand_point_mat) if hand_points is not None else None
    # Hides the dots behind a surface without drawing the surface (points_on_mesh, hand_points_on_hand).
    holdout = bpy.data.materials.new('Holdout'); holdout.use_nodes = True
    holdout.node_tree.links.new(holdout.node_tree.nodes.new('ShaderNodeHoldout').outputs[0],
                                holdout.node_tree.nodes.get('Material Output').inputs['Surface'])
    for ghost in (hand_ghost, object_ghost):
        ghost.surface_render_method = 'BLENDED'; ghost.use_backface_culling = False
        ghost.use_transparency_overlap = True
    original = {o.name: list(o.data.materials) for o in objects}

    initialize_render(args.resolution, device=args.device, samples=args.samples)
    initialize_lighting(); camera = initialize_camera()
    camera.constraints.remove(camera.constraints[0])
    camera.data.clip_start = .005
    camera.data.lens = camera.data.sensor_width / (2 * np.tan(np.radians(fov) / 2))
    scene = bpy.context.scene; scene.eevee.taa_render_samples = 16
    orbits = [name for name in args.orbits if hand_dots is not None or 'handcontact' not in name]
    modes = [m for m in ('rgb', 'mesh', 'hand', 'ghost', 'points', 'hand_points', 'points_on_mesh',
                         'hand_points_on_hand') if any(m in PASSES[name] for name in orbits)]
    for mode in modes:
        scene.render.engine = 'CYCLES' if mode in CYCLES else 'BLENDER_EEVEE_NEXT'
        for obj in objects:
            obj.hide_render = mode in ('points', 'hand_points', 'hand', 'hand_points_on_hand')
            obj.data.materials.clear()
            for m in original[obj.name]:
                obj.data.materials.append({'ghost': object_ghost, 'points_on_mesh': holdout}.get(mode, m))
        for obj, _ in hand:
            obj.data.materials[0] = {'rgb': hand_mat, 'hand': hand_mat, 'hand_points_on_hand': holdout}.get(mode, hand_ghost)
            obj.hide_render = mode in ('points', 'hand_points', 'mesh', 'points_on_mesh')
        dots.hide_render = mode not in ('points', 'points_on_mesh')
        if hand_dots is not None:
            hand_dots.hide_render = mode not in ('hand_points', 'hand_points_on_hand')
        destination = args.output / mode; destination.mkdir(exist_ok=True)
        for index in range(0, args.frames, args.every):
            camera.matrix_world = Matrix(poses[index].tolist())
            bpy.context.view_layer.update()
            scene.render.filepath = str(destination / f'{index:03d}.png')
            bpy.ops.render.render(write_still=True)
            print(f'{mode} {index + 1}/{args.frames}', flush=True)
    (args.output / 'scene.json').write_text(json.dumps(dict(
        view=args.view, type=view['type'], size_bin=view.get('size_bin'), center=center.tolist(),
        distance=float(distance), fov=fov, frames=args.frames, contact_points_shown=len(points),
        hand_contact_points_shown=0 if hand_points is None else len(hand_points), orbits=orbits), indent=1))
    print('ORBIT RENDER COMPLETE', flush=True)


if __name__ == '__main__':
    main()
