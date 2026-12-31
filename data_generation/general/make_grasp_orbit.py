"""Input view + orbit GIF and first-frame PNG of dataset grasp views, rendered in Blender by render_grasp_orbit.py."""
import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from evaluation.make_orbit import save_frames

# Frame folders each orbit is made from (as in render_grasp_orbit.py): one folder, or a base with a dot overlay.
PASSES = {'input_mesh_hand_textured': ['rgb'], 'input_mesh_hand_contact': ['ghost', 'points'],
          'input_mesh_hand_handcontact': ['ghost', 'hand_points'], 'input_mesh_contact': ['mesh_contact'],
          'input_hand_handcontact': ['hand_handcontact']}
RENDER_KEYS = ('resolution', 'samples', 'frames', 'every', 'points', 'fps', 'gif_fps')


def opaque(path, overlay=None):
    image = Image.open(path).convert('RGBA')
    if overlay is not None:
        image.alpha_composite(Image.open(overlay).convert('RGBA'))
    background = Image.new('RGBA', image.size, 'white')
    background.alpha_composite(image)
    return background.convert('RGB')


def assemble(render, image, output, orbits, args):
    opaque(image).save(output / 'input_view.png')
    frames = sorted(int(f.stem) for f in (render / 'rgb').glob('*.png'))
    for mode in {m for name in orbits for m in PASSES[name]}:
        missing = [i for i in frames if not (render / mode / f'{i:03d}.png').is_file()]
        assert not missing, f'{mode}: {len(missing)} frames missing'
    # One square crop for the whole orbit: union of non-transparent pixels over all frames, plus a 5% margin.
    alpha = np.zeros(Image.open(render / 'rgb' / f'{frames[0]:03d}.png').size[::-1], bool)
    for i in frames:
        alpha |= np.asarray(Image.open(render / 'rgb' / f'{i:03d}.png').convert('RGBA'))[..., 3] > 0
    rows, cols = np.nonzero(alpha)
    side = int(max(np.ptp(rows), np.ptp(cols)) * 1.1) + 1
    cy, cx = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    box = (cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side)
    size = alpha.shape[0]
    settings = SimpleNamespace(mp4=args.mp4, fps=max(1, round(args.fps * len(frames) / args.frames)), gif_fps=args.gif_fps,
                               gif_size=1536, placement=False)
    for name in orbits:
        base, *overlay = PASSES[name]
        images = [np.asarray(opaque(render / base / f'{i:03d}.png',
                                    render / overlay[0] / f'{i:03d}.png' if overlay else None)
                             .crop(box).resize((size, size), Image.LANCZOS)) for i in frames]
        save_frames(images, output / name, settings)


def complete(output, orbits, args):
    try:
        settings = json.loads((output / 'orbit_settings.json').read_text())
    except (OSError, ValueError):
        return False
    files = [output / 'input_view.png'] + [output / (name + ext) for name in orbits
                                            for ext in (('.gif', '.png', '.mp4') if args.mp4 else ('.gif', '.png'))]
    return (all(settings.get(key) == getattr(args, key) for key in RENDER_KEYS)
            and all(path.is_file() and path.stat().st_size > 0 for path in files))


def render_sample(sample_id, args, output_root):
    object_id, view_id = sample_id.rsplit('_', 1)
    object_dir = args.data_root / 'generated_data' / object_id
    view_dir = object_dir / 'views' / view_id
    grasp_views = args.data_root / 'grasp_views'
    hand_contacts = view_dir / 'touch_grasp_contact_hand.npz'
    orbits = [name for name in args.orbits if hand_contacts.is_file() or 'handcontact' not in name]
    output = output_root / sample_id
    if not args.overwrite and complete(output, orbits, args):
        return False
    source = args.object or Path(json.loads((object_dir / 'render_metadata.json').read_text())['source'])
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        render = Path(temporary)
        command = [args.blender, '--background', '--python-exit-code', '1',
                   '--python', str(Path(__file__).with_name('render_grasp_orbit.py')), '--',
                   '--object', str(source), '--views', str(grasp_views / object_id / 'views.json'),
                   '--hand', str(grasp_views / 'hand_template.npz'),
                   '--contacts', str(view_dir / 'touch_grasp_contact.npz'), '--view', str(int(view_id)),
                   '--output', str(render), '--orbits', *orbits, '--resolution', str(args.resolution),
                   '--samples', str(args.samples), '--device', args.device, '--frames', str(args.frames),
                   '--every', str(args.every), '--points', str(args.points)]
        if hand_contacts.is_file():
            command += ['--hand-contacts', str(hand_contacts)]
        log = output / 'blender.log'
        with log.open('w') as file:
            result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Blender exited {result.returncode}; see {log}')
        assemble(render, view_dir / 'image.png', output, orbits, args)
        settings = json.loads((render / 'scene.json').read_text())
    settings.update({key: getattr(args, key) for key in RENDER_KEYS}, sample_id=sample_id, orbits=orbits)
    temporary = output / 'orbit_settings.tmp.json'
    temporary.write_text(json.dumps(settings, indent=2) + '\n')
    temporary.replace(output / 'orbit_settings.json')
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True, help='Grasp dataset root (generated_data/ and grasp_views/)')
    p.add_argument('--sample-id', help='<object_id>_<view>, e.g. ..._012')
    p.add_argument('--all-samples', action='store_true', help='Render samples from generated_data/samples.jsonl')
    p.add_argument('--max-samples', type=int, default=0, help='Random subset for --all-samples; 0 uses every sample')
    p.add_argument('--selection-seed', type=int, default=29, help='Seed for the random sample subset')
    p.add_argument('--orbits', nargs='+', default=list(PASSES), choices=list(PASSES))
    p.add_argument('--output-dir', type=Path, help='Default: <data-root>/orbits')
    p.add_argument('--object', type=Path, help='Original asset for --sample-id, when the saved source path is elsewhere')
    p.add_argument('--blender', default='blender')
    p.add_argument('--device', default='METAL' if sys.platform == 'darwin' else 'OPTIX')
    p.add_argument('--resolution', type=int, default=768)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--frames', type=int, default=120)
    p.add_argument('--every', type=int, default=1, help='Render every Nth frame')
    p.add_argument('--points', type=int, default=4096, help='Contact points shown per side')
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--gif-fps', type=int, default=10)
    p.add_argument('--mp4', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if bool(args.sample_id) == args.all_samples:
        p.error('give --sample-id or --all-samples')
    if args.object and not args.sample_id:
        p.error('--object requires --sample-id')
    output = args.output_dir or args.data_root / 'orbits'
    output.mkdir(parents=True, exist_ok=True)
    if args.sample_id:
        sample_ids = [args.sample_id]
    else:
        with (args.data_root / 'generated_data' / 'samples.jsonl').open() as file:
            sample_ids = sorted({json.loads(line)['sample_id'] for line in file})
        available = len(sample_ids)
        if args.max_samples:
            random.Random(args.selection_seed).shuffle(sample_ids)
            sample_ids = sample_ids[:args.max_samples]
        selection = dict(sample_ids=sample_ids, available_samples=available, selection_seed=args.selection_seed)
        (output / 'selected_samples.json').write_text(json.dumps(selection, indent=2) + '\n')
        print(f'Selected {len(sample_ids)} of {available}. Selection saved to {output}.', flush=True)
    started = time.perf_counter()
    for index, sample_id in enumerate(sample_ids, 1):
        sample_started = time.perf_counter()
        print(f'Orbit sample [{index}/{len(sample_ids)}]: {sample_id}', flush=True)
        if not render_sample(sample_id, args, output):
            print(f'Skipped [{index}/{len(sample_ids)}]: already complete.', flush=True)
            continue
        elapsed = time.perf_counter() - started
        print(f'Completed [{index}/{len(sample_ids)}] in {(time.perf_counter() - sample_started) / 60:.1f} min; '
              f'elapsed {elapsed / 60:.1f} min.', flush=True)


if __name__ == '__main__':
    main()
