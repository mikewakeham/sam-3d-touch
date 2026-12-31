"""Input view + orbit GIF and first-frame PNG of dataset grasp views, rendered in Blender by render_grasp_orbit.py."""
import argparse
import json
import random
import re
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
          'input_mesh_hand_handcontact': ['ghost', 'hand_points'], 'input_mesh_contact': ['mesh', 'points_on_mesh'],
          'input_hand_handcontact': ['hand', 'hand_points_on_hand']}
RENDER_KEYS = ('resolution', 'samples', 'frames', 'every', 'points', 'fps', 'gif_fps')


def opaque(path, overlay=None):
    image = Image.open(path).convert('RGBA')
    if overlay is not None:
        image.alpha_composite(Image.open(overlay).convert('RGBA'))
    background = Image.new('RGBA', image.size, 'white')
    background.alpha_composite(image)
    return background.convert('RGB')


def save_orbit(render, name, output, args):
    base, *overlay = PASSES[name]
    frames = sorted(int(f.stem) for f in (render / base).glob('*.png'))
    images = [np.asarray(opaque(render / base / f'{i:03d}.png',
                                render / overlay[0] / f'{i:03d}.png' if overlay else None)) for i in frames]
    # make_orbit.save_frames with make_orbit's defaults (GIF at most 768 px).
    settings = SimpleNamespace(mp4=args.mp4, fps=max(1, round(args.fps * len(frames) / args.frames)), gif_fps=args.gif_fps,
                               gif_size=768, placement=False)
    save_frames(images, output / name, settings)
    print(f"Completed orbit: {name} ({'GIF, MP4, PNG' if args.mp4 else 'GIF, PNG'})", flush=True)


def complete(output, orbits, args):
    try:
        settings = json.loads((output / 'orbit_settings.json').read_text())
    except (OSError, ValueError):
        return False
    files = [output / 'input_view.png'] + [output / (name + ext) for name in orbits
                                            for ext in (('.gif', '.png', '.mp4') if args.mp4 else ('.gif', '.png'))]
    return (all(settings.get(key) == getattr(args, key) for key in RENDER_KEYS)
            and all(path.is_file() and path.stat().st_size > 0 for path in files))


def sample_orbits(sample_id, args):
    object_id, view_id = sample_id.rsplit('_', 1)
    hand_contacts = args.data_root / 'generated_data' / object_id / 'views' / view_id / 'touch_grasp_contact_hand.npz'
    return [name for name in args.orbits if hand_contacts.is_file() or 'handcontact' not in name]


def render_sample(sample_id, args, output):
    object_id, view_id = sample_id.rsplit('_', 1)
    object_dir = args.data_root / 'generated_data' / object_id
    view_dir = object_dir / 'views' / view_id
    grasp_views = args.data_root / 'grasp_views'
    hand_contacts = view_dir / 'touch_grasp_contact_hand.npz'
    orbits = sample_orbits(sample_id, args)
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
        # Blender's output goes to blender.log; each orbit is saved as soon as the frame folders it needs are done.
        log = output / 'blender.log'
        opaque(view_dir / 'image.png').save(output / 'input_view.png')
        done, saved, current = set(), [], None
        with log.open('w') as file:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       errors='replace')
            for line in process.stdout:
                file.write(line)
                mode = line.split(' ', 1)[0] if re.fullmatch(r'\w+ \d+/\d+\n', line) else None
                if not (mode and mode != current) and not line.startswith('ORBIT RENDER COMPLETE'):
                    continue
                if current:
                    done.add(current)
                current = mode
                for name in orbits:
                    if name not in saved and done.issuperset(PASSES[name]):
                        save_orbit(render, name, output, args)
                        saved.append(name)
        if process.wait() or saved != orbits:
            raise RuntimeError(f'Blender exited {process.returncode}; see {log}')
        settings = json.loads((render / 'scene.json').read_text())
    settings.update({key: getattr(args, key) for key in RENDER_KEYS}, sample_id=sample_id, orbits=orbits)
    temporary = output / 'orbit_settings.tmp.json'
    temporary.write_text(json.dumps(settings, indent=2) + '\n')
    temporary.replace(output / 'orbit_settings.json')
    print(f'Saved orbits to {output}', flush=True)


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
    p.add_argument('--every', type=int, help='Render every Nth frame; default: only the frames the GIF shows, all with --mp4')
    p.add_argument('--points', type=int, default=4096, help='Contact points shown per side')
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--gif-fps', type=int, default=10)
    p.add_argument('--mp4', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.every is None:
        args.every = 1 if args.mp4 else max(1, args.fps // args.gif_fps)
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
    pending = [sample_id for sample_id in sample_ids if args.overwrite
               or not complete(output / sample_id, sample_orbits(sample_id, args), args)]
    if args.all_samples:
        print(f'Selected {len(sample_ids)} of {available}; skipping {len(sample_ids) - len(pending)} completed, '
              f'rendering {len(pending)}. Selection saved to {output}.', flush=True)
    started = time.perf_counter()
    for index, sample_id in enumerate(pending, 1):
        sample_started = time.perf_counter()
        print(f'Orbit sample [{index}/{len(pending)}]: {sample_id}', flush=True)
        render_sample(sample_id, args, output / sample_id)
        elapsed = time.perf_counter() - started
        remaining = elapsed / index * (len(pending) - index)
        print(f'Completed [{index}/{len(pending)}] in {(time.perf_counter() - sample_started) / 60:.1f} min; '
              f'elapsed {elapsed / 60:.1f} min, estimated remaining {remaining / 60:.1f} min.', flush=True)


if __name__ == '__main__':
    main()
