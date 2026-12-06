"""Recompute paper results directly from the bundled component-indicator panels."""
from pathlib import Path
import argparse
import json
import os
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STEPS = [
    ('Model evaluation and random masking', 'run_cum0_14_educurrent_prediction_and_mask.py'),
    ('Comparison models and random masking', 'run_submit_missing_table_outputs.py'),
    ('Figure 1', 'build_future3_cum0_14_educurrent_threeway_heatmap_clean_zero_slope.py'),
    ('Figure 2', 'build_cum0_14_educurrent_2024_region_env_effect_maps.py'),
    ('Figure 3', 'build_2024_country_context_heatmaps_with_regions.py'),
    ('Tables S1-S7 and canonical figures', 'compile_paper_outputs.py'),
    ('Result verification', 'verify_reproduction.py'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true', help='Check existing results without fitting models.')
    args = parser.parse_args()
    env = {**os.environ, 'PYTHONHASHSEED': '0', 'PYTHONDONTWRITEBYTECODE': '1',
           'MPLBACKEND': 'Agg', 'GAOKAO_CLEAN_PANEL_DIR': str(ROOT / 'data/clean_panel')}
    started = time.time()
    initial = subprocess.run([sys.executable, '-B', str(ROOT / 'src/validate_inputs.py')],
                             cwd=ROOT, env=env)
    if initial.returncode:
        raise SystemExit(initial.returncode)
    selected = [(7, STEPS[-1])] if args.verify_only else list(enumerate(STEPS, 1))
    logs = ROOT / 'results/logs'
    logs.mkdir(parents=True, exist_ok=True)
    for number, (label, script) in selected:
        print(f'[{number}/7] {label}', flush=True)
        path = logs / f'{number:02d}_{Path(script).stem}.log'
        with path.open('w') as output:
            process = subprocess.Popen([sys.executable, '-B', str(ROOT / 'src' / script)],
                                       cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
            while process.poll() is None:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(f'  running: results/logs/{path.name}', flush=True)
        if process.returncode:
            print(path.read_text()[-6500:], file=sys.stderr)
            raise SystemExit(process.returncode)
    if not args.verify_only:
        record = {'mode': 'fresh_from_component_indicators', 'network_used': False,
                  'input_directory': 'data/clean_panel',
                  'completed_steps': [number for number, _ in selected],
                  'elapsed_seconds': time.time() - started, 'python': sys.version,
                  'platform': platform.platform()}
        (ROOT / 'results/run_metadata.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Finished. Tables: results/tables/; figures: results/figures/.', flush=True)


if __name__ == '__main__':
    main()
