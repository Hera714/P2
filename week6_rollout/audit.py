"""CPU-only W6 inventory; never loads world-model weights or changes datasets."""
import hashlib
import json
import pickle
from pathlib import Path

ROOT = Path('/autodl-fs/data/data/IN-WM')

def main():
    out = ROOT / 'runs/week6_rollout/preparation'
    out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'data_inventory_only', 'history': 3, 'frameskip': 5,
              'horizons': [1, 5, 10, 20], 'datasets': {}, 'checkpoints': {}}
    cases = []
    # Match the native slicer's conservative requirement: (history + horizon)*skip.
    for split in ['train', 'val']:
        lengths = pickle.load(open(ROOT / 'data/pusht_noise' / split / 'seq_lengths.pkl', 'rb'))
        lengths = [int(x) for x in lengths]
        stats = {}
        for h in report['horizons']:
            required = (3 + h) * 5
            stats[str(h)] = {'required_frames': required,
                'eligible_episodes': sum(x >= required for x in lengths),
                'excluded_episodes': sum(x < required for x in lengths),
                'candidate_windows': sum(max(0, x-required+1) for x in lengths)}
        report['datasets'][split] = {'lengths': lengths, 'horizons': stats}
        for episode, length in enumerate(lengths):
            if length >= 115:
                cases.append({'source_split': split, 'episode': episode,
                              'start': 0, 'required_frames': 115,
                              'purpose': 'candidate_only_not_frozen_eval'})
    paths = list((ROOT/'runs/reproduction/dino_pair_v1/models/outputs').glob('*/checkpoints/model_*.pth'))
    paths += list((ROOT/'runs/reproduction/lewm/checkpoints/completed_step10000').glob('*.ckpt'))
    for p in paths:
        digest = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                digest.update(block)
        report['checkpoints'][str(p)] = {'bytes': p.stat().st_size, 'sha256': digest.hexdigest()}
    report['pending'] = ['LeWM HDF5 schema and episode boundaries',
        'training episode overlap audit', 'normalization and preprocessing',
        'replay equivalence', 'GPU rollout smoke', 'probe and failure analysis']
    (out/'inventory.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'candidate_windows.json').write_text(json.dumps(cases, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
