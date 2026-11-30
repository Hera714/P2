import os
import sys
import yaml

root = '/autodl-fs/data/data/IN-WM'
out = root + '/runs/week3/jepa'
with open(out + '/official_attempt/config.yaml') as f:
    cfg = yaml.safe_load(f)
heads = cfg['model_kwargs']['pretrain_kwargs']['heads_cfg']
del heads['architectures']['state_head']
del heads['pretrain_dec_path']['state_head']
cfg['tag'] = 'week3_single_episode_image_decoder_no_state_decoder'
config_path = out + '/image_only_eval.yaml'
with open(config_path, 'w') as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print('Evaluating 1 episode with official CEM and image decoder; state decoder disabled.', flush=True)
os.execv(sys.executable, [sys.executable, '-u', '-m', 'evals.main', '--fname', config_path, '--debug', '--devices', 'cuda:0'])
