def main():
    import json
    import math
    import os
    import runpy
    import sys
    import time
    import yaml

    root = '/autodl-fs/data/data/IN-WM'
    repo = root + '/external/jepa-wms'
    out = root + '/runs/week3/g3/jepa'
    os.makedirs(out, exist_ok=True)
    source = repo + '/configs/vjepa_wm/pt_sweep/pt_4f_fsk5_ask1_r224_vjtranoaug_predAdaLN_ftprop_depth6_repro_2roll_save.yaml'
    with open(source) as f:
        cfg = yaml.safe_load(f)
    cfg['folder'] = out + '/training'
    cfg['checkpoint_folder'] = out + '/training'
    cfg['optimization']['transition_model']['iterations_per_epoch'] = 200
    cfg['meta']['save_every_freq'] = 0
    cfg['logging']['wandb']['use_wandb'] = False
    cfg['logging']['wandb']['log_media_locally'] = False
    with open(out + '/train_config.yaml', 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    import src.utils.logging as train_logging
    import app.vjepa_wm.train as train
    original_log = train_logging.CSVLogger.log
    stage = os.environ.get('G3_STAGE', 'initial')
    def logged(self, *args, **kwargs):
        result = original_log(self, *args, **kwargs)
        if self.fname.endswith('log_r0.csv') and len(args) >= 5:
            epoch, itr, loss = int(args[0]), int(args[1]), float(args[2])
            row = {'stage': stage, 'epoch': epoch, 'iteration': itr, 'loss': loss,
                   'loss_finite': math.isfinite(loss), 'time': time.time()}
            with open(out + '/step_metrics.jsonl', 'a') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            if not math.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            if stage == 'resume' and epoch == 2 and itr == 0:
                print('G3_RESUME_ONE_UPDATE_COMPLETED', json.dumps(row), flush=True)
                raise SystemExit(0)
        return result
    train_logging.CSVLogger.log = logged

    def stop_after_epoch(*args, **kwargs):
        print('G3_200_UPDATES_CHECKPOINT_SAVED_STOP_BEFORE_PLANNING', flush=True)
        raise SystemExit(0)
    train.launch_planning_evals = stop_after_epoch
    sys.argv = ['app.main', '--fname', out + '/train_config.yaml', '--debug', '--devices', 'cuda:0']
    runpy.run_module('app.main', run_name='__main__')

if __name__ == "__main__":
    main()
