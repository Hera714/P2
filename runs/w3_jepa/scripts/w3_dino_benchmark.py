import itertools
import json
import os
import time
import inspect
import textwrap
import torch
import train
import hydra


def benchmark_run(self):
    self.epoch = 1
    self.dataloaders['train'] = itertools.islice(self.dataloaders['train'], 400)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    self.train()
    elapsed = time.time() - started
    self.save_ckpt()
    result = {
        'steps': 100,
        'microbatches': 400,
        'microbatch_size': self.cfg.training.batch_size,
        'gradient_accumulation_steps': 4,
        'effective_batch_size': 4 * self.cfg.training.batch_size,
        'train_seconds': elapsed,
        'steps_per_second': 100 / elapsed,
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'encoder_parameters_requiring_grad': sum(p.requires_grad for p in self.encoder.parameters()),
        'encoder_parameters_with_grad': sum(p.grad is not None for p in self.encoder.parameters()),
        'has_decoder': self.cfg.has_decoder,
        'train_decoder': self.cfg.model.train_decoder,
    }
    with open('benchmark.json', 'w') as f:
        json.dump(result, f, indent=2)
    print('BENCHMARK_RESULT', json.dumps(result), flush=True)


source = textwrap.dedent(inspect.getsource(train.Trainer.train))
zero_old = '''        self.encoder_optimizer.zero_grad()
        if self.cfg.has_decoder:
            self.decoder_optimizer.zero_grad()
        if self.cfg.has_predictor:
            self.predictor_optimizer.zero_grad()
            self.action_encoder_optimizer.zero_grad()
'''
step_old = '''        if self.model.train_encoder:
            self.encoder_optimizer.step()
        if self.cfg.has_decoder and self.model.train_decoder:
            self.decoder_optimizer.step()
        if self.cfg.has_predictor and self.model.train_predictor:
            self.predictor_optimizer.step()
            self.action_encoder_optimizer.step()
'''
def guarded(block, condition):
    return '        if ' + condition + ':\n' + textwrap.indent(block, '    ')
assert zero_old in source and step_old in source
source = source.replace(zero_old, guarded(zero_old, 'i % 4 == 0'))
source = source.replace('self.accelerator.backward(loss)', 'self.accelerator.backward(loss / 4)')
source = source.replace(step_old, guarded(step_old, 'i % 4 == 3'))
namespace = dict(train.__dict__)
exec(source, namespace)
train.Trainer.train = namespace['train']
train.Trainer.run = benchmark_run

@hydra.main(version_base=None, config_path='/autodl-fs/data/data/IN-WM/external/dino_wm/conf', config_name='train')
def main(cfg):
    train.Trainer(cfg).run()

main()
