import json, torch
path='/autodl-fs/data/data/IN-WM/runs/week3/dino_accum/checkpoints/model_latest.pth'
checkpoint=torch.load(path,map_location='cpu',weights_only=False)
keys=['predictor','predictor_optimizer','decoder','decoder_optimizer','action_encoder','proprio_encoder']
assert all(k in checkpoint for k in keys)
modules={}
for key in ('predictor','decoder','action_encoder','proprio_encoder'):
    module=checkpoint[key]
    state=module.state_dict()
    assert all(torch.isfinite(x).all().item() for x in state.values() if x.is_floating_point())
    modules[key]={'type':type(module).__name__,'state_entries':len(state)}
result={'checkpoint':path,'epoch':checkpoint['epoch'],'load_succeeded':True,
        'finite_module_parameters':True,'modules':modules,
        'note':'Native DINO checkpoint serializes Python objects; this locally generated file is reloaded in its originating environment. Frozen DINO encoder is initialized from its pretrained cache and is not saved by official train.py.'}
with open('/autodl-fs/data/data/IN-WM/runs/week3/dino_accum/reload_check.json','w') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
