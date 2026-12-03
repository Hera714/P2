"""CPU-only current-server checkpoint/config and native-cost audit."""
import hashlib,inspect,json
from pathlib import Path
import torch,yaml
ROOT=Path('/autodl-fs/data/data/IN-WM')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    out=ROOT/'reports/week6';live={}
    metadata=json.loads((out/'model_provenance.json').read_text())
    for key,value in metadata.items():
        if key=='action_normalizers':continue
        path=Path(value['weights']);actual=sha(path)
        assert actual==value['sha256'],path
        config=path.parent/('hydra.yaml' if key.startswith('dino') else 'config.json')
        if key.startswith('dino'):config=path.parent.parent/'hydra.yaml'
        assert yaml.safe_load(config.read_text())==yaml.safe_load(value['original_config'])
        live[key]=dict(weights=str(path),sha256=actual,config_matches=True)
    inventory=json.loads((out/'preparation/inventory.json').read_text())
    for name,v in inventory['checkpoints'].items():assert sha(name)==v['sha256'],name
    from stable_worldmodel.wm.lewm import LeWM
    input_={'predicted_emb':torch.ones(1,1,1,192),'goal_emb':torch.zeros(1,1,1,192)}
    native=float(LeWM.criterion(None,input_).item());assert native==192
    source=Path(inspect.getsourcefile(LeWM))
    live['native_lewm_cost']=dict(zero_goal_ones_prediction_cost=native,embedding_dim=192,
        source=str(source),source_sha256=sha(source),reduction='sum_over_embedding_dimensions')
    dump=json.dumps(live,indent=2)+'\n';(out/'live_gate_checks.json').write_text(dump)
    print(dump,flush=True)

if __name__=='__main__':main()
