import json, pickle
import cv2, h5py, hdf5plugin, numpy as np, torch

root='/autodl-fs/data/data/IN-WM'
base=root+'/data/pusht_noise/train/'
states=torch.load(base+'states.pth',map_location='cpu',weights_only=True).numpy()
actions=torch.load(base+'rel_actions.pth',map_location='cpu',weights_only=True).numpy()
lengths=pickle.load(open(base+'seq_lengths.pkl','rb'))
rows=[]
with h5py.File(root+'/lewm_storage/datasets/pusht_expert_train.h5','r') as h:
    ep=0; offset=int(h['ep_offset'][ep]); n=int(h['ep_len'][ep])
    assert n == int(lengths[ep])
    cap=cv2.VideoCapture(base+f'obses/episode_{ep:03d}.mp4')
    hframes=h['pixels'][offset:offset+n]
    hs=h['state'][offset:offset+n]
    ha=h['action'][offset:offset+n]
    frame_diffs=[]; state_diffs=[]; action_diffs=[]
    for t in range(n):
        ok,bgr=cap.read()
        if not ok: raise RuntimeError(f'decoding failed at {t}')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        frame_diffs.append(float(np.abs(rgb.astype(np.int16)-hframes[t].astype(np.int16)).mean()))
        state_diffs.append(float(np.max(np.abs(states[ep,t,:5]-hs[t,:5]))))
        action_diffs.append(float(np.max(np.abs(actions[ep,t]/100-ha[t]))))
    cap.release()
    for t in range(n-1):
        rows.append({'t':t,'obs_rgb_mae':frame_diffs[t], 'next_obs_rgb_mae':frame_diffs[t+1],
                     'state_error':state_diffs[t], 'action_error':action_diffs[t],
                     'next_state_error':state_diffs[t+1]})
result={'episode_id':ep,'length':n,'transition_count':len(rows),
        'action_transform':'DINO raw relative action / 100',
        'observation_note':'Both RGB 224x224; compare decoded video and HDF pixels, not bit-identical.',
        'max_image_mae':max(frame_diffs),'max_state_error':max(state_diffs),
        'max_action_error':max(action_diffs), 'transitions':rows}
with open(root+'/runs/week3/transition_check.json','w') as f: json.dump(result,f,indent=2)
print('Checked',len(rows),'transitions; max errors',result['max_image_mae'],result['max_state_error'],result['max_action_error'])
