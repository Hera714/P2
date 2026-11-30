import json, pickle
import cv2, h5py, hdf5plugin, numpy as np, torch

root = '/autodl-fs/data/data/IN-WM'
base = root + '/data/pusht_noise/train/'
lengths = pickle.load(open(base + 'seq_lengths.pkl', 'rb'))
states = torch.load(base + 'states.pth', map_location='cpu', weights_only=True).numpy()
absolute = torch.load(base + 'abs_actions.pth', map_location='cpu', weights_only=True).numpy()
relative = torch.load(base + 'rel_actions.pth', map_location='cpu', weights_only=True).numpy()
results = []
with h5py.File(root + '/lewm_storage/datasets/pusht_expert_train.h5', 'r') as f:
    for episode in [0, 1, 2]:
        offset, n = int(f['ep_offset'][episode]), int(f['ep_len'][episode])
        cap = cv2.VideoCapture(base + f'obses/episode_{episode:03d}.mp4')
        for t in sorted(set([0, 1, 5, n - 2, n - 1])):
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f'video decode failed: {episode=} {t=}')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pix = f['pixels'][offset+t]
            scaled = cv2.resize(rgb, (pix.shape[1], pix.shape[0]), interpolation=cv2.INTER_LINEAR)
            state = f['state'][offset+t]
            action = f['action'][offset+t]
            results.append({'episode':episode, 'frame':t, 'lengths_equal':int(lengths[episode]) == n,
                            'dino_shape':list(rgb.shape), 'lewm_shape':list(pix.shape),
                            'state_first5_max_abs_error':float(np.max(np.abs(states[episode,t,:5] - state[:5]))),
                            'abs_action_max_abs_error':float(np.max(np.abs(absolute[episode,t] - action))),
                            'rel_action_max_abs_error':float(np.max(np.abs(relative[episode,t] - action))),
                            'rel_action_div100_max_abs_error':float(np.max(np.abs(relative[episode,t] / 100 - action))),
                            'resized_rgb_mean_abs_error':float(np.abs(scaled.astype(float)-pix.astype(float)).mean())})
        cap.release()
out = {'note':'Exploratory index-matched samples; resizing uses OpenCV bilinear, differing video codecs can change pixels. No full conversion implied.', 'samples':results}
with open(root + '/runs/week3/frame_comparison.json','w') as g: json.dump(out,g,indent=2)
print(json.dumps(out, indent=2))
