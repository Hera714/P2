Week 2 / B / [P1] - LeWM single training batch gradient check
Run: 2026-11-30 11:41-11:44 (AutoDL, /root/envs/lewm, RTX 4080 SUPER)

VERDICT: PASS
  - 297/297 trainable tensors (18,034,478 params) receive grad (not None)
  - encoder 198/198 non-zero, predictor 81/81 grad (15 non-zero at step 1)
  - AdamW step changes 285/297 tensors, max |delta| = 5.03e-5
  - Step-1 zero grads are AdaLN-Zero init gates; step 2 onward 297/297 non-zero
  - Official pretrained pusht/lewm checkpoint: 297/297 non-zero at step 1
  - eval.py freezes the model (loss.requires_grad = False)
  - bf16 autocast: finite loss, no NaN/Inf grads

Re-run:
  conda activate /root/envs/lewm
  export STABLEWM_HOME=/autodl-fs/data/data/IN-WM/lewm_storage
  cd /autodl-fs/data/data/IN-WM/external/le-wm
  python /root/inwm-migration/w2_train_grad_probe.py
  python /root/inwm-migration/w2_train_grad_probe2.py

See w2_lewm_grad_check.md for the full report.
