#!/bin/bash
# Launcher: writes the real installer and detaches it so SSH can return safely.
MAIN=/root/inwm-migration/_lewm_install_main.sh
cat > "$MAIN" <<'EOS'
#!/bin/bash
set -x
export PATH=/root/miniconda3/bin:$PATH
LOG=/root/inwm-migration/lewm_install.log
DONE=/root/inwm-migration/lewm_install.done
echo "START $(date)" >> "$LOG"

# Step 1: create python 3.10 env on system disk (overlay)
conda create -y -p /root/envs/lewm python=3.10 >> "$LOG" 2>&1
if [ $? -ne 0 ]; then echo "CONDA_FAIL $(date)" >> "$LOG"; echo 1 > "$DONE"; exit 1; fi

# Step 2: activate and check version
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/envs/lewm
python -V >> "$LOG" 2>&1

# Step 3: install LeWM dependencies (train + env extras)
python -m pip install --no-cache-dir "stable-worldmodel[train,env]" >> "$LOG" 2>&1
if [ $? -ne 0 ]; then echo "PIP_FAIL $(date)" >> "$LOG"; echo 2 > "$DONE"; exit 2; fi

# Step 4: verify imports
python - <<'PY' >> "$LOG" 2>&1
import torch, stable_worldmodel as swm, stable_pretraining as spt
print("LEWM_OK torch=", torch.__version__, "cuda=", torch.cuda.is_available())
print("swm_cache=", swm.data.utils.get_cache_dir())
PY
if [ $? -ne 0 ]; then echo "VERIFY_FAIL $(date)" >> "$LOG"; echo 3 > "$DONE"; exit 3; fi

echo "SUCCESS $(date)" >> "$LOG"
echo 0 > "$DONE"
EOS
chmod +x "$MAIN"
rm -f /root/inwm-migration/lewm_install.done
: > /root/inwm-migration/lewm_install.log
nohup bash "$MAIN" >/dev/null 2>&1 &
echo "LAUNCHED PID=$!"
