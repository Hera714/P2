# JEPA-WMs Push-T：Week 3 单 episode 规划

- 代码 commit：`13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`。
- 模型：`runs/week3/jepa/pt_jepa-wm.pth.tar`；预测器和 proprio encoder 的 checkpoint 键完全匹配，epoch 50。
- 配置：`runs/week3/jepa/image_only_eval.yaml`，实际运行配置也保存在结果目录的 `args_eval.yaml`。在官方 Push-T 配置基础上：episode 数从 96 改为 1，使用本地模型权重，并应用户要求移除没有权重的 state decoder；保留图像 decoder、迭代解码、CEM 30 iterations / 300 samples / 10 elites / horizon 6、执行 6 个规划动作等配置。
- 数据：`pusht_noise` 验证集，seed 1；日志记录采样 episode 索引 7、offset 47；不保证是跨模型共同评测用例。
- 结果：一次完整 episode，规划和环境执行均完成；成功标记 false，episode reward 10.046183，结束距离 65.163795，state distance 98.151596，图像 LPIPS 0.0899257，embedding L2 0.756181。单例结果不能代表成功率。
- 耗时：第 0 步 CEM 优化 143.23 s；episode 163.64 s。GPU 为 RTX 4080 SUPER 32GB，运行期间观察显存约 18,808 MiB（采样值，非严格峰值）。
- 主日志：`runs/week3/jepa/image_only_eval_turbo.log`。输出目录：`runs/week3/jepa/pt_sweep/pt_4f_fsk5_ask1_r224_vjtranoaug_predAdaLN_ftprop_depth6_repro_2roll_save/simu_env_planning/week3_single_episode_image_decoder_no_state_decoder/`，包含 `eval.csv`、配置、专家和实际执行视频、`plan_vis/step0.gif`、损失图等。
- 正常结束后出现 PyTorch 未显式调用 `destroy_process_group()` 的警告；进程已退出，GPU 显存恢复到 1 MiB。未推送 GitHub。
