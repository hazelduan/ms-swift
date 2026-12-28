# Swift V5 与 FSDPTurbo 开发交接

本记录配合[实验总结](RESULTS.md)使用。面向维护 `turbo_v5` 的开发者。分支上的可执行代码和最近一次实验的本地改动分开记录，避免用实验结果替代分支验收。

## 从哪里接手

1. 锁定已验证的三仓组合。Swift 为 `eab038be52a2e1315450355256f751b33e88510f`，Twinkle 为 `45a86309a0a017d7eeb685b16de92107a705d0c1`，FSDPTurbo 为 `9ad2e0364f5b570f4917476ccdaa86de4f2a475e`。本次提交只增加实验记录。用可编辑安装指向各自检出，确认 CLI 和 Ray worker 载入的源码一致。
2. 先检查当前实现是否包含下表中的本地修复。直接运行上述提交，会复现旧行为。不要把旧的本地补丁重复叠加到已含修复的版本上。
3. 保留原分支结果作为对照。分别跑连续 4 步和两个各含 2 步的独立进程。每次使用空闲且健康的设备，输出目录相互隔离。不要复用或终止其他任务的 Ray 集群。

| 范围 | 已推送代码上的现象 | 本地修复及复核要点 |
|---|---|---|
| GKD | 首次在线采样前两次发布相同权重，恢复后多放行一批 prompt | `fit_rollout` 有离线回调时先准备训练设备并执行回调，需要采样时只发布一次。发布完成后恢复 driver。回调要求停止时不发布 |
| PPO 接口 | `sync_ref_model=true` 触发 manager 构造参数 `mode` 不兼容 | 由 Twinkle 判定传输方式，沿用独立 EMA channel 和同步超时。使用非对称系数验证方向 |
| PPO 参考状态 | 只恢复策略和 critic 不能还原历史滑动平均 | 在首次 EMA 更新后，完整训练 checkpoint 另存 `ref_model`，完整恢复时读回。只恢复模型参数的用法不等于续训 |
| 独立参考模型 | 不开启 EMA 时的已验证配方需要冻结参考 adapter | 使用同一个 35B 底模及冻结参考 adapter，历史对照取自 GRPO 第 2 步。该组仍然同步策略给 vLLM |

### 回归时应保留的反例

- GKD 原版本在第 2 步已有 8 条 prompt。恢复后同一份参数的两次发布将版本从 3 推到 5。同步模式下，基准版本 2、间隔 1、batch 4，采样容量因此达到 16。第 3 步最多能再取 8 条，超出一次训练所需。若只续一步，剩余步数会限制预取，可能掩盖问题。
- 旧版用 `0.5` 无法区分参考衰减和策略混合比例。Swift 的 `ref_model_mixup_alpha` 表示新策略比例，Twinkle 的 `sync_ema` 接收旧参考比例。复测设 `sync_ref_model=true`、`ref_model_sync_steps=1`、`ref_model_mixup_alpha=0.75`。独立校验 `ref(t) = 0.25 × ref(t-1) + 0.75 × policy(t)`，并与第 3 步误从底模重置、系数颠倒两种反例比较。
- 本轮只用带编号的训练 checkpoint 做续训。观察到 `checkpoint-final` 的 driver 记录不同于末次编号断点。例如连续 GKD 四步结束时，编号断点的 `handed/replay_skip_rows` 为 `4/4`，最终导出为 `3/0`。从最终导出继续训练可能重放最后一批，另需覆盖批中停止和离线混合训练。
## 代码入口

| 职责 | 阅读顺序 |
|---|---|
| V5 路由 | 设置 `USE_SWIFT_V5=1`，从 [RL CLI](../../../../swift/dev/cli/rl.py) 进入配置解析与 [参数校验](../../../../swift/dev/config/validate.py) |
| 模型及并行组 | [模型构建](../../../../swift/dev/builder/model.py) → [policy 角色分配](../../../../swift/dev/recipe/policy/assembly.py) 或 [教师构建](../../../../swift/dev/builder/teacher.py) |
| 在线迭代 | [policy](../../../../swift/dev/recipe/policy/run_policy.py) 和 [GKD](../../../../swift/dev/recipe/distill/run_distill.py) 共用 [fit_rollout](../../../../swift/dev/recipe/online.py) |
| 权重与样本状态 | [Swift 保存和恢复](../../../../swift/dev/recipe/utils.py) → [Twinkle checkpoint manager](https://github.com/hazelduan/twinkle/blob/45a86309a0a017d7eeb685b16de92107a705d0c1/src/twinkle/checkpoint_engine/manager.py) 和 [StreamingDriver](https://github.com/hazelduan/twinkle/blob/45a86309a0a017d7eeb685b16de92107a705d0c1/src/twinkle_agentic/async_rl/streaming_driver.py) |

接口分工保持不变。Swift 负责配置、角色、算法和训练循环。Twinkle 的 TransformersModel 和原生 FSDP2 策略负责模型拆分、优化器及通信。对 Qwen3.5 MoE，`expert_compute=fsdpturbo` 选择分组矩阵乘，`token_dispatcher` 单独选择分发与合并。使用 Turbo 专家计算不需要新的 RL Trainer。Critic 和奖励模型不继承策略 EP。对 Turbo LoRA PPO 使用独立参考模型，对 GKD 使用独立教师。

[四卡示例](../../../../examples/v5/train/multi-gpu/torchrun/fsdpturbo.sh) 展示了配置入口。示例使用全参和不同的辅助角色设置，复测下面的在线用例时按本表配置。

## 复现实验的条件

| 项目 | 取值 |
|---|---|
| 平台 | 单机 A5，Ascend 950DT，每卡 96 GiB。CANN 9.2，PyTorch 2.10，torch_npu 2.10.0.post4，Transformers 5.19，Ray 2.60，vLLM 0.34，vLLM Ascend 0.34.0rc1，A5 FLA 26.11 |
| 主模型 | Qwen3.5-35B-A3B，纯文本，BF16，HF SDPA，关闭思考，开启梯度重计算。LoRA 仅作用于 q_proj 和 v_proj，rank 8，alpha 16，dropout 0 |
| 训练 | `swift rl`，`mode=ray`，`backend=hf`，`parallel_spec=dp2`，`fsdp=fsdp2`。每卡 batch 2，累积 1，固定学习率 1e-4，训练和数据种子均为 1216 |
| 数据 | 本地 64 条带唯一 ID 的英文短句生成题，`dataset_shuffle=false`。每步 4 条回复，temperature 1.0，输入含回复最长 256 token，最多生成 24 token |
| 独立采样 | `sampler_mode=standalone`，`sampler_parallel_spec=tp2`，`vllm_tensor_parallel_size=2`，eager，显存比例 0.72，max_num_seqs 4，max_model_len 256，关闭 prefix caching，每步同步一次，超时 300 秒 |
| GRPO | 共 4 卡，每个 prompt 生成 2 条，beta 0。奖励为「不同英文单词数 ＋ min(回复字符数, 120) / 120」除以 24 |
| PPO | 共 8 卡，策略 2、采样 2、独立参考 2、critic 1、奖励 1。每个 prompt 生成 2 条，PPO epoch 1，kl_coef 和 beta 均为 0.05。额外的生成式评分与 critic 均使用 Qwen3.5-0.8B，规则和模型奖励权重分别为 1 和 0.1 |
| GKD | 共 5 卡，独立 Qwen3.5-0.8B 教师使用 vLLM，`teacher_backend=sampler`，`teacher_sampler_parallel_spec=dp1`，`gkd_logits_topk=16`，`lmbda=1`。每个 prompt 生成 1 条，全程走学生在线采样 |

`--fsdp_config` 使用下面的 JSON。

```json
{
  "expert_parallel": {
    "enabled": true,
    "ep_size": 2,
    "expert_compute": "fsdpturbo",
    "token_dispatcher": "native"
  },
  "mixed_precision": {"reduce_dtype": "fp32"},
  "reshard_after_forward": true
}
```

### 复现输入和角色

用 0 至 63 的整数 `i` 按顺序生成样本。主题依次为 `cloud forest cat river train harbor planet lamp boat snow village lighthouse comet drum bird bicycle`，循环四遍。`id` 为 q 加三位补零序号，`solution` 为主题。`messages` 仅含一条 user 消息，模板如下。

```text
Item {i}: Write a short vivid English sentence about a {topic}. Use varied words and reply with the sentence only.
```

GRPO 和 PPO 使用的规则奖励从生成回复中取文本，转小写、按空白切词后计不同单词数。PPO 复测显式传入 35B 底模作为 `ref_model`，使用 `ref_parallel_spec=dp2`、`critic_parallel_spec=dp1`、`orm_parallel_spec=dp1`，开启 EMA 时不额外加载冻结参考 adapter。PPO 使用 GAE 时 `kl_coef=0` 会关闭参考模型，即便传入 `sync_ref_model` 也可能跳过 EMA。复测保留非零 KL 并核对实际收到的参数。训练和推理的辅助模型使用兼容的词表。

### A5 环境约束

- 本次 torch_npu 对不同卡返回过相同 UUID。训练与采样分卡时设置 `TWINKLE_DISABLE_DIRECT_VLLM_SYNC=1`，用 Twinkle HCCL 通道传输，采样器再分发给 TP worker。这个设置仅验证了分卡路径。
- `vllm_engine_kwargs` 设为 `{"max_lora_rank":128,"max_num_batched_tokens":256,"lora_target_modules":["q_proj","v_proj","qkv_proj"]}`。上限 128 选择已有的 LoRA 算子路径，实际 rank 仍为 8。限制预热 token 数避免瞬时显存不足。旧的 FLA 26.9.1 在 GDN 预填充时报 161002，换用镜像配套 A5 FLA 后通过。
- 出现 HCCL EI0004 时先检查宿主机的 `/etc/hccl_rootinfo.json` 是否误建成目录。历史复测只在作业的私有挂载命名空间中隔离该路径。先用两卡真实 all-gather 检查 rank 数据。
- 短序列训练有卷积和 GDN 走 PyTorch 参考实现。vLLM 的共享内存关闭曾出现 `BufferError`，短测未发现丢包，长跑内存稳定性待测。初始化期间可能有外部进程加入，在线数据只用于功能验证。

## 如何验收 2＋2

1. 一组设置 `max_steps=4`。另一组先设置 `max_steps=2`，完整退出后使用相同设备规模、模型、种子及样本重新启动。新目录中设置 `max_steps=4`、`resume_from_checkpoint=<第一段输出>/checkpoint-2`、`resume_only_model=false`。每步保存，`save_only_model=false`，`add_version=false`。本次使用带编号的完整断点。PPO 第二段也要显式传入同一 `ref_model`、`sync_ref_model=true`、`ref_model_sync_steps=1` 和 `ref_model_mixup_alpha=0.75`。本地修复按当前同步周期判断参考状态是否已保存。漏传周期会回到默认值 512，可能跳过已有的参考权重。本次只验证了同步周期保持不变的续训。
2. 确认续训进程只执行第 3、4 步。读取每步 `trainer_state.json` 的 `cur_step`、`streaming_driver` 和 `checkpoint_manager`。按 `unacked_keys` 从 `queries` 还原实际交付的 ID，检查它们是否来自上一轮的 `pending_rows`。异步完成次序不要求相同。另查每个 rank 的 RNG 文件、Adam 步数和矩状态。
3. 设置 `TWINKLE_DRIVER_PROBE` 和 `TWINKLE_WEIGHT_SYNC_FINGERPRINT` 到每个作业独有的目录。对照发送端、采样器和两个 TP worker 的 40 个 LoRA 张量，按名称检查形状、dtype 和指纹。恢复后第一次采样应使用第 2 步保存的参数。整数指纹不区分元素排列，不能替代逐元素比较。不要将 EMA 的全量张量计入 LoRA 发布次数。
4. 对 PPO 再检查 `value_model` 的优化器、value head 和 `ref_model` 权重。区分策略发往采样器的 LoRA 流和策略更新参考模型的 EMA 流。完整保存参考权重有额外 I/O 和存储成本。按此次 35B 配置，每份参考约 66 GiB，轮转和临时写入也需预留空间。存储占用曾触发 Ray 的 95% 容量警告，运行和回读均完成。
5. GKD 的 `summary.json` 在原版和本地复测中都报告 `rollout_samples=0`，不单独用于验收。结合每步教师实际评分数、driver 交付事件、期望 prompt 集和权重版本核对。真实退出码、更新和保存状态必须同时满足要求。

原始 JSONL、模型权重和机器登录配置均未随文档提供。换数据后应重新生成期望 ID 和样本顺序。温度为 1 的在线生成存在随机性，不宜把逐位相等作为恢复是否正确的唯一判据。
