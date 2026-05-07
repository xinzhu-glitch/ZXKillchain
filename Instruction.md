# DeepSeek 接入与评估操作说明

## 1. 这次改造做了什么

本次按“侧载接入、原始 phase 文件不改动”的原则，新增了三部分：

1. `llm_commander.py`
- DeepSeek API 桥接层。
- 负责 Prompt 组装、HTTP 调用、JSON 强校验、异常回退和权重映射。

2. `phase4_llm_bidirectional.py`
- Phase4 的 LLM 侧载执行器。
- 每个 step 调用 LLM 产出策略，再映射到 `defense/offense` 权重与重点目标加权。
- 输出独立目录：`results/phase4_llm/`，并写 `llm_trace.json`。

3. `llm_ab_benchmark.py`
- 升级为正式 A/B 评估器。
- 使用同一组 seed 做 paired 对比（Baseline vs LLM），输出均值、方差、delta、win-rate、综合胜率和图表。

## 2. API 接入点在哪里

核心接入点有两个：

1. API 调用层：`llm_commander.py`
- `DeepSeekCommander._request_chat_completion()`
- 这里真正发起 DeepSeek 请求（OpenAI 兼容接口）。
- 默认地址：`https://api.deepseek.com/chat/completions`
- 默认从环境变量读取：
  - `DEEPSEEK_API_KEY`
  - 可选 `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`, `DEEPSEEK_TEMPERATURE`, `DEEPSEEK_TIMEOUT_SECONDS`, `DEEPSEEK_MAX_TOKENS`

2. 算法注入层：`phase4_llm_bidirectional.py`
- `run_phase4_llm_simulation()` 的每个 step。
- 先调用 `resolve_step_priorities()` 得到原始基线权重。
- 再调用 LLM 获取策略并映射到优化器参数：
  - `strategy_to_priority_weights()`：将 `defense_offense_ratio`、`resource_conservation` 转为权重。
  - `_boost_priority_targets()`：将 `priority_targets` 对应候选的 score 放大。
- 若 API 异常、JSON 格式异常、低置信度，则自动回退基线策略。

## 3. 运行前准备

在项目根目录执行：

```bash
cd /mnt/sda/wrq/zhuxin/killchain
conda activate killchain
```

设置 API Key（不要写死到代码）：

```bash
export DEEPSEEK_API_KEY="sk-55dfbcf70f604bf28c448c78e6cc451f"
```

可选参数：

```bash
export DEEPSEEK_MODEL="deepseek-v4-flash"
export DEEPSEEK_BASE_URL="https://api.deepseek.com/chat/completions"
export DEEPSEEK_TEMPERATURE="0"
export DEEPSEEK_TIMEOUT_SECONDS="25"
export DEEPSEEK_MAX_TOKENS="450"
```

参数建议：在线逐 step 控制优先用 `deepseek-chat` 或低延迟模型；`deepseek-v4-pro` / R1 更适合 shadow 诊断或离线复盘。`DEEPSEEK_MAX_TOKENS` 不建议超过 500，否则每步延迟会明显增加，而当前输出 JSON 并不需要长文本。

## 4. 如何运行（从稳妥到正式）

### 4.1 先跑 Baseline（原生）

```bash
python phase4_bidirectional_ops.py --skip-visuals
# 参数说明：
# --war-scale 0: 战争规模档位，0表示小规模，1表示大规模；默认使用0
# --skip-visuals: 跳过可视化界面的渲染，大幅加快本地仿真计算速度
```

输出目录：`results/phase4/`

### 4.2 影子模式（只看建议，不影响执行）

用于先验证 LLM 建议是否合理。

```bash
python phase4_llm_bidirectional.py \
  --war-scale 0 \
  --llm-mode shadow \
  --llm-confidence-threshold 0.75
# 参数说明：
# --war-scale 0: 战争规模档位，0表示小规模，1表示大规模；默认使用0
# --llm-mode shadow: 设置为影子模式，会请求大模型但仅记录其建议，实际决策仍完全依赖基线算法
# --llm-confidence-threshold 0.75: 置信度阈值，若模型给出策略自身的置信度低于此值（即不确定），系统会直接忽略建议
```

### 4.3 软参与模式（推荐）

```bash
python phase4_llm_bidirectional.py \
  --war-scale 0 \
  --llm-mode soft \
  --llm-blend-factor 0.80 \
  --llm-confidence-threshold 0.75 \
  --llm-defense-target-boost 1.4 \
  --llm-offense-target-boost 1.15
# 参数说明：
# --war-scale 0: 战争规模档位，0表示小规模，1表示大规模；默认使用0
# --llm-mode soft: 软参与模式，这会将 LLM 提供的新权重机制和 Baseline 基线权重机制进行加权融合
# --llm-blend-factor 0.80: 融合占比，表示最终控制权重中 80% 基于 LLM，20% 基于基线 (要求模式为 soft)
# --llm-confidence-threshold 0.75: 置信度门槛，一旦模型不自信，该步立即100%退回给基线托管
# --llm-defense-target-boost 1.4: 防御重点目标最高提权系数，优先用于来袭 bomber / missile_truck 等高风险蓝方威胁
# --llm-offense-target-boost 1.15: 反击节点最高提权系数，避免红方节点过度挤占防御资源
# 默认启用 LLM safety gate：当核心资产比例较低或来袭压力过高时，自动拉高最低防御比例
```

### 4.4 硬参与模式（高风险，实验用）

```bash
python phase4_llm_bidirectional.py --war-scale 0 --llm-mode hard
# 参数说明：
# --war-scale 0: 战争规模档位，0表示小规模，1表示大规模；默认使用0
# --llm-mode hard: 硬参与模式，基线策略算法将被完全抛弃，完全无条件按照 LLM 每步推算的攻防权重分配火力
```

### 4.5 无网冒烟（不访问 DeepSeek）

用于验证程序链路。

```bash
python phase4_llm_bidirectional.py --war-scale 0 --disable-llm-network --llm-mode soft
# 参数说明：
# --war-scale 0: 战争规模档位，0表示小规模，1表示大规模；默认使用0
# --disable-llm-network: 离线冒烟测试模式，不发起真实的网络 API 请求（节约 token 与避免网络报错），模拟异常回退逻辑等
# --llm-mode soft: 在这里配置任意模式配合无网测试确保整个程序工程逻辑没有崩溃点
```

## 5. 如何评判“接入前后是否变好”

## 5.1 你当前评估器的问题（原版）

原版 `llm_ab_benchmark.py` 存在几个不足：

1. 主要是 mock 示例，不直接绑定 phase 仿真真实入口。
2. 只算均值，缺少波动、成对对比和胜率。
3. 雷达图未标准化，跨量纲比较会失真。
4. 没有 seed 成对控制，难判断增益是否来自随机性。

## 5.2 升级后评估器怎么评

已升级为 paired A/B：同一 seed 下比较 Baseline 与 LLM。

运行命令：

```bash
python llm_ab_benchmark.py \
  --trials 4 \
  --seed-base 2026 \
  --war-scale 0 \
  --llm-mode soft \
  --llm-blend-factor 0.80 \
  --llm-confidence-threshold 0.75 \
  --llm-defense-target-boost 1.4 \
  --llm-offense-target-boost 1.15
# 参数说明：
# --trials 8: 随机进行8组相互独立的回合场景测试，通过增加样本量抵抗仿真随机性
# --seed-base 2026: 固定基础随机种子，第一场seed为2026，第二场2027... 以确保该A/B实验是可以完美复现的
# --war-scale 0: 战争规模档位，0表示小规模，1表示大规模；benchmark 现已支持
# 余下的参数为运行大模型对比实验时的实际模式环境 (同 4.3 软参与测试的参数一致，你准备评估什么环境就对应传入什么参数)
```

输出目录：`results/llm_benchmark/`

关键输出：

1. `phase4_baseline_vs_llm_report.json`
- baseline/llm 的 mean/std
- paired_delta（delta_mean/delta_std/win_rate）
- `composite_win_rate`

2. `phase4_baseline_vs_llm_summary.txt`
- 关键指标的简明对比（见下方**指标释义**）

> **📊 评估指标释义 (Metrics Details)：**
> - **`combat_effect_score`** (综合战效得分): 考量战果与损耗后得到的整体效能打分（越高越好）。
> - **`target_neutralization_rate`** (目标中和率): 成功摧毁的敌方总计比例（越高越好）。
> - **`target_coverage_ratio`** (目标覆盖率): 我方火力有效覆盖的敌方节点占比（越高越好）。
> - **`resource_efficiency`** (资源效能/性价比): 总战果与我方武器消耗成本的除数比值（越高越好）。
> - **`weapon_cost`** (弹药资源消耗): 我方发射的各类武器弹药总成本（越低越好，但需保障战果）。
> - **`threat_damage`** (威胁毁伤/我方战损): 敌对力量对我方设施造成的伤害估值。此项变高代表我方防守失误、被打得越惨（**越低越好**）。
> - **`key_assets_remaining`** (核心资产留存): 战局最后我军重点保卫节点幸存的数量（越高越好）。

3. `phase4_baseline_vs_llm_bar_chart.png`
- 主要指标均值与误差条

4. `phase4_baseline_vs_llm_radar_chart.png`
- 归一化雷达图（考虑指标方向）

## 5.3 建议的判优门槛

建议以以下三条作为“可上线”的最低门槛：

1. `combat_effect_score` 的 `delta_mean > 0` 且 `win_rate >= 0.6`
2. `target_neutralization_rate` 不下降（`delta_mean >= 0`）
3. `weapon_cost`、`threat_damage` 不出现失控上升（可容忍小幅上升，但必须换来更高作战效能）

如果要更严格：

1. `composite_win_rate >= 0.65`
2. `key_assets_remaining` 均值不低于 Baseline

## 6. Trace 与可解释性检查

LLM 运行后重点看：

1. `results/phase4_llm/llm_trace.json`
- 每步 prompt
- 原始返回
- 是否采纳
- 回退原因
- 权重变化

2. `results/phase4_llm/summary.json`
- `llm_stats`：调用次数、采纳次数、错误次数、平均延迟、平均置信度

这两份文件用于排查“为什么这一步决策变差”。

## 7. 常见问题

1. 报错 `DEEPSEEK_API_KEY is not set`
- 说明没有 export key。

2. LLM 返回格式错误
- 程序会自动 fallback，不会中断仿真。
- 详细错误在 `llm_trace.json`。

3. 结果波动较大
- 增加 `--trials`（比如 12 或 16）。
- 固定 `--seed-base` 便于复现实验。

## 8. 推荐实验流程（最省时间）

```bash
# 1) baseline (跑通原生链路)
python phase4_bidirectional_ops.py --skip-visuals

# 2) llm soft (以65%的软融合比例让模型进行控制实验，验证大模型可用且API畅通)
python phase4_llm_bidirectional.py --war-scale 0 --llm-mode soft --llm-blend-factor 0.80 --llm-confidence-threshold 0.75 --llm-defense-target-boost 1.4 --llm-offense-target-boost 1.15

# 3) paired A/B (启动测评，按上述参数进行8个独立同源种子的战斗比对)
python llm_ab_benchmark.py --trials 8 --seed-base 2026 --llm-mode soft --llm-blend-factor 0.80 --llm-confidence-threshold 0.75 --llm-defense-target-boost 1.4 --llm-offense-target-boost 1.15
```

若你希望，我可以下一步继续给你补：

1. `phase2_llm_dynamic.py`（按你规划中的重规划重点截面注入）
2. `phase3_llm_multi_wave.py`（按波次弹药留存比例注入）
3. `phase5_llm_analyst.py`（读取 summary 自动归因复盘）
