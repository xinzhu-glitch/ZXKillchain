# Killchain 五阶段仿真项目

本项目实现了一个从静态单波到策略对抗评估的五阶段闭环仿真框架，核心目标是对侦-控-打链路在不同作战复杂度下进行建模、优化与评估。

- Phase 1: 静态单波闭环分配（MO-FWA）
- Phase 2: 动态单波滚动重规划（MO-FWA + 热启动）
- Phase 3: 多波次持续防御（BGWO）
- Phase 4: 双边攻防联合优化（Hybrid-BGWO）
- Phase 5: 策略对抗评估与可视化（基于 Phase 4 批评估）

## 1. 输入与输出

## 输入

主要输入来自统一配置文件:

- `scenario_scale_config.json`: 各阶段规模参数、基础平台数据、算法参数
- `killchain_scale_config.py`: 配置读取入口（`get_phase_scale` / `get_algorithm_config`）

## 输出

每个阶段会写入对应目录:

- `results/phase1/`
- `results/phase2/`
- `results/phase3/`
- `results/phase4/`
- `results/phase5/`

通用输出通常包含:

- `summary.json`: 结构化结果
- `summary.txt`: 人类可读摘要
- 各类图表 PNG / 动图 GIF（若未使用 `--skip-visuals`）

## 统一评价指标体系（Phase 2/3/4）

从当前版本开始，Phase 2、Phase 3、Phase 4 的 `summary.json` / `summary.txt` 已统一输出核心评价指标，并与 Phase 1 保持可比口径:

- `strike_efficiency`: 打击效能（`target_value * kill_probability` 累加）
- `weapon_cost`: 武器消耗成本（按发射累计）
- `threat_damage`: 侦察/指挥平台威胁暴露代价（按步累计）

并新增扩展指标用于更全面评估:

- `combat_effect_score`: 综合作战得分（效能减成本减威胁）
- `resource_efficiency`: 资源效率（效能与成本威胁比）
- `target_coverage_ratio`: 目标覆盖率
- `target_neutralization_rate`: 目标压制率
- `avg_kill_probability` / `kill_probability_std`: 平均毁伤概率及波动
- `avg_strikes_per_assignment`: 单次任务平均打击平台用量
- `assignments_per_step`: 每步平均任务密度

其中，Phase 4 还会额外给出攻防拆分指标:

- `defense_assignments` / `defense_efficiency`
- `offense_assignments` / `offense_efficiency`

## 2. 环境与运行

在项目根目录执行:

```bash
cd /mnt/sda/wrq/zhuxin/killchain
```

然后运行对应阶段脚本。

## 3. 五阶段运行命令

## Phase 1

```bash
python phase1_static_single_wave.py [--skip-visuals]
```

新增参数:

- `--skip-visuals`: 跳过图表与 GIF 生成（默认关闭）

## Phase 2（动态单波）

```bash
python phase2_dynamic_single_wave.py [--use-gaussian-noise] [--noise-std 2.0] [--skip-visuals]
```

新增参数:

- `--use-gaussian-noise`: 启用目标位置观测高斯噪声（默认关闭）
- `--noise-std`: 高斯噪声标准差，仅在启用噪声时生效，默认 `2.0`
- `--skip-visuals`: 跳过图表与 GIF 生成（默认关闭）

说明:

- 默认不加噪声，保持原始行为
- 启用噪声后，分配过程使用带误差观测位置，目标真实运动仍按动力学推进

## Phase 3（多波次）

```bash
python phase3_multi_wave_defense.py \
  [--enable-difficulty-curve] \
  [--wave-intensity-growth 0.08] \
  [--enable-state-validation] \
  [--skip-visuals]
```

新增参数:

- `--enable-difficulty-curve`: 启用波次难度递增（默认关闭）
- `--wave-intensity-growth`: 波次强度增长率，默认 `0.08`
- `--enable-state-validation`: 启用跨波次状态一致性校验（软/硬约束分层，默认关闭）
- `--skip-visuals`: 跳过图表与 GIF 生成（默认关闭）

说明:

- 难度曲线会提升后续波次目标的综合强度（价值/阈值/速度）
- 状态校验包含:
  - 硬约束: 弹药非负、冷却非负、发射后的弹药与冷却一致性
  - 软约束: 弹药低水位、全平台冷却等风险提示

## Phase 4（双边攻防）

```bash
python phase4_bidirectional_ops.py \
  [--war-scale 0] \
  [--enable-dynamic-priority] \
  [--defense-boost 0.8] \
  [--critical-asset-ratio 0.6] \
  [--enable-conflict-gantt] \
  [--skip-visuals]
```

新增参数:

- `--war-scale`: Phase4 战争规模档位，`0=small`、`1=large`，默认 `0`
- `--enable-dynamic-priority`: 启用防御/进攻动态权重（默认关闭）
- `--defense-boost`: 动态防御权重增强强度，默认 `0.8`
- `--critical-asset-ratio`: 关键资产告警阈值比例（0~1），默认 `0.6`
- `--enable-conflict-gantt`: 输出互斥冲突甘特图（`conflict_gantt.png`，默认关闭）
- `--skip-visuals`: 跳过图表与 GIF 生成（默认关闭）

说明:

- `--war-scale 0` 使用小规模 Phase4（原始 25/4/30 平台与 20/4 目标配置）
- `--war-scale 1` 使用放大后的大规模 Phase4（100/12/120 平台与 80/25 目标配置）
- 启用动态权重后，关键资产受威胁时防御优先级会自动提高
- 甘特图基于 `broken_barh` 展示打击平台的:
  - 防御开火区段
  - 进攻开火区段
  - 冷却区段
  - 争抢/冲突窗口

## Phase 5（策略对抗评估）

```bash
python phase5_strategy_evaluation.py \
  [--parallel] \
  [--jobs 0] \
  [--enable-radar-chart] \
  [--radar-top-n 3] \
  [--phase4-enable-dynamic-priority] \
  [--phase4-defense-boost 0.8] \
  [--phase4-critical-asset-ratio 0.6] \
  [--skip-visuals]
```

新增参数:

- `--parallel`: 启用多进程并发评估（默认关闭）
- `--jobs`: 并发进程数，`<=0` 表示自动，默认 `0`
- `--enable-radar-chart`: 输出多维指标雷达图（`radar_metrics.png`，默认关闭）
- `--radar-top-n`: 雷达图展示前 N 个策略组合，默认 `3`
- `--phase4-enable-dynamic-priority`: 在 Phase5 内部调用的 Phase4 仿真中启用动态权重
- `--phase4-defense-boost`: 传递给 Phase4 的动态防御增强系数
- `--phase4-critical-asset-ratio`: 传递给 Phase4 的关键资产比例阈值
- `--skip-visuals`: 跳过图表与 GIF 生成（默认关闭）

雷达图指标维度:

- Blue survival
- Resource remain
- Red neutralization
- Counterstrike effect
- Compute efficiency

## 4. 推荐运行方式

快速无图验证:

```bash
python phase1_static_single_wave.py --skip-visuals
python phase2_dynamic_single_wave.py --skip-visuals --use-gaussian-noise --noise-std 1.5
python phase3_multi_wave_defense.py --skip-visuals --enable-difficulty-curve --enable-state-validation
python phase4_bidirectional_ops.py --skip-visuals --war-scale 0 --enable-dynamic-priority
python phase5_strategy_evaluation.py --skip-visuals --parallel --jobs 4
```

完整输出（含图表）建议单阶段运行，避免一次性耗时过长。

## 5. 结果解读要点

- 优先查看各阶段 `summary.json` 的 `metrics` 字段
- 关注跨阶段一致性:
  - Phase2 噪声开关对拦截成功率影响
  - Phase3 难度曲线对波次后半程资源压力影响
  - Phase4 动态权重对关键资产保全的提升幅度
  - Phase5 并发后计算效率与综合得分的折中

如果你希望，我可以继续补一份 `run_all.sh`，把常用组合（快速验证/完整可视化/高噪声压力测试）封装成一键脚本。