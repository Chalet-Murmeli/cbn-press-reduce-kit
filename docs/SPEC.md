# cbn_press_reduce 数据契约与数值规范

## 1. 核心业务对象：六面顶压机合成腔传感记录（`AnvilReading`）

每条六缸传感记录包含以下字段：

| 字段名 | 类型 | 物理含义与有效约束 |
|---|---|---|
| `press_id` | `str` | 六面顶压机设备编号，如 `CBN-P01` |
| `anvil_axis` | `str` | 顶锤轴向，严格限定于 `{"X+", "X-", "Y+", "Y-", "Z+", "Z-"}` |
| `oil_pressure_mpa` | `float` | 液压缸油压（MPa），常规范围 `40.0–120.0` |
| `heating_power_kw` | `float` | 石墨加热管输入功率（kW），常规范围 `1.0–25.0` |
| `cavity_temp_k` | `float` | 合成腔热电偶测量温度（K），必须有限且 `> 0`（异常断偶哨兵值隔离） |
| `pyrophyllite_seal_mm` | `float` | 叶蜡石传压块密封边挤出厚度（mm），`>= 0.0` |
| `hold_minutes` | `float` | 高温高压保压时长（分钟），`>= 0.0` |
| `target_cell_gpa` | `float` | 腔内目标/实测标定静压（GPa），常规范围 `3.5–7.5` |
| `sample_conf` | `float` | 传感器置信权重，约束于 `[0.0, 1.0]` |
| `is_blank_slot` | `bool` | PLC 空槽占位标志；为 `True` 时强制零贡献掩码 |
| `cycle_ts` | `int` | 合成周期时间戳（秒级整数），须满足 `cycle_ts <= cutoff_ts` |
| `seq_id` | `int` | 帧内序列号，用于与 `(press_id, cycle_ts, anvil_axis)` 共同构成唯一规范键 |

规范化样本键格式：
`sample_key = f"{press_id}|{cycle_ts:012d}|{anvil_axis}|{seq_id:06d}"`

## 2. 合成工艺配方与校准规则（`SynthesisRecipe`）

5 维标准化特征固定顺序为：
`("oil_pressure_mpa", "heating_power_kw", "cavity_temp_k", "pyrophyllite_seal_mm", "hold_minutes")`

给定生效配方 `recipe`：
- 对每个通道 $j$，采用 `Decimal` 精确平移缩放：
  `x_j = (Decimal(str(raw_j)) - Decimal(str(baseline_j))) / Decimal(str(scale_j))`
- 当配方缩放因子绝对值 `< 1e-12` 或批次动态统计方差 `< 1e-12` 时，触发零方差保护并输出 `0.0`。
- 若样本 `is_blank_slot=True`，则不进入统计量计算，特征置零且 `effective_weight = 0.0`。
- 若样本任意核心数值通道出现 `NaN`、`Inf`、腔温 `<= 0` 或断偶哨兵码（如 `-999.0`、`99999.0`），则标记为热电偶/传感故障记录并隔离，不进入归约。

## 3. 六缸过压偏置仲裁规则（`chamber_shield`）

- 单样本配方基准仲裁（批大小无关，用于流式微批等价路径）：
  `delta = abs(oil_pressure_mpa - recipe.baseline_oil_mpa)`
  - 若 `oil_pressure_mpa > max_safe_oil_mpa` 或 `delta > 2 * recipe.overpressure_delta_mpa`：`QUARANTINE`，`scale_factor = 0.0`。
  - 否则若 `delta > recipe.overpressure_delta_mpa`：`DOWNWEIGHT`，`scale_factor = recipe.overpressure_delta_mpa / delta`。
  - 否则：`ACCEPT`，`scale_factor = 1.0`。
- 六缸同周期截面仲裁（按 `(press_id, cycle_ts)` 分组，先对非空槽样本按 `anvil_axis` 排序并计算精确油压中位数）：
  检查各轴相对同压机中位油压的偏置差 `|oil_pressure_mpa - median_mpa|`，识别单缸偏载过压并输出 `ShieldedAnvilRecord`。

## 4. 确定性定点归约与步进更新规范

- 定点刻度常量：`TICK_SCALE = 10**15`（十进制精确量化 `ROUND_HALF_EVEN`）。
- 单样本残差与梯度：
  - `pred = sum(w_j * x_j) + b`
  - `residual = pred - target_cell_gpa`
  - `eff_w = sample_conf * shield_scale`（空槽或隔离样本为 `0.0`）
  - 累加器保存整数 `grad_ticks[5]`、`bias_tick`、`loss_tick`、`weight_tick` 及 `active_count`。
- 幺半群合并：`merge_shards(shards)` 逐项整数字段相加，保证任意切批粒度、任意排列顺序与任意空槽填充数量下的归约结果误差 `<= 1e-12`。
- 权重步进更新（`press_accum`）：
  - 归一化均值梯度 `g_mean = grad_sum / weight_sum`
  - 加 L2 正则项：`g_reg = g_mean + l2_reg * w`
  - L2 范数裁剪：若 `||g_reg||_2 > clip_norm`，按 `clip_norm / ||g_reg||_2` 同比缩放
  - 自适应学习率：`lr_t = base_lr / (1.0 + lr_decay * step_index)`
  - 产生全新不可变 `PressModelState`，原状态保持只读。

## 4A. 腔压预测、换版连续性与当班资格门控（`chamber_predict`）

- 预测始终从账本**实时解析**活动配方与最新有效检查点（`resolve_context`），不缓存任何版本化业务上下文；撤回或回滚生效后，预测自动只认恢复后的配方与检查点。
- 单样本预测 `pred = b + sum_j w_j * (r_j - baseline_j) / scale_j`，全程 `Decimal(prec=44)`，批聚合使用与 `hex_merge` 同构的 `10^15` 定点整数刻度：
  - `sum_gpa`、加权和、权重和均以整数 tick 累加，`merge_prediction_batches` 对乱序/分批结果按相同 tick 算术合并，大偏移读数（如 `1e9 K` 量级腔温）下乱序分批预测与整批预测逐量一致（容差 `<= 1e-12`）。
- 换版分类（`classify_handover`）：
  - 仅五个 `baseline_*` 字段变化记为 `BASELINE_ONLY`；任一 `scale_*` 或安全/优化策略字段变化记为 `FULL_REVISION`。
  - 基准-only 换版时，特征尺度与权重不变，预测漂移为常量 `-sum_j w_j * (b'_j - b_j) / s_j`；账本发布新版时将其相反数并入偏置：`b' = b + sum_j w_j * db_j / s_j`，同一试样交接前后预测差严格为零（`max_prediction_drift = 0`，实测漂移 `<= 1e-12`）。
  - 安全仲裁参照系独立于校准基准：`SynthesisRecipe.arbitration_baseline_oil_mpa` 在基准-only 换版时保持不变，保证降权/隔离裁决与有效权重也不随换版跳变；未显式设置时回退为 `baseline_oil_mpa`。
- 当班资格门控（`evaluate_eligibility`）逐试样给出可出数裁决：
  - 可出数：`ELIGIBLE_OK`、`ELIGIBLE_DOWNWEIGHTED`（降权但仍有正贡献）。
  - 拒绝：`REJECT_BLANK_SLOT`、`REJECT_SENSOR_FAULT`、`REJECT_FUTURE_WINDOW`、`REJECT_INVALID_AXIS`、`REJECT_DUPLICATE_KEY`、`REJECT_QUARANTINED`、`REJECT_BATCH_HELD`、`REJECT_BATCH_INVALIDATED`。
  - 账本模式下门控每次调用扫描提交账本：`HELD` 批次关联试样一律暂停出数，`RETRACTED`/`ROLLED_BACK` 批次关联试样按作废拒绝；`sample_batch_owner` 提供试样键到批次键的归属映射。
- 派生校准表（基准/尺度 Decimal 元组）使用容量受限 LRU（默认 256 条，键为 `(recipe_id, version)`），频繁换版下内存有界、热路径命中缓存。

## 4B. 作废批次隔离与核对单有效视图（`cycle_ledger`）

- 提交状态四态：`COMMITTED` / `HELD` / `RETRACTED` / `ROLLED_BACK`；后两者属于失效状态（`INVALID_COMMIT_STATUSES`）。
- 对已失效 `batch_key` 的任何重放（`commit_batch` 或 `PressVerifyService.run_synthesis_batch`）抛 `InvalidatedBatchError`（HTTP 映射 `409`），禁止静默回放旧结果；需以新批次键按恢复后配方重新提交。
- `list_valid_commits` 仅返回 `COMMITTED`/`HELD` 行，核对单与 `max_observed_deviation` 统计只认有效提交；`list_commits` 仍保留完整审计轨迹。
- 回滚至检查点时，后续 `HELD` 与 `COMMITTED` 提交一并级联标记 `ROLLED_BACK`，并在同一事务内激活恢复检查点所属配方版本。

## 5. SQLite WAL 持久化表结构（`cycle_ledger`）

SQLite 数据库启用 `PRAGMA journal_mode=WAL` 与 `PRAGMA foreign_keys=ON`，包含四张核心表：
1. `synthesis_recipes`：工艺配方版本表（复合唯一键 `(recipe_id, version)`，全局至多一条 `active=1`；含独立安全仲裁锚点 `arbitration_baseline_oil_mpa`，可空，空值回退为 `baseline_oil_mpa`）。
2. `anvil_checkpoints`：模型权重检查点表（记录 `recipe_id`、`recipe_version`、`step_index`、`weights_json`、`bias`、`weight_norm`、`checksum`、`rolled_back`）。
3. `press_batch_commits`：微批提交审计表（唯一键 `batch_key` 保证提交幂等，状态为 `COMMITTED` / `HELD` / `RETRACTED` / `ROLLED_BACK`；失效状态下重放抛 `InvalidatedBatchError`）。
4. `shielded_anvils`：被降权或隔离的顶锤异常记录表（关联 `batch_key`、`press_id`、`anvil_axis`、`delta_from_median_mpa`、`action`、`scale_factor`）。

## 6. HTTP API 与 CLI 契约

- CLI 入口：`python3 -m cbn_press_reduce.cli {demo,bench,prediction-parity,switch-stress,fault-replay,serve}`
  - `demo`：输出 JSON 摘要，包含接入统计、五路等价最大偏差、提交状态与账本快照。
  - `bench --items N --batches B`：输出吞吐量（samples/sec）与 `tracemalloc` 峰值内存（KiB）。
  - `prediction-parity`：验证大偏移读数下乱序/分批腔压预测与整批预测的定点等价性。
  - `switch-stress --switches K --predictions N --cache-capacity C`：频繁换版时延与峰值内存回归，基准-only 漂移必须为零、LRU 不得超容量。
  - `fault-replay`：依次回放并发切版冲突拦截、迟到分片撤回、检查点回滚隔离、基准-only 换版预测连续性、作废批次重放拒绝与异常传感屏蔽。
  - `serve --host H --port P`：启动标准库 `ThreadingHTTPServer`。
- HTTP 响应统一返回 `application/json; charset=utf-8`，错误状态码明确区分 `400`（参数/校验失败）、`404`（未找到路由或记录）、`409`（版本乐观锁冲突、拦截或作废批次重放）。
- 新增路由：
  - `POST /api/press/predict`：按当前活动配方与最新有效检查点返回逐试样腔压预测与定点批聚合。
  - `POST /api/press/eligibility`：返回当班可出数门控裁决（含 HELD/作废批次拒绝原因）。
  - `GET /api/press/commits?limit=N`：仅返回当前有效提交（核对单视图，隐藏撤回/回滚行）。
