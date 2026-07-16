# Path-IG 参数边界实验 v1 运行说明

正式实验根目录为 `outputs/path_ig_boundary_diagnostics/v1/`。旧目录
`outputs/path_ig_reimplemented/` 只用于估算计算成本，不作为正式证据。所有并行命令
默认令每个进程的 BLAS、OpenMP 和 Numba 使用单线程。

## 1. Wave 0 与 Wave A

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py init
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py smoke --workers 2
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py wave-a --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py reduce-a --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py analyze-h1
```

若 H1 标记需要算法交叉检查，再执行：

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py crosscheck-h1 --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py analyze-h1
```

`wave-a` 可安全中断并用同一命令续跑。只有 schema、task、配置、数据和代码哈希
全部匹配的结果才会跳过。四个 shard 仅按 inner-train NLL 合并；inner-validation
不参与候选选择，outer-test 在本阶段不读取。正式基线为 162 个 fit、648 个 shard、
7,776 次 restart。

## 2. Wave B

初始 profile、精确子模型和二维网格：

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py register-b
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py wave-b-profiles --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py wave-b-variants --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py reduce-b-variants --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py wave-b-ridges --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py analyze-b
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_audits.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_audits.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_audits.py analyze
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_profile_upgrades.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_profile_upgrades.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_profile_upgrades.py consolidate
```

正式 H4–H6 后续审计按以下顺序执行；每个 `run` 均可原命令续跑：

```bash
# H4：二维网格精化、10% 审计、bootstrap-v2 与预测等价
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_ridge_refinement.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_ridge_refinement.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_ridge_refinement.py analyze
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_profile_audit.py register-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_profile_audit.py run-audit --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_profile_audit.py analyze-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_profile_audit.py register-upgrades
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_profile_audit.py run-upgrades --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_profile_audit.py consolidate
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py register-initial
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py run-initial --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py analyze-initial
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py register-extension
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py run-extension --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py analyze-final
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_bootstrap_v2.py audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_predictions_v3.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_predictions_v3.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h4_predictions_v3.py analyze

# H5：fixed-scale profile、10% 审计与不变性 v4
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profiles.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profiles.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profiles.py analyze
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profile_audit.py register-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profile_audit.py run-audit --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profile_audit.py analyze-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profile_audit.py register-upgrades
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profile_audit.py run-upgrades --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_profile_audit.py consolidate
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_invariance_v4.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h5_invariance_v4.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/analyze_boundary_wave_b_h5_invariance_v4.py

# H6：repeat × distance profile 与多起点审计
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_repeat_distance.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_repeat_distance.py run --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_repeat_distance.py analyze
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_profile_audit.py register-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_profile_audit.py run-audit --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_profile_audit.py analyze-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_profile_audit.py register-upgrades
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_profile_audit.py run-upgrades --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_b_h6_profile_audit.py consolidate

PYTHONPATH=src:. python scripts/path_ig/finalize_wave_b_complete.py
```

当前正式快照已通过 14 个后续 registry 的完整审计：17,428/17,428 个任务有效；
`diagnostic_targets_v2.json` 冻结了 36 个目标，其中 29 个 stable。Wave C 门控数为
H7=25、H8=19、H9=26、H10=25。旧 pilot、H4 prediction-v2、H5
invariance-v2/v3 均在该文件中显式列为排除项。

Wave B 只处理 H1 冻结的 stable/split-sensitive 目标。profile 点固定目标坐标并重新
优化 nuisance parameters；10% 网格点接受完整 48-start 审计，发现超过
`epsilon_optimizer_ce` 的改善后整条 profile 升级。只有
`config/diagnostic_targets_v2.json` 的状态为 `wave_b_complete` 才可进入 Wave C。

## 3. Wave C

### 3.1 H9 效应真值校准 v2

H9 effect calibration v1 因同一目标不同 alpha 使用了不同 simulation/optimizer
seed，违反 common-random-number 设计，已由
`config/h09_effect_calibration_v1_superseded.json` 冻结并排除。保留其 lock、registry
和结果用于审计，但不得重跑、合并或引用为正式证据。

正式 v2 在每个 target 内共享搜索 seed，命令链为：

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py smoke
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py register
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py run-coarse --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py register-refinement
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py run-refinement --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py register-audit
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py run-audit --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py analyze
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c_h9_calibration_v2.py status
```

每一步注册都依赖前一步结果；不得提前创建 refinement/audit registry。`status` 是当前
完成数的权威来源。

### 3.2 H9 三阶段资源门控

先做只读成本计划，不注册任务：

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py plan-h9 --workers 112
```

计划依次为：① expected→expected、empirical replication、1×；② 仅对第一阶段仍需
区分的目标运行 expected→expected 的 2×/4× 与 design expansion；③ 最后才运行
sampled→expected 敏感性分析。每阶段从 50 replicate、6 starts 开始，MCSE 超过
0.03 时按计划扩展，失败条件和随机 10% 再升级为完整 48 starts。

`plan-h9` 只是 dry-run 上界。当前 `register-h9` 会一次注册全部设计、样本量和观测
模式，尚不能强制上述阶段门控；在增加 stage-selective registry 前，不应直接执行
下面的全量 H9 命令链：

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py register-h9
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py generate-h9 --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py fit-h9 --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py analyze-h9
```

### 3.3 H7 学习曲线

修复后的 H7 为每个 dataset × split 冻结一个 ordering manifest。shard 只保存 manifest
路径和内容哈希，不复制 trial ID；25%/50%/75% 是同一分层排序的嵌套前缀，30 条
排序共享同一 inner-validation，100% 端点只拟合一次，outer-test 不进入 manifest。
reducer 仅按 inner-train NLL 选解，随后才计算 validation 指标。当前 18 个父模型对应
9,828 个统计 fit 和 39,312 个 shard。

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py register-h7
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py run-h7 --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py reduce-h7 --workers 112
PYTHONPATH=src:. python scripts/path_ig/run_boundary_wave_c.py analyze-h7
```

H7 结论必须与 H9 恢复结果联合解释，不能只凭真实数据学习曲线归因于数据量。

### 3.4 H8、H10 与 Wave D 阻塞

H8 当前只有 `scripts/path_ig/audit_sessions.py` 的设计审计：Xixi 15 个 session、
Yaya20 20 个 session 可进入正式检验，Yaya_mask 3 个 session 仅作探索；其 summary
仍为 `partial_pooling_completed=false`。仓库尚无 session-specific、部分池化、
session 内 held-out 和 LOSO runner。

H10 尚无 conditional PPC runner、simultaneous band、候选机制拟合或正式 summary。
H10 只能在 H7/H8/H9 后针对仍未解释的目标注册，不能直接把 Wave B 的 25 个候选
全部解释为模型失配。

因此目前禁止执行 Wave D。不得手工补写 `outer_ready` 或伪造空 summary。
`run_boundary_wave_d.py create-lock` 只有在 H1–H10 的 `summary.json` 全部明确
`outer_ready=true`、`final/inner_decisions.json` 已冻结且尚未读取 outer 结果时才允许
成功；H8 未完成、H10 缺失或任一条件不满足都必须拒绝解锁。

## 4. 输出与审计

每个分析目录固定包含 `inputs.json`、`tables/`、`figures/` 和 `summary.json`。分析入口
缺少注册结果时直接失败，不会暗中补跑优化器。任务结果先写临时文件再原子重命名。

查看正式基线完成度：

```bash
PYTHONPATH=src:. python scripts/path_ig/run_boundary_experiment.py status
```
