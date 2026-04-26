# Requirements: Uncertainty

**Defined:** 2026-04-26
**Core Value:** Parameter recovery and trajectory validation — prove the model fitting pipeline correctly recovers what it claims to measure before interpreting real behavioral data.

## v1 Requirements

Requirements for code cleanup and hardening. Each maps to roadmap phases.

### Code Structure

- [ ] **STRUCT-01**: 合并或消除冗余拟合脚本（`2.0fit_subject_stages.py`、`2.1`、`2.2`），确定唯一规范版本
- [ ] **STRUCT-02**: 移除或归档 `reference/` 目录中的老旧代码副本，消除混淆源
- [ ] **STRUCT-03**: 统一脚本入口风格（参数传递、`argparse` 约定、`PROJECT_ROOT` 注入方式）
- [ ] **STRUCT-04**: 为 `model/` 提供一致的公共 API 导出（检查 `__init__.py` 的 `__all__` 完整性）
- [ ] **STRUCT-05**: 提交所有未追踪的新脚本和测试文件（`2.4`、`2.5`、`3.6` 及对应测试）

### Validation & Safety

- [ ] **VALID-01**: 修复 `mu_prior` 不一致（模拟中 0.0 vs 拟合中 3.5），统一为显式参数或加入优化向量
- [ ] **VALID-02**: 消除硬编码形状假设（`(14,)`、`(8,)`、`(15,15)`），改为从 `geometry` 常量推导
- [ ] **VALID-03**: 统一节点索引双约定（外部 1-based vs 内部 0-based），添加边界转换函数和文档
- [ ] **VALID-04**: 确保 `model_spec` 在所有调用链中完整传递，消除静默回退至 `DEFAULT_MODEL_SPEC` 的风险
- [ ] **VALID-05**: 为 `normalization="global_scaling"` 的 `scaler` 必传路径添加显式校验，消除运行时才报错的问题

### Testing

- [ ] **TEST-01**: 为新增脚本（`2.4simulate_model_grid.py`、`2.5fit_simulation_grid.py`、`3.6plot_simulation_combined_diagnostics.py`）补充单元测试
- [ ] **TEST-02**: 为 `model/fit.py` 中核心拟合函数添加边界条件测试（空输入、单元素、极端值）
- [ ] **TEST-03**: 为 `model/forward.py` 前向计算添加对照测试（已知参数 → 已知输出）
- [ ] **TEST-04**: 为节点索引转换路径添加集成测试（确保 1-based 和 0-based 不混用）
- [ ] **TEST-05**: 为 `model_spec` 传播路径添加端到端测试（确保 `DEFAULT_MODEL_SPEC` 不被意外使用）

### Configuration & Reproducibility

- [ ] **CONF-01**: 固定依赖版本（`environment.yaml` 添加版本 pin 或生成 `requirements.txt`）
- [ ] **CONF-02**: 修复 `Parallel` 后端锁定为 `"loky"` 的问题，允许配置可选后端
- [ ] **CONF-03**: 修复 `_default_parallel_jobs()` 始终返回 1 的问题，改为检测 CPU 核心数
- [ ] **CONF-04**: 清理 `__pycache__` 追踪问题（确保 `.gitignore` 包含 `**/__pycache__/`）
- [ ] **CONF-05**: 清理 `scripts/figs_bak/` 中的陈旧图片备份

### Documentation

- [ ] **DOC-01**: 为 `model/core.py` 中所有公共函数补充参数说明和返回值类型标注
- [ ] **DOC-02**: 为拟合参数边界常量（`EXPLORE_BOUNDS_BASE` 等）添加含义注释和单位说明
- [ ] **DOC-03**: 为 `model_spec` 配置系统添加使用指南（合法值、默认值、影响范围）

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Simulation Ground Truth

- **SIM-01**: 从已知模型参数模拟实验数据（显式参数覆盖能力）
- **SIM-02**: 保存 ground-truth 轨迹数据（mu_traj, sigma_traj）
- **SIM-03**: 模拟元数据中标记 forced-stop 试次
- **SIM-04**: 模拟元数据中保存标准化统计量供拟合复用

### Fitting Validation

- **FIT-01**: 用相同模型拟合回模拟数据（身份检查：sim spec == fit spec）
- **FIT-02**: 逐参数恢复评估（Pearson r, RMSE, 符号一致性）
- **FIT-03**: 探索阶段准确率对比（含 ground-truth 参考线）
- **FIT-04**: 选择阶段准确率对比（含 ground-thruth 基线 + 随机基线）
- **FIT-05**: NLL 合理性检查（拟合 NLL vs ground-truth 参数下的 NLL）
- **FIT-06**: 独立随机种子控制（模拟与拟合之间）
- **FIT-07**: Oracle 轨迹对比（用 ground-truth vs 拟合探索参数计算停止/选择恢复）
- **FIT-08**: 逐参数恢复汇总表（真实值、拟合值、误差、RMSE、通过/失败标记）

### Diagnostics

- **DIAG-01**: 信念轨迹可视化（含 ground-truth 轨迹叠加）
- **DIAG-02**: 观测噪声 sigma 分布图（含 ground-truth 曲线叠加）
- **DIAG-03**: 真实 vs 恢复参数散点/柱状图
- **DIAG-04**: Ground-truth vs 拟合轨迹叠加图（uncertainty + value，逐节点逐层）
- **DIAG-05**: 分解轨迹对比（mu_path 和 sigma_path 分开）
- **DIAG-06**: 参数恢复 corner plot（corner.corner + ground-truth 叠加线）
- **DIAG-07**: 多指标恢复面板（Pearson r, RMSE, bias, SD ratio, 符号一致性）
- **DIAG-08**: 组合诊断图（整合参数恢复 + 轨迹对比 + 准确率）
- **DIAG-09**: 分层恢复报告（探索和选择分开报告）

### Stability

- **STAB-01**: 多种子包装器（N=5-10 seeds），所有恢复指标的均值 + 标准差
- **STAB-02**: 偏差检测（逐参数的均方符号误差是否显著偏离零）
- **STAB-03**: 恢复稳定性报告（跨种子的 test-retest）
- **STAB-04**: 轨迹指标 MATE（Mean Absolute Trajectory Error）

### Publication Quality

- **PUB-01**: 自文档化模拟元数据（可追溯任何图到精确参数）
- **PUB-02**: 出版质量图片（PDF, 300 DPI, 色盲友好调色板, 衬线字体）
- **PUB-03**: 图片标题和文件名自文档化模拟条件

## Out of Scope

| Feature | Reason |
|---------|--------|
| Multi-model grid comparison | Focus on single model variant for this milestone |
| Model structure changes (new update rules, policies) | Use existing model as-is |
| Real data analysis | Simulation validation must come first |
| Hierarchical/multi-subject estimation | Requires completely different estimation approach (MCMC/VI) |
| Posterior predictive checks on real data | Separate milestone; this focuses on known-ground-truth |
| New package setup (setup.py/pyproject.toml) | Codebase stays as scripts-based research code |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| STRUCT-01 | Phase 1: critical-fixes | Pending |
| STRUCT-02 | Phase 1: critical-fixes | Pending |
| STRUCT-03 | Phase 1: critical-fixes | Pending |
| STRUCT-04 | Phase 2: validation-hardening | Pending |
| STRUCT-05 | Phase 1: critical-fixes | Pending |
| VALID-01 | Phase 1: critical-fixes | Pending |
| VALID-02 | Phase 2: validation-hardening | Pending |
| VALID-03 | Phase 2: validation-hardening | Pending |
| VALID-04 | Phase 2: validation-hardening | Pending |
| VALID-05 | Phase 2: validation-hardening | Pending |
| TEST-01 | Phase 2: validation-hardening | Pending |
| TEST-02 | Phase 3: tests-and-docs | Pending |
| TEST-03 | Phase 3: tests-and-docs | Pending |
| TEST-04 | Phase 3: tests-and-docs | Pending |
| TEST-05 | Phase 3: tests-and-docs | Pending |
| CONF-01 | Phase 3: tests-and-docs | Pending |
| CONF-02 | Phase 2: validation-hardening | Pending |
| CONF-03 | Phase 2: validation-hardening | Pending |
| CONF-04 | Phase 1: critical-fixes | Pending |
| CONF-05 | Phase 1: critical-fixes | Pending |
| DOC-01 | Phase 3: tests-and-docs | Pending |
| DOC-02 | Phase 3: tests-and-docs | Pending |
| DOC-03 | Phase 2: validation-hardening | Pending |

**Coverage:**
- v1 requirements: 21 total
- Mapped to phases: 21
- Unmapped: 0 ✓

---
*Requirements defined: 2026-04-26*
*Last updated: 2026-04-26 after roadmap creation*