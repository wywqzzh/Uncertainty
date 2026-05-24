# =============================================================================
# 仿真恢复诊断图绘制脚本（仿真数据 + 拟合参数的综合诊断）
# =============================================================================
# 用途：对仿真数据拟合后的结果，绘制与真实被试相同布局的综合诊断图，
#       并额外叠加"真实生成参数"的对比标记（参数面板中的星号、观测噪声面板
#       中的真实曲线），以评估参数恢复效果（simulation-recovery analysis）。
# 依赖：通过 importlib 动态加载 3.5.plot_combined_diagnostics.py 模块及其
#       子模块（summary_script / obs_sigma_script / belief_script）。
#       仿真数据存放于 data/simulation/，拟合结果存放于 outputs/simulation_fit/。
# 输入：
#   - data/simulation/*_sim_clean.joblib       仿真 trial 数据
#   - data/simulation/*_sim_metadata.joblib    仿真生成参数（含 true model_spec 和参数真值）
#   - outputs/simulation_fit/<spec>/*.joblib   拟合结果
# 输出：单张 PNG 诊断图，叠加真实值对比标记。
# =============================================================================

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any
import types

import joblib


# ---------------------------------------------------------------------------
# 将项目根目录加入 sys.path，确保 model 包可被 import
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# 将当前模块注册到 sys.modules，确保 importlib 加载的子脚本能通过 __name__ 引用
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


# ---------------------------------------------------------------------------
# 全局路径常量
# ---------------------------------------------------------------------------
SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
SIMULATION_FIT_DIR = PROJECT_ROOT / "outputs" / "simulation_fit"
SIMULATION_FIGS_DIR = PROJECT_ROOT / "scripts" / "simulation_figs"


# =============================================================================
# 任务数据结构定义
# =============================================================================

@dataclass(frozen=True)
class SimulationCombinedTask:
    """单个仿真综合诊断图任务的参数封装。

    额外记录仿真端的 spec（simulation_update_mode 等）和拟合端的 spec
    （fit_update_mode 等），以便区分生成模型和恢复模型之间的差异。
    """
    dataset: str
    optimizer: str
    simulation_data_path: Path
    fit_output_dir: Path
    simulation_update_mode: str
    simulation_normalization: str
    simulation_biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    fit_update_mode: str
    fit_normalization: str
    fit_biases: str
    fit_model_spec: dict[str, Any]
    fixation_node: int
    title: str
    trim_largest: int
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    """单个仿真诊断图任务的结果记录。"""
    dataset: str
    simulation_update_mode: str
    simulation_normalization: str
    fit_update_mode: str
    fit_normalization: str
    sigma_prior_mode: str
    sigma_prior_value: float
    output_path: Path
    elapsed_seconds: float
    status: str


# =============================================================================
# 3.5 综合诊断图模块的动态加载（importlib）
# =============================================================================
# 本脚本复用 3.5.plot_combined_diagnostics.py 的全部绘图逻辑和子脚本引用。
# combined_script.summary_script -> 3.1  探索准确率/选择准确率/策略参数
# combined_script.obs_sigma_script -> 3.2  观测噪声随距离变化
# combined_script.belief_script    -> 3.3  belief 随时间演化

def _print_task_start(prefix: str, **items: object) -> None:
    """并行生成仿真诊断图时先输出当前组合，方便追踪任务状态。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _load_script_module(module_name: str, script_name: str):
    """通过 importlib 从文件路径加载脚本为模块。"""
    spec = importlib.util.spec_from_file_location(module_name, PROJECT_ROOT / "scripts" / script_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load script module {script_name}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 加载 3.5 综合诊断图模块，通过它可以访问 summary_script / obs_sigma_script / belief_script
# ---------------------------------------------------------------------------
combined_script = _load_script_module("combined_diagnostics_for_simulation", "3.5.plot_combined_diagnostics.py")


# =============================================================================
# 工具函数：文件名规范化与 CSV 解析
# =============================================================================

def _normalize_dataset_name(dataset: str) -> str:
    """清除数据集名称中可能带有的后缀（_sim_clean.joblib 等），保留基础名称。"""
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    for suffix in ("_sim_clean.joblib", "_clean.joblib", ".joblib", "_sim_clean", "_clean"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    """将逗号分隔的字符串解析为列表，确保非空。"""
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    """解析数据集名称列表并归一化。"""
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    """解析逗号分隔的选项列表并校验有效性。"""
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


# =============================================================================
# 仿真数据与元数据的加载
# =============================================================================

def _metadata_path_from_simulation_path(joblib_path: str | Path) -> Path:
    """从仿真数据路径推导对应的元数据文件路径。

    约定：*_sim_clean.joblib 对应 *_sim_metadata.joblib。
    """
    path = Path(joblib_path)
    name = path.name
    if not name.endswith("_sim_clean.joblib"):
        raise ValueError(f"Simulation joblib must end with '_sim_clean.joblib': {path}")
    return path.with_name(name[: -len("_sim_clean.joblib")] + "_sim_metadata.joblib")


def _load_simulation_model_spec(joblib_path: str | Path) -> dict:
    """从仿真元数据中加载生成时所使用的 model_spec（归一化后返回）。"""
    metadata = _load_simulation_metadata(joblib_path)
    if "model_spec" not in metadata:
        metadata_path = _metadata_path_from_simulation_path(joblib_path)
        raise ValueError(f"Simulation metadata is missing 'model_spec': {metadata_path}")
    return normalize_model_spec(metadata["model_spec"])


def _load_simulation_metadata(joblib_path: str | Path) -> dict:
    """加载仿真元数据文件（必须为 dict 类型）。"""
    metadata_path = _metadata_path_from_simulation_path(joblib_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Could not find simulation metadata file: {metadata_path}")
    metadata = joblib.load(metadata_path)
    if not isinstance(metadata, dict):
        raise TypeError(f"Simulation metadata must be a dict, got {type(metadata).__name__}.")
    return metadata


# =============================================================================
# 从仿真元数据中提取"真实生成参数"，用于诊断图叠加对比
# =============================================================================

def _true_behavioral_params_from_metadata(metadata: dict[str, Any]) -> dict[str, list[tuple[str, float]]] | None:
    """从仿真元数据提取真实行为参数（探索 + 选择阶段）。

    依赖 3.1 的 extract_behavioral_params 函数，将生成参数格式化为与拟合参数
    相同结构，以便在参数面板中叠加显示星号标记。
    """
    if "explore_params" not in metadata or "choice_params" not in metadata:
        return None
    return combined_script.summary_script.extract_behavioral_params(
        {"params": metadata["explore_params"]},
        {"params": metadata["choice_params"]},
    )


def _true_obs_sigma_profile_from_metadata(
    metadata: dict[str, Any],
    fixation_node: int,
    stage: str,
) -> dict[str, Any] | None:
    """从仿真元数据计算真实观测噪声曲线。

    使用与拟合结果相同的 compute_obs_sigma_profile 函数，
    以生成阶段参数为输入，得到真实的 sigma-d 关系曲线。
    """
    if "explore_params" not in metadata:
        return None
    return combined_script.obs_sigma_script.compute_obs_sigma_profile(
        payload={"params": metadata["explore_params"]},
        fixation_node=fixation_node,
        stage=stage,
        l=1.0,
    )


# =============================================================================
# 仿真数据文件发现与路径解析
# =============================================================================

def discover_simulation_joblib_paths(datasets: list[str], simulation_data_dir: str | Path) -> list[Path]:
    """在指定目录下递归搜索匹配数据集的 *_sim_clean.joblib 文件，去重后返回。"""
    root = Path(simulation_data_dir)
    paths: list[Path] = []
    for dataset in datasets:
        paths.extend(sorted(root.glob(f"**/{_normalize_dataset_name(dataset)}_sim_clean.joblib")))
    unique_paths: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)
    if not unique_paths:
        raise FileNotFoundError(
            f"Could not find any simulation joblib files under {root} for datasets={datasets!r}"
        )
    return unique_paths


def _result_prefix(dataset: str, optimizer: str) -> str:
    """生成仿真拟合结果文件名的公共前缀。

    例如 'Yaya_mask_sim_de_lbfgsb'。
    注：dataset 可能是完整路径，此处取文件名部分。
    dataset may be a full simulation joblib path; only the filename belongs in result names.
    """
    return f"{_normalize_dataset_name(Path(dataset).name)}_sim_{str(optimizer).lower()}"


# =============================================================================
# 拟合结果目录查找
# =============================================================================

def _fit_result_dir(output_dir: str | Path, model_spec: dict) -> Path:
    """根据 model_spec 构建拟合结果存放目录路径。"""
    return Path(output_dir) / model_spec_suffix(model_spec)


def _fit_result_dirs(output_dir: str | Path, model_spec: dict) -> list[Path]:
    """返回可能的拟合结果目录列表（兼容旧版双层嵌套目录结构）。

    兼容当前平铺结果目录，以及旧版可能出现的双层 spec 目录。
    """
    base_dir = _fit_result_dir(output_dir, model_spec)
    legacy_dir = base_dir / model_spec_suffix(model_spec)
    if legacy_dir == base_dir:
        return [base_dir]
    return [base_dir, legacy_dir]


def _resolve_fit_output_dir(fit_output_dir: str | Path) -> Path:
    """如果用户误将仿真数据目录传为 fit_output_dir，则自动修正为默认的 simulation_fit。

    把误传成 simulation 数据目录的 fit_output_dir 自动回正到 simulation_fit。
    """
    path = Path(fit_output_dir)
    simulation_root = SIMULATION_DIR.resolve()
    try:
        if path.resolve() == simulation_root or path.resolve().is_relative_to(simulation_root):
            return SIMULATION_FIT_DIR
    except FileNotFoundError:
        if path == SIMULATION_DIR or simulation_root in path.parents:
            return SIMULATION_FIT_DIR
    return path


def _candidate_fit_roots(fit_output_dir: str | Path) -> list[Path]:
    """返回拟合结果可能的根目录列表（优先标准 simulation_fit，再退回显式传入目录）。

    优先查仓库标准 simulation_fit，再退回用户显式传入的目录。
    """
    preferred = _normalize_fit_output_dir(fit_output_dir)
    fallback = _resolve_fit_output_dir(fit_output_dir)
    standard = Path(SIMULATION_FIT_DIR)
    roots: list[Path] = []
    for root in (preferred, fallback, standard):
        if root not in roots:
            roots.append(root)
    return roots


def _normalize_fit_output_dir(fit_output_dir: str | Path) -> Path:
    """将 fit_output_dir 规范化：若错误指向数据目录则回正。

    把错误传入 simulation 数据目录的 fit_output_dir 回正到 simulation_fit。
    """
    resolved = _resolve_fit_output_dir(fit_output_dir)
    if resolved != Path(fit_output_dir):
        return resolved
    return Path(fit_output_dir)


# =============================================================================
# 定位具体的拟合结果文件（belief / exploration_params / choice_params）
# =============================================================================

def _fit_paths(
    simulation_joblib_path: str | Path,
    optimizer: str,
    output_dir: str | Path,
    fit_model_spec: dict | None = None,
) -> tuple[Path, Path, Path]:
    """在拟合输出目录中查找三类结果文件（belief, exploration_params, choice_params）。

    优先使用仿真自身的 model_spec 查找；若传入 fit_model_spec 则使用指定的 spec。
    在多个候选根目录和双层目录中匹配，返回第一个完整命中路径。
    """
    model_spec = (
        _load_simulation_model_spec(simulation_joblib_path)
        if fit_model_spec is None
        else normalize_model_spec(fit_model_spec)
    )
    prefix = _result_prefix(simulation_joblib_path, optimizer)
    candidate_dirs: list[Path] = []
    for root in _candidate_fit_roots(output_dir):
        for result_dir in _fit_result_dirs(root, model_spec):
            if result_dir not in candidate_dirs:
                candidate_dirs.append(result_dir)
    missing_candidates: list[tuple[Path, Path, Path]] = []
    for result_dir in candidate_dirs:
        belief_path = result_dir / f"{prefix}_exploration_belief.joblib"
        exploration_path = result_dir / f"{prefix}_exploration_params.joblib"
        choice_path = result_dir / f"{prefix}_choice_params.joblib"
        if belief_path.exists() and exploration_path.exists() and choice_path.exists():
            return belief_path, exploration_path, choice_path
        missing_candidates.append((belief_path, exploration_path, choice_path))

    checked = "\n".join(
        f"  - {belief}\n    {exploration}\n    {choice}"
        for belief, exploration, choice in missing_candidates
    )
    raise FileNotFoundError(
        "Could not find simulation fit result files for this simulation dataset.\n"
        f"Checked candidate locations:\n{checked}"
    )


def _figure_dir(
    figs_dir: str | Path,
    model_spec: dict,
) -> Path:
    """根据 model_spec 构建图片输出目录路径。"""
    return Path(figs_dir) / model_spec_suffix(model_spec)


def default_max_workers(n_tasks: int) -> int:
    """根据任务数动态设定并发线程数（CPU 核心数的一半，至少为 1）。"""
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


# =============================================================================
# 加载仿真数据及拟合结果，计算全部诊断指标
# =============================================================================
# 本函数在 3.5 的 load_combined_inputs 基础上，额外从仿真元数据中提取
# 真实生成参数 (true_behavioral_params) 和真实观测噪声曲线 (true_profile)，
# 用于绘制参数面板的星号标记和观测噪声面板的真实曲线对比。

def load_simulation_combined_inputs(
    optimizer: str,
    simulation_data_path: str | Path,
    fit_output_dir: str | Path,
    fixation_node: int = 3,
    fit_model_spec: dict | None = None,
) -> dict[str, Any]:
    """为仿真数据集加载诊断所需的全部数据与指标。

    参数
    ----
    optimizer : str
        优化器名称，例如 'de_lbfgsb'。
    simulation_data_path : Path
        仿真 trial 数据的 joblib 路径。
    fit_output_dir : Path
        拟合结果的根目录。
    fixation_node : int
        当前注视节点编号，默认 3。
    fit_model_spec : dict | None
        若拟合使用的 spec 与仿真生成时的 spec 不同，可显式传入。

    返回
    ----
    dict
        包含仿真特有的 simulation_model_spec、model_spec、true_behavioral_params，
        以及来自拟合结果的 exploration_metrics、choice_metrics、behavioral_params、
        belief_metrics、obs_profiles（含 true_profile）。
    """
    data_path = Path(simulation_data_path)
    # 加载仿真元数据，获取真实生成参数
    simulation_metadata = _load_simulation_metadata(data_path)
    if "model_spec" not in simulation_metadata:
        metadata_path = _metadata_path_from_simulation_path(data_path)
        raise ValueError(f"Simulation metadata is missing 'model_spec': {metadata_path}")
    simulation_model_spec = normalize_model_spec(simulation_metadata["model_spec"])
    model_spec = (
        simulation_model_spec if fit_model_spec is None else normalize_model_spec(fit_model_spec)
    )
    # 定位拟合结果的三类文件
    belief_path, exploration_path, choice_path = _fit_paths(
        data_path,
        optimizer,
        fit_output_dir,
        fit_model_spec=model_spec,
    )
    # 加载仿真 trial 数据和拟合 payload
    df = combined_script.summary_script.load_trial_dataframe(data_path)
    belief_payload = combined_script.summary_script.load_belief_payload(belief_path)
    exploration_payload = combined_script.summary_script._load_params_payload(exploration_path, "exploration")
    choice_payload = combined_script.summary_script._load_params_payload(choice_path, "choice")

    # 计算各诊断指标（复用 3.1 / 3.3 / 3.2 的公开函数）
    exploration_metrics = combined_script.summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    choice_metrics = combined_script.summary_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    behavioral_params = combined_script.summary_script.extract_behavioral_params(exploration_payload, choice_payload)
    # 提取真实生成参数（用于参数面板叠加对比）
    true_behavioral_params = _true_behavioral_params_from_metadata(simulation_metadata)
    belief_metrics = combined_script.belief_script.compute_belief_over_time(
        combined_script.belief_script.load_belief_payload(belief_path),
        params_payload=combined_script.belief_script.load_params_payload(exploration_path),
    )
    # 计算观测噪声曲线（含真实生成曲线）
    obs_profiles = []
    for stage in combined_script.obs_sigma_script._stages_for_update_mode(model_spec["update_mode"]):
        fit_profile = combined_script.obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        true_profile = _true_obs_sigma_profile_from_metadata(
            simulation_metadata,
            fixation_node=fixation_node,
            stage=stage,
        )
        if true_profile is not None:
            fit_profile = dict(fit_profile)
            fit_profile["true_profile"] = true_profile
        obs_profiles.append(fit_profile)
    return {
        "data_path": data_path,
        "simulation_model_spec": simulation_model_spec,
        "model_spec": model_spec,
        "belief_path": belief_path,
        "exploration_path": exploration_path,
        "choice_path": choice_path,
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": behavioral_params,
        "true_behavioral_params": true_behavioral_params,
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


# =============================================================================
# 图片输出路径构建
# =============================================================================

def _output_path_for_task(
    figs_dir: str | Path,
    dataset: str,
    optimizer: str,
    simulation_model_spec: dict,
    fit_model_spec: dict,
) -> Path:
    """为给定 (仿真 spec, 拟合 spec) 组合构建 PNG 输出路径。

    文件名格式：
    <数据集>__sim-<仿真spec>__fit-<拟合spec>__<优化器>_combined_diagnostics.png
    当仿真 spec 与拟合 spec 相同时，省略 fit 后缀。
    """
    sim_suffix = model_spec_suffix(simulation_model_spec)
    fit_suffix = model_spec_suffix(fit_model_spec)
    spec_part = f"sim-{sim_suffix}" if sim_suffix == fit_suffix else f"sim-{sim_suffix}__fit-{fit_suffix}"
    return _figure_dir(figs_dir, fit_model_spec) / (
        f"{dataset}__{spec_part}__{str(optimizer).lower()}_combined_diagnostics.png"
    )


# =============================================================================
# 单个仿真诊断图任务的执行
# =============================================================================

def run_single_simulation_combined_task(
    optimizer: str,
    simulation_data_path: str | Path,
    fit_output_dir: str | Path,
    fixation_node: int,
    title: str,
    trim_largest: int,
    output_path: str | Path,
    fit_model_spec: dict | None = None,
) -> Path:
    """执行单个仿真综合诊断图任务：加载 -> 绘图 -> 保存。

    通过 load_simulation_combined_inputs 获取含真实值的诊断数据，
    再交由 3.5 的 plot_combined_diagnostics 统一绘制。
    """
    diagnostics = load_simulation_combined_inputs(
        optimizer,
        simulation_data_path,
        fit_output_dir,
        fixation_node=fixation_node,
        fit_model_spec=fit_model_spec,
    )
    return combined_script.plot_combined_diagnostics(
        diagnostics,
        output_path,
        title,
        trim_largest=trim_largest,
    )


# =============================================================================
# 任务展开：将所有 (数据集 x simulation_spec x fit_spec) 组合生成任务列表
# =============================================================================

def expand_tasks(
    datasets: list[str],
    optimizer: str,
    simulation_data_dir: str | Path,
    fit_output_dir: str | Path,
    fixation_node: int,
    title: str,
    trim_largest: int,
    simulation_update_modes: list[str],
    simulation_normalizations: list[str],
    sigma_prior_modes: list[str],
    sigma_prior_value: float | None,
    figs_dir: str | Path = SIMULATION_FIGS_DIR,
) -> list[SimulationCombinedTask]:
    """根据仿真数据文件和 fit_spec 变体展开全部任务。

    匹配规则：
    1. 搜索 simulation_data_dir 下匹配数据集的 *_sim_clean.joblib 文件。
    2. 按 simulation_update_modes / simulation_normalizations 过滤。
    3. 对每个匹配的仿真数据文件，按 sigma_prior_mode 展开拟合 spec 变体。
    """
    tasks: list[SimulationCombinedTask] = []
    for data_path in discover_simulation_joblib_paths(datasets, simulation_data_dir):
        model_spec = _load_simulation_model_spec(data_path)
        # 仿真 spec 必须与请求的过滤条件匹配
        if model_spec["update_mode"] not in simulation_update_modes:
            continue
        if model_spec["normalization"] not in simulation_normalizations:
            continue
        sim_biases = "none" if not model_spec["enabled_biases"] else ",".join(model_spec["enabled_biases"])
        # 对每个仿真文件，按拟合 sigma_prior 模式展开
        for fit_spec in [
            fit_spec
            for sigma_mode in sigma_prior_modes
            for fit_spec in expand_sigma_prior_model_specs(
                model_spec,
                sigma_prior_mode=sigma_mode,
                sigma_prior_value=sigma_prior_value,
            )
        ]:
            fit_biases = "none" if not fit_spec["enabled_biases"] else ",".join(fit_spec["enabled_biases"])
            tasks.append(
                SimulationCombinedTask(
                    dataset=_normalize_dataset_name(data_path.stem),
                    optimizer=optimizer,
                    simulation_data_path=Path(data_path),
                    fit_output_dir=Path(fit_output_dir),
                    simulation_update_mode=model_spec["update_mode"],
                    simulation_normalization=model_spec["normalization"],
                    simulation_biases=sim_biases,
                    sigma_prior_mode=str(fit_spec["sigma_prior_mode"]),
                    sigma_prior_value=float(fit_spec["sigma_prior_value"]),
                    fit_update_mode=fit_spec["update_mode"],
                    fit_normalization=fit_spec["normalization"],
                    fit_biases=fit_biases,
                    fit_model_spec=fit_spec,
                    fixation_node=int(fixation_node),
                    title=title,
                    trim_largest=int(trim_largest),
                    output_path=_output_path_for_task(
                        figs_dir,
                        _normalize_dataset_name(data_path.stem),
                        optimizer,
                        model_spec,
                        fit_spec,
                    ),
                )
            )
    if not tasks:
        raise FileNotFoundError(
            "No simulation joblib files matched the requested update_mode/normalization filters."
        )
    return tasks


def task_output_exists(task: SimulationCombinedTask) -> bool:
    """检查任务输出文件是否已存在。"""
    return task.output_path.exists()


def run_task(task: SimulationCombinedTask) -> TaskResult:
    """执行单个 SimulationCombinedTask 并返回 TaskResult。

    包含计时和任务状态打印，便于并行模式下追踪进度。
    """
    start = time.perf_counter()
    _print_task_start(
        "plot-sim-combined",
        dataset=task.dataset,
        data_path=task.simulation_data_path,
        sim_update=task.simulation_update_mode,
        sim_norm=task.simulation_normalization,
        sim_biases=task.simulation_biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fit_update=task.fit_update_mode,
        fit_norm=task.fit_normalization,
        fit_biases=task.fit_biases,
        output=task.output_path,
    )
    run_single_simulation_combined_task(
        optimizer=task.optimizer,
        simulation_data_path=task.simulation_data_path,
        fit_output_dir=task.fit_output_dir,
        fixation_node=task.fixation_node,
        title=task.title,
        trim_largest=task.trim_largest,
        output_path=task.output_path,
        fit_model_spec=task.fit_model_spec,
    )
    return TaskResult(
        dataset=task.dataset,
        simulation_update_mode=task.simulation_update_mode,
        simulation_normalization=task.simulation_normalization,
        fit_update_mode=task.fit_update_mode,
        fit_normalization=task.fit_normalization,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    """将所有仿真诊断图任务结果写入 CSV 汇总文件。"""
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "simulation_update_mode",
                "simulation_normalization",
                "fit_update_mode",
                "fit_normalization",
                "sigma_prior_mode",
                "sigma_prior_value",
                "status",
                "elapsed_seconds",
                "output_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "dataset": result.dataset,
                    "simulation_update_mode": result.simulation_update_mode,
                    "simulation_normalization": result.simulation_normalization,
                    "fit_update_mode": result.fit_update_mode,
                    "fit_normalization": result.fit_normalization,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "status": result.status,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "output_path": str(result.output_path),
                }
            )
    return path


def run_grid(
    tasks: list[SimulationCombinedTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    """批量调度仿真诊断图任务。

    支持 --skip-existing 跳过已存在的 PNG，--dry-run 仅预览输出路径。
    使用 ProcessPoolExecutor 进行多进程并行。
    """
    results: list[TaskResult] = []
    runnable: list[SimulationCombinedTask] = []
    for task in tasks:
        # 已存在则跳过
        if skip_existing and task_output_exists(task):
            results.append(
                TaskResult(
                    task.dataset,
                    task.simulation_update_mode,
                    task.simulation_normalization,
                    task.fit_update_mode,
                    task.fit_normalization,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "skipped",
                )
            )
            continue
        # dry_run: 仅打印路径
        if dry_run:
            print(task.output_path)
            results.append(
                TaskResult(
                    task.dataset,
                    task.simulation_update_mode,
                    task.simulation_normalization,
                    task.fit_update_mode,
                    task.fit_normalization,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "dry_run",
                )
            )
            continue
        runnable.append(task)
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        # 多进程并行调度
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())
    # 排序后写入 CSV 汇总
    results.sort(
        key=lambda item: (
            item.dataset,
            item.simulation_update_mode,
            item.simulation_normalization,
            item.fit_update_mode,
            item.fit_normalization,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    write_summary(results, summary_path)
    return 0


# =============================================================================
# 命令行入口
# =============================================================================

def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。

    与 3.5 不同，本脚本只需要指定数据集前缀，仿真的 update_mode / normalization
    会从仿真数据的 metadata 中自动读取。拟合端的 spec 变体通过 --sigma-prior-mode
    和 --sigma-prior 控制展开。
    只需要指定数据集前缀，simulation spec 会从 metadata 中自动读取。
    """
    parser = argparse.ArgumentParser(description="Plot combined diagnostics for simulated data fits.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--simulation-update-modes",
        "--update-modes",
        "--update-mode",
        dest="simulation_update_modes",
        type=str,
        default="single,init_sigma,separate",
    )
    parser.add_argument(
        "--simulation-normalizations",
        "--normalizations",
        "--normalization",
        dest="simulation_normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
    )
    parser.add_argument("--fit-output-dir", type=Path, default=SIMULATION_FIT_DIR)
    parser.add_argument("--figs-dir", type=Path, default=SIMULATION_FIGS_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument("--fixation-node", type=int, default=3)
    parser.add_argument("--title", type=str, default="Simulation Combined Diagnostics")
    parser.add_argument("--trim-largest", type=int, default=9)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="learn",
        help="Comma-separated fit sigma_prior modes to plot: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=10,
        help="Fixed fit sigma_prior value used when sigma_prior_mode includes fixed.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    """主入口：解析参数 -> 展开任务 -> 执行（单任务或批量并行）。"""
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        simulation_update_modes = parse_choice_list(
            args.simulation_update_modes,
            ("single", "init_sigma", "separate"),
            "simulation update mode",
        )
        simulation_normalizations = parse_choice_list(
            args.simulation_normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "simulation normalization",
        )
        sigma_prior_modes = parse_choice_list(
            args.sigma_prior_mode,
            ("learn", "fixed", "both"),
            "sigma_prior_mode",
        )
        if args.sigma_prior is None and any(mode in {"fixed", "both"} for mode in sigma_prior_modes):
            parser.error("--sigma-prior is required when sigma_prior_mode includes fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))

    # 将拟合输出目录规范化（防止误传仿真数据目录）
    fit_output_dir = _normalize_fit_output_dir(args.fit_output_dir)

    tasks = expand_tasks(
        datasets=datasets,
        optimizer=args.optimizer,
        simulation_data_dir=args.simulation_data_dir,
        fit_output_dir=fit_output_dir,
        fixation_node=args.fixation_node,
        title=args.title,
        trim_largest=args.trim_largest,
        simulation_update_modes=simulation_update_modes,
        simulation_normalizations=simulation_normalizations,
        sigma_prior_modes=sigma_prior_modes,
        sigma_prior_value=args.sigma_prior,
        figs_dir=args.figs_dir,
    )
    n_tasks = len(tasks)
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    # 单任务模式：直接执行并保存
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_simulation_combined_task(
            optimizer=task.optimizer,
            simulation_data_path=task.simulation_data_path,
            fit_output_dir=task.fit_output_dir,
            fixation_node=task.fixation_node,
            title=task.title,
            trim_largest=task.trim_largest,
            output_path=output_path,
            fit_model_spec=task.fit_model_spec,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    # 批量模式：通过 run_grid 多进程并行
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=args.summary_path or args.figs_dir / "simulation_combined_parallel_summary.csv",
    )


if __name__ == "__main__":
    raise SystemExit(main())
