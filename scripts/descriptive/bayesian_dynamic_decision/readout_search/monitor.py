#!/usr/bin/env python
"""Record training progress; queue attention requests to the existing Codex thread."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def tail(path, size=12000):
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode("utf-8", errors="replace")


def snapshot(root):
    launch = read_json(root / "launch.json")
    command = Path(f"/proc/{launch.get('pid', 0)}/cmdline")
    try:
        alive = b"readout_search/run.py" in command.read_bytes()
    except FileNotFoundError:
        alive = False
    selection = read_json(root / "selection.json")
    complete = (root / "completed.json").exists()
    stage = "complete" if complete else "replication/evaluation" if "finalists" in selection else "cross" if selection else "screen"
    progress, errors, modified = {}, [], []
    logs = [root / "pipeline.log", *sorted((root / "logs").glob("*.log"))]
    for path in logs:
        content = tail(path)
        matches = re.findall(r"epoch=(\d+) best_validation=([\d.eE+-]+)", content)
        if matches:
            epoch, score = matches[-1]
            progress[path.stem] = {"epoch": int(epoch), "best_validation": float(score)}
        if "Traceback (most recent call last)" in content:
            errors.append(str(path))
        if path.exists():
            modified.append(path.stat().st_mtime)
    outputs = list((root / "candidates").glob("*/data/*/*_seed-*.joblib"))
    recent_simulations = list((root / "simulations").rglob("fixation_count_pmf.json"))
    modified.extend(path.stat().st_mtime for path in outputs + recent_simulations)
    idle_minutes = (time.time() - max(modified)) / 60 if modified else None
    alerts = []
    if not complete:
        if not alive:
            alerts.append("pipeline process is absent")
        if idle_minutes is not None and idle_minutes >= 30:
            alerts.append("no recorded progress for at least 30 minutes")
        alerts.extend(f"traceback in {path}" for path in errors)
    return {"checked_utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
            "pipeline_pid": launch.get("pid"), "pipeline_alive": alive,
            "completed_fits": len(outputs), "completed_simulation_runs": len(recent_simulations),
            "idle_minutes": idle_minutes, "progress": progress, "alerts": alerts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--thread-id", required=True)
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--timer-unit", default="uncertainty-readout-monitor")
    parser.add_argument("--no-queue", action="store_true", help="Record a snapshot without sending a message.")
    args = parser.parse_args(argv)
    root = args.result_dir.resolve()
    destination = root / "monitoring"
    destination.mkdir(exist_ok=True)
    previous = read_json(destination / "latest.json")
    current = snapshot(root)
    # Notify on transitions and problems; routine 30-minute checks stay in the log.
    attention = (bool(current["alerts"]) or current["stage"] == "complete"
                 or bool(previous) and previous["stage"] != current["stage"])
    key = json.dumps([current["stage"], current["alerts"]], ensure_ascii=False)
    notified_key = previous.get("notified_key")
    if not attention:
        notified_key = None
    if attention and key != notified_key and not args.no_queue:
        message = (
            "[自动实验监控，每30分钟检查] 用户已授权监控本轮readout搜索。"
            f"结果目录：{root}。监控快照：{destination / 'latest.json'}。"
            f"检测到：stage={current['stage']}，已完成拟合{current['completed_fits']}，"
            f"已完成模拟{current['completed_simulation_runs']}；异常={current['alerts']}。"
            "请读取最新日志核实，简短汇报需要关注的进展、异常或最终结果。"
            "最终报告同时核对参数量、information_criteria CSV、各决策准确率和模拟分布；"
            "AIC/BIC为非MLE checkpoint的描述性参考，不能当作严格模型证据。"
            "仅监控当前流程，不改变模型、loss或选模标准，不启动重复拟合。"
            f"全部完成后停止systemd用户定时器 {args.timer_unit}.timer。"
        )
        result = subprocess.run([args.codex, "queue", "--thread", args.thread_id,
                                 "--message", message], capture_output=True, text=True, timeout=45)
        current["queue_returncode"] = result.returncode
        current["queue_response"] = (result.stdout + result.stderr)[-2000:]
        if result.returncode == 0:
            notified_key = key
    current["notified_key"] = notified_key
    temporary = destination / f".latest.{os.getpid()}.json"
    temporary.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(destination / "latest.json")
    with (destination / "history.jsonl").open("a") as stream:
        stream.write(json.dumps(current, ensure_ascii=False) + "\n")
    if current["stage"] == "complete" and notified_key == key and not args.no_queue:
        subprocess.run(["systemctl", "--user", "stop", f"{args.timer_unit}.timer"], check=True)
    print(json.dumps({key: current[key] for key in ("checked_utc", "stage", "pipeline_alive",
                                                  "completed_fits", "completed_simulation_runs", "alerts")}))


if __name__ == "__main__":
    main()
