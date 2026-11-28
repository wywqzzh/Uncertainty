# 配置入口

本轮固定协议由独立 `gaussian_decision.config.configuration` 生成；每次运行的完整配置
保存到其结果目录的 `config.json`，不从旧工程继承配置或checkpoint。

CLI只暴露被试、mask/No mask、四种choice、epoch、积分精度、设备、输入和输出目录。
其余机制和loss在本轮固定，不设置未使用的历史兼容分支。

正式调度：seed1234、500epoch、batch128/条件、每5epoch验证、三进程上限、
积分256点（已经独立精度审查），TEST关闭。初始化及完整公式见docs。
