---
name: kernelscope-publish
description: Authenticate with KernelScope once (browser one-click or account login, zero manual API token setup) and ingest server archive directories in zero-copy parallel mode or upload single/multi-rank profiling captures (.csv/.xlsx/.json) for any model.
metadata:
  version: "0.2.6"
---

# KernelScope 极速入库与远程上传 Skill

用于将任意模型的 Profiling 采集数据发布到 KernelScope 工作台（默认稳定版 `http://100.105.32.131:8088`），支持**服务器只读归档目录免上传零拷贝并行导入**、**本地多 Rank 目录 4 路并发上传自动成组**与**单文件上传**。 上传客户端随后读取已授权采集的编译输入，在本地生成正式报告和指纹清单，由服务端验证后关联至记录。

## 输入数据要求

- **最推荐**：直接指定采集产出的 `*_ascend_pt` 目录（或包含多卡 `*_ascend_pt` 的上层目录），自动识别 DP/PP/TP/EP/CP 拓扑、跨卡对齐稳态周期并自动成组。
- **单文件最小输入**：只有单个 `kernel_details.csv`（或 `.xlsx`/规范化 `.json`）+ 基础元信息（`--model`、`--version`、`--phase P|D`、`--hardware`、`--rank`）同样可完成单卡入库与逐算子报告编译；若采集时开启了 Shape 记录与 `PipeUtilization` 硬件计数器则自动解锁 Roofline 与 MFU/MBU 核算。

## 认证机制（免手动配 Token）

脚本 `scripts/publish.mjs` 会自动将登录凭证缓存在本机 `~/.kernelscope/auth.json`：
- **首次使用（浏览器一键授权）**：运行 `node scripts/publish.mjs login` 生成授权链接并在浏览器点击确认即可永久免登。
- **纯终端环境**：支持 `node scripts/publish.mjs login --account <工号> --password <密码>`。

## 常用命令（模型无关通用接口）

1. **检查登录状态**：
   ```bash
   node scripts/publish.mjs whoami
   ```

2. **服务器归档目录扫描与零拷贝极速并行导入（推荐，免 HTTP 传大文件）**：
   当采集目录已位于服务器受控归档根目录（默认 `D:/workplace/profiling`）下时：
   ```bash
   # 预览发现的 Rank、文件大小、SQLite 状态与自动推断的并行拓扑（DP/PP/TP/PCP/DCP/CP/EP/SP）
   node scripts/publish.mjs scan-dir --dir "Qwen3.8-Next/20261130_坚福分支纯P_A3"

   # 服务端 4 路常驻工作线程并行流式解析 + 跨 Rank 稳态周期对齐 + 自动成组
   node scripts/publish.mjs ingest-dir \
     --dir "Qwen3.8-Next/20261130_坚福分支纯P_A3" \
     --model qwen38-next \
     --version "20261130 · 纯P 128K" \
     --phase P
   ```
   （若目录包含全量 16+ 卡但仅需每级 PP 取 1 个代表 Rank，可附加 `--dedupe-pp`。）
   - **PP=1 多卡（DP×TP×EP，不开 PP）**：导入后必须确认 `capture.json` 不含 `ranks`、`report-groups.json` 已绑定多卡；否则 Prefill/Decode 视图会把多张 DP/TP 卡误拼成多级串行流水线。

3. **远端客户机多 Rank 目录并行上传自动成组**：
   当采集文件在远端开发机而非工作台服务器本机时：
   ```bash
   node scripts/publish.mjs upload-batch \
     --dir /path/to/multi_rank_folder \
     --model my-new-model \
     --version "1130 · 多卡验证" \
     --phase P \
     --hardware A3
   ```

4. **上传单次 Profiling 或热点工作簿**：
   ```bash
   node scripts/publish.mjs upload \
     --file /path/to/kernel_details.csv \
     --model my-new-model \
     --kind capture \
     --phase D \
     --version "1130 · 单卡验证" \
     --hardware A3 \
     --rank 0
   ```


## 离线复算

    node scripts/report.mjs compile --source capture.json --model qwen38-next --hardware A5 --phase D --out result
    node scripts/report.mjs check --input result/compiler-input.json --out result

离线编译器、CSS、交互脚本和注册表随当前技能分发。历史 run 可使用已授权的 compiler-input JSON 重放。未知设备算子触发退出码 42，重跑时用 --patch 指定根据原始证据审阅的 rule-patch.json。upload、upload-batch 和 ingest-dir 发现未知算子时会打印已创建的 run ID 和补丁目录。复核后运行 node scripts/publish.mjs attach --run RUN_ID --patch rule-patch.json，登记增量并对同一份采集重新编译和上传。
