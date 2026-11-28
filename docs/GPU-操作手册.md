# S2G-RAG 复现操作手册｜GPU 执行与交付

**执行人**：负责 Linux GPU 服务器的同学。**接收人**：负责 Windows 项目仓库与复算的同学。
**任务完成条件**：回传 1 个试跑包、12 个正式结果包、跨组汇总表、校验清单和实验说明；接收人能够在 CPU 上重算所有分数。32 题只验证执行链路，全量评测另起运行编号。

本次用作者公开的 HotpotQA 重训 LoRA 完成推理复现，覆盖论文表 1 的六组主方法和三组代表基线、表 2 的三组消融。论文中的其他历史基线、重新蒸馏训练、GPT 强推理器和附录参数扫描不计入本轮验收。[论文表 1、2](https://aclanthology.org/2026.acl-long.1185.pdf) · [作者实现与权重说明](https://github.com/nianaaa/S2G-RAG)

## 1. 开机前拿齐材料

| 材料 | 执行人需要做什么 |
|---|---|
| 项目代码 | 使用本手册的版本 `v0.3.0-full`。仓库名中的 smoke 是仓库名称的一部分。 |
| 约 3.83 GiB 的 HotpotQA 资源 | 向负责人取得 `hotpot-portable/`，确认里面有 `bm25.json`、`bm25_search/`、`validation-00000-of-00001.parquet`，原样上传持久盘。后两套数据由正式脚本按需下载建库。 |
| 模型访问 | 执行账号需要能读取两个受限的 Meta 模型。8B 用于选句和回答，3B 加载作者 LoRA 用于判定充分性及缺口。E5 是独立的检索编码器。[模型授权及下载教程](llama-models.md) |
| 机器与费用 | 核对 Python 3.11、JDK 21、Git、CUDA 驱动、持久盘和约定的租机额度。论文给出的参考硬件是 2 × 48 GB；一张大显存卡能否承担全量，要看实测。尤其检查**主机内存**：HotpotQA 的 523 万个 768 维 float32 向量约 15 GiB，构建时还会同时出现中间数组、语料和 FAISS 索引。为全量 E5 优先安排约 128 GiB 或更大的主机内存，并根据实际盘余量给缓存及逐轮日志留空间。 |

## 2. 在持久盘建立环境

以下命令使用 Linux Bash，在同一个终端运行。把示例中的 `/data/hotpot-portable` 替换为资源目录的绝对路径。项目目录也应放在实例关机后能保留的磁盘上。

```bash
git clone --branch v0.3.0-full https://github.com/FuOrbit/S2G-lab-v0.1.0-smoke.git
cd S2G-lab-v0.1.0-smoke
git describe --tags --exact-match
git rev-parse HEAD
cp env.example .env
# 如需更换模型、缓存和索引的存储盘，在此编辑 .env。
source .env
nvidia-smi
python3.11 --version
java -version
free -h
df -h .
bash scripts/setup.sh
.venv/bin/hf auth login
.venv/bin/python scripts/prepare.py --task hotpotqa_bm25_smoke --portable /data/hotpot-portable
```

**验收**：安装脚本能在 GPU 上创建张量并导入 Lucene；准备脚本输出 `Resources ready`。它校验开发集和索引、执行控制查询、解析两个固定版本的模型路径，并写入 `$S2G_DATA/resources.json`。后续各步骤都使用 `.venv/bin/python`。重新登录终端后先进入项目根目录并运行 `source .env`。

## 3. 第一次交付：跑 32 题，确认两端复算

```bash
.venv/bin/python scripts/run.py --task hotpotqa_bm25_smoke --run-id smoke-001
.venv/bin/python scripts/pack.py --run runs/smoke-001
(cd dist && sha256sum smoke-001.zip > smoke-001.sha256)
```

把 `dist/smoke-001.zip` 和 `dist/smoke-001.sha256` 发给负责人。附 GPU 型号、每小时价格、准备耗时、32 题推理耗时及一条多轮题的 ID。检查该题的缺口、后续查询、证据和最终答案。包内 `metrics.json` 的 full.count 应为 32。负责人用第 6 节命令复算后，按双方约定的预算启动全量。试跑分数不设达标阈值。

## 4. 第二次交付：跑完整的 12 组实验

| 正式任务 | 数据集 | 配置数 | 每组的完整题数 |
|---|---|---:|---|
| S2G-RAG，分别用 BM25 与 E5 | HotpotQA、TriviaQA、2WikiMultiHopQA | 6 | 依次为 7,405、7,993、12,576 |
| 单轮 Standard RAG，用 E5 | 同上 | 3 | 同上 |
| 去除 SFT、去除 Judge、去除 Extractor，用 BM25 | HotpotQA | 3 | 每组 7,405 |

正式工作量共 **106,137 题次**。不同方法会回答同一问题，完整的 HotpotQA/BM25 结果同时作为消融参照。每组都保存完整开发集及按输入顺序取前 1,000 题的成绩。

在项目根目录执行以下整段。长作业可在已有 tmux 会话中运行。

```bash
set -o pipefail
mkdir -p runs
bash scripts/full_suite.sh 2>&1 | tee -a runs/full-suite.log
```

脚本按 HotpotQA → TriviaQA → 2WikiMultiHopQA 执行，每组完成就生成独立 ZIP。后两套数据首次运行时下载开发集并建立共享语料与 Lucene 索引；同一数据集的 BM25 和 E5 均以这份语料为候选集合。E5 首次运行会生成向量与稠密索引，后续同一语料、同一模型版本复用缓存。首次 E5 的分片时间含编码和建库，核账时应注明。

**每种方法实际做了什么**

- 完整 S2G 使用同一 8B 回答器和 3B+LoRA 判断器。每轮最多取 6 篇，跨轮按标题去重；用 1 个缺口构造查询，最多检索 4 次。满预算后可以在第 5 条轨迹记录作答。
- Standard RAG 用原问题做 1 次 E5 检索，将原始 top-6 文本交给相同回答器。该模式跳过判断器推理和选句。
- without_sft 在相同判断提示和输出格式下禁用 LoRA。without_extractor 保留判断器并将原始文档写入上下文。without_judge 采用本项目的近似实现：跳过判断器，以原问题继续检索，跨轮去重，保留选句，用满 4 轮后回答。总结中单独标明这一近似约定。

**中断后怎么继续**：重跑上述命令，保持 Git 提交、数据目录和运行编号一致。程序检查每个已完成分片的题目与终止轮，重算未完成分片。可从 `runs/full-suite.log` 定位任务，再查看 `runs/full-任务名/worker.log`。遇到模型 403 查账号授权；遇到 OOM 先区分 GPU 显存和主机内存，记下任务与分片；遇到首次 E5 缓存写入中断且恢复时报告文件损坏，将日志指明的损坏缓存目录改名留存，再重建。修改批大小、语料或方法时需与负责人同步新配置、提交号及运行编号。

单独重试某一组的例子如下。任务名来自 `configs/experiments.json` 三列按下划线拼接。后两套数据需先用 `scripts/prepare_full.py --dataset triviaqa` 或 `--dataset 2wikimultihopqa` 准备。

```bash
.venv/bin/python scripts/run.py --task hotpotqa_bm25_without_sft --run-id full-hotpotqa_bm25_without_sft
.venv/bin/python scripts/pack.py --run runs/full-hotpotqa_bm25_without_sft
# 全部 12 组打包后，可单独重建汇总
.venv/bin/python scripts/summarize_full.py
```

## 5. 同学最终必须交回什么

| 交付物 | 数量与位置 | 接收标准 |
|---|---|---|
| 试跑包与摘要 | `dist/smoke-001.zip`、`dist/smoke-001.sha256` | 32 个预期 ID 全部到达终止轮，两端 EM/F1 一致。 |
| 正式实验原始结果 | `dist/full-*.zip`，**12 个** | 每包包含版本与输入清单、运行配置、环境、逐轮预测、最终答案、指标、分片耗时、日志和校验和。收到任何一包即可独立评分。 |
| 总表与文件校验清单 | `dist/results.csv`、`dist/SHA256SUMS` | 总表 12 行数据，含每组题数、论文值、实测 EM/F1、差值（百分点）、前 1,000 题分数及耗时。12 个 ZIP 的 SHA-256 全部通过。 |
| 全程记录 | `runs/full-suite.log` 和由执行人填写的 `delivery-notes.md` | 记录机器规格、计费方式、实际开关机时间、总费用、失败及重试、实现偏差。实验室免费机器写明免费或无法计价。 |
| 复现结论 | 写入同一份 `delivery-notes.md` | 给出三套数据上 S2G/E5 相对 Standard RAG 的增益，列出三项消融相对完整系统的变化；引用一个成功题和一个失败题的 ID、运行编号与关键轨迹。 |

**交付说明填写模板**（方括号用实测值替换）：

```text
运行版本、提交号、执行日期：
GPU 型号/数量/显存、主机内存、驱动：
完整组数：[ ]/12；有效正式题次：[ ]/106137；试跑题数：[ ]/32
准备及建库时间：          首次 E5 建库情况：
总租机时长、单价、存储费、实际总费用：
三组 E5 对照增益（按数据集，分别给 ΔEM/ΔF1）：
HotpotQA 三组消融变化（变体减去完整系统）：
与论文差距最大的任务、差值、已核实原因或待验证解释：
成功题/失败题（各附 run、ID、轮次、观察）：
中断重试、配置偏差和未完成项：
```

以机器账单核对费用。总表的分片时间包括模型加载，无法反映等待、下载、失败重跑或停机后的存储费。遇到资源或预算限制时，及时交回已完成包，注明剩余任务及中断分片。

## 6. 交付前自检，接收后复算

服务器端：
```bash
(cd dist && sha256sum -c SHA256SUMS && sha256sum -c smoke-001.sha256)
ls -1 dist/full-*.zip | wc -l    # 应为 12
```

Windows 接收人使用同一版本，将 ZIP 放进 `dist`，在干净的接收目录逐包解压。PowerShell 示例：

```powershell
$ErrorActionPreference = 'Stop'
$archives = @(Get-ChildItem .\dist\full-*.zip)
if ($archives.Count -ne 12) { throw '正式包数量不等于 12' }
$checks = @(Get-Content .\dist\SHA256SUMS) + @(Get-Content .\dist\smoke-001.sha256)
foreach ($line in $checks) {
    $expected, $name = $line.Trim() -split '\s+', 2
    if ((Get-FileHash (Join-Path dist $name)).Hash -ne $expected) { throw "ZIP 校验失败 $name" }
}
foreach ($zip in @((Get-Item .\dist\smoke-001.zip)) + $archives) {
    Expand-Archive -LiteralPath $zip.FullName -DestinationPath .\runs
    python scripts/verify.py --run (Join-Path runs $zip.BaseName)
    if ($LASTEXITCODE -ne 0) { throw "复算失败 $($zip.Name)" }
}
```

每包内部校验、ID 覆盖、终止记录和评分都通过后，把复算值与总表逐行核对。分数低于论文仍是有效实验结果；记录差值并用轨迹分析原因。论文对照与本次实测要分别保留。
