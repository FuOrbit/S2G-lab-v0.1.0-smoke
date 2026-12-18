# S2G-RAG 实验交接

## 双 RTX 4090 置信度实验

**同学请先读 [4090 置信度实验操作手册](docs/4090置信度实验操作手册.md)**。从原目录加载环境，使用独立 Git worktree。仅需本分支及原实验资源，不依赖六面目录。先 smoke，再 full，最后 pack。三套开发集各固定 1000 题，BM25 和 E5 各跑 E0、E1、E2、E3，共 24000 条正式轨迹。真实 GPU 结果以运行归档为准。

[实验设计和参考结果](docs/置信度实验设计与原理.md) · [交付和本地复核](docs/实验结果交付清单.md)

## 历史版本

**GPU 执行人从[完整操作手册](docs/GPU-操作手册.md)开始。** 版本 `v0.3.0-full` 包含 32 题试跑、12 组全量实验和最终交付规范。下文保留 `v0.2.0-portable` 的试跑说明。

你维护 Windows 上的 Git 仓库，同学在 Linux GPU 服务器运行。本地索引交接版标签为 `v0.2.0-portable`，任务名为 `hotpotqa_bm25_smoke`。交付目标是用 HotpotQA 开发集的前 32 道题生成真实轨迹，并在 Windows 上独立复算 EM、F1。

**验证状态**　Windows 端可用 Python 3.11 标准库运行评分、结果验证和测试。Linux 端的模型加载及 GPU 推理需要在同学的机器上验收。当前版本以发布的 HotpotQA 重训 LoRA 做推理。正式 12 组实验列在 `configs/experiments.json`，全量执行入口见上方完整操作手册。

## 1. 项目负责人发布仓库

**复用本地 HotpotQA 索引**　使用带有 `scripts/prepare.py --portable` 的版本，将 `runtime/hotpot-portable` 下的 `bm25.json`、`bm25_search` 和 `validation-00000-of-00001.parquet` 一起复制到 Linux 持久盘。模型登录完成后，将第 2 节的 prepare 命令替换为 `.venv/bin/python scripts/prepare.py --task hotpotqa_bm25_smoke --portable /实际路径/hotpot-portable`。该目录需保留到实验结束。索引与文档库均按校验清单验收。模型获取方法见[两个 Llama 模型的安装教程](docs/llama-models.md)。

在 GitHub 创建空的私有仓库，向同学的 GitHub 账号发送协作邀请。项目根目录使用以下 PowerShell 命令，替换示例地址。

```powershell
git remote add origin https://github.com/YOUR_ACCOUNT/s2g-rag-repro.git
git push -u origin main
git push origin v0.2.0-portable
git rev-parse "v0.2.0-portable^{commit}"
```

发送给同学的交接信息包括仓库地址、标签、上述提交号、任务名、结果接收位置及约定的租机上限。修改配置或代码后提交新版本并使用新标签。

## 2. 同学在 Linux 上准备

选择带 CUDA 的 Linux 实例。论文参考硬件为 2 × 48 GB；单卡可先用 48 GB 或 80 GB 试跑。需要 Python 3.11（含 venv）、Git、JDK 21、可用的 NVIDIA 驱动，以及已获两个 Meta 基座访问权限的 Hugging Face 账号。建库期间程序会把 BEIR HotpotQA 语料读入系统内存。开机前核对系统内存和持久盘，使用 `free -h`、`df -h .`、`nvidia-smi`、`java -version` 检查机器。建议将项目和数据均放在持久盘上。

```bash
git clone --branch v0.2.0-portable https://github.com/YOUR_ACCOUNT/s2g-rag-repro.git
cd s2g-rag-repro
git rev-parse HEAD
cp env.example .env
# 根据磁盘挂载点编辑 .env，然后执行
source .env
bash scripts/setup.sh
.venv/bin/hf auth login
.venv/bin/python scripts/prepare.py --task hotpotqa_bm25_smoke
```

`setup.sh` 默认安装 PyTorch 2.6 的 CUDA 12.4 轮子，在 `$S2G_DATA/upstream` 获取 `upstream.lock` 固定的作者提交。需要另一种 CUDA 构建时，在安装前设置兼容的 `TORCH_INDEX_URL` 并记录变更。安装完成后脚本会检查 CUDA 张量运算和 Lucene 导入。重新登录终端后先回到项目根目录并执行 `source .env`。

`prepare.py` 下载固定 revision 的两个基座，核验作者适配器，冻结 HotpotQA distractor validation 的版本并导出 CSV。BM25 使用作者代码指定的 **BEIR HotpotQA 全语料**；32 只限制问题数。脚本使用 Pyserini 的 Lucene 模块建索引，并执行真实检索检查。首次准备耗时、语料摘要、问题清单摘要和权重路径保存在 `$S2G_DATA/resources.json`。完成的索引可复用；失败尝试的目录独立保留，换机器时请重建或挂载到相同绝对路径。

## 3. 同学运行与回传

```bash
source .env
.venv/bin/python scripts/run.py --task hotpotqa_bm25_smoke --run-id smoke-001
.venv/bin/python scripts/evaluate.py --run runs/smoke-001
.venv/bin/python scripts/pack.py --run runs/smoke-001
```

运行中可在另一终端查看 `tail -f runs/smoke-001/worker.log`。同一命令可续跑，已验证完成的 16 题分片会跳过，未完成分片重新计算。每片会重新加载模型与语料，因此日志记录的分片时间含加载开销。交回 **`dist/smoke-001.zip`、打包命令打印的 SHA-256、实际建库和运行时间、实例规格与费用**。网盘或双方约定的文件传输渠道均可。退出实例前确认持久盘上的结果可取回。

## 4. 项目负责人在 Windows 验收

在与服务器相同标签的项目目录执行。将收到的 ZIP 放入 `dist`，已存在同名结果时使用新的接收目录。

```powershell
Get-FileHash .\dist\smoke-001.zip -Algorithm SHA256
Expand-Archive .\dist\smoke-001.zip -DestinationPath .\runs
python scripts/verify.py --run runs/smoke-001
python -m unittest discover -s tests -v
```

核对 ZIP 哈希和对方给出的值，核对 `manifest.json` 的 project_commit 与标签提交号。`verify.py` 检查包内哈希，按预期 ID 检查轨迹连续性和终止行，并从答案和标准答案重算 EM/F1。每个终止行都要通过作者 EM 标志的一致性校验。满 4 次检索后可能在第 5 行作答。每题空预测计入分母。结果表同时报告全量和按输入顺序取前 1,000 题的指标；试跑时两者分母均为 32。

在分片 CSV 中选一例多轮问题，记录第一个缺口、下一轮查询、选中证据和最终答案。若运行中发现问题，附任务名、提交号、分片号和 worker.log 的相关报错提交给负责人。真实 32 题返回、覆盖检查通过、两端评分一致后，再进入全量阶段。

## 5. 实验参数与下一版

`configs/smoke.json` 固定每轮 top-6、最多 4 次检索、批大小 1 和每片种子。作者 BM25 实现默认 HotpotQA 取最多 3 项缺口，并依文档 ID 排重。`scripts/bm25_worker.py` 保留作者循环，按论文设置取 1 项，按标题去重。完整语料、基座和 LoRA 均可从运行清单溯源。当前评分沿用作者导出的答案；数据集提供的其他答案别名若用于扩展评分，应另列报告。

正式版按相同开发集 ID 完成六组主方法、三组 E5 单轮基线和三组 HotpotQA/BM25 消融，保留全量及前 1,000 题成绩。报告逐组列出论文值、实测值、差值、运行编号、耗时及费用。论文对应的 HotpotQA/BM25 完整模型为 **43.3 EM / 56.5 F1**，32 题的验收依据是流程完整和复算一致。

[ACL 论文](https://aclanthology.org/2026.acl-long.1185.pdf) · [作者仓库](https://github.com/nianaaa/S2G-RAG) · [锁定提交](https://github.com/nianaaa/S2G-RAG/tree/a891e5652a8521e4ddbea1fa76771ff6819819e7)
