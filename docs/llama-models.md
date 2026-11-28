# S2G-RAG 的两个 Llama 模型

8B Instruct 模型负责从文档中挑选证据句子，并在检索结束时生成答案。3B Instruct 模型加载作者的 HotpotQA LoRA 后充当 S2G-Judge，根据问题与已积累的证据预测信息是否充分，并给出缺失信息。LoRA 只保存增量参数，因此需要同时取得匹配的 3B 模型。两个仓库都应选择名称带 Instruct 的版本。

| 项目变量 | 模型仓库 | 固定版本 |
|---|---|---|
| LLAMA_PATH | meta-llama/Meta-Llama-3-8B-Instruct | 8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 |
| SUFF_BASE_PATH | meta-llama/Llama-3.2-3B-Instruct | 0cb88a4f764b7a12671c53f0838cd831a0843b95 |

## 首先取得访问权限

分别登录下面两个官方模型页面，阅读并接受相应条款、提交访问申请。用获准账号生成可读取这两个受限仓库的 Hugging Face token。登录命令会在你的终端提示输入，将 token 保存在自己的设备上。

[Meta Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) · [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

## 在同学的 Linux 机器上准备模型

进入项目，按 README 完成 setup.sh 后执行。HF_HOME 来自 .env，指向持久盘。prepare.py 会按固定版本下载两个基座并复用缓存。传给 --portable 的目录应含 bm25.json、bm25_search 和 validation-00000-of-00001.parquet。准备脚本验证索引后会生成 resources.json，试跑入口从该文件取得两个模型的实际路径。

```bash
source .env
.venv/bin/hf auth login
.venv/bin/python scripts/prepare.py --task hotpotqa_bm25_smoke --portable /实际路径/hotpot-portable
```

## 只在 Windows D 盘预下载模型

下载模型无需 GPU。下述步骤在项目目录内创建专用环境，把模型缓存写入 D 盘。准备约 25–30 GB 空间，额外保留传输或复制所需空间。以后在同一台机器上使用相同 HF_HOME 和 revision 可复用缓存。

```powershell
Set-Location D:\HelloAgent\S2G
python -m venv runtime\hf-tools
runtime\hf-tools\Scripts\python.exe -m pip install "huggingface_hub==0.36.0"
$env:HF_HOME = 'D:\HelloAgent\S2G\runtime\huggingface'
runtime\hf-tools\Scripts\hf.exe auth login
runtime\hf-tools\Scripts\hf.exe download meta-llama/Meta-Llama-3-8B-Instruct --revision 8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 --include "*.safetensors" "*.json" "tokenizer.*"
runtime\hf-tools\Scripts\hf.exe download meta-llama/Llama-3.2-3B-Instruct --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 --include "*.safetensors" "*.json" "tokenizer.*"
```

每条 download 成功后会打印对应的快照路径。若双方均有访问权限且许可允许转移，复制 HF_HOME 下的 hub 模型缓存，保留快照引用关系；个人登录凭据留在本机。也可让同学直接使用自己的授权下载。出现 401/403 时，依次核查登录账号、两个仓库的访问状态和 token 的读取权限。
