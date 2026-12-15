<div align="center">

# 📚 DocQA-RAG

**让每一个答案，都能回到原文。**

一个面向学习与演示的中文多文档问答项目，涵盖文档解析、混合检索、模型生成与可追溯评测。

`Python 3.10 / 3.11`　 ·　 `Streamlit`　 ·　 `BGE`　 ·　 `BM25 + RRF`　 ·　 `Ollama`

[快速开始](#从空环境安装)　 ·　 [系统架构](#架构与代码入口)　 ·　 [实验结果](#测试集观测值--provisional)　 ·　 [学习笔记](LEARNING.md)

</div>

---

![DocQA-RAG 实际问答界面](results/demo.png)

## 项目简介

上传 PDF、Markdown、TXT 或加载 10 份原创课程资料，在一个 Streamlit 进程中完成建库、检索、问答、原文核对和反馈。向量模型本地运行，生成可关闭。示例是虚构的“青禾校园观测实验”，可公开复用，见[资料说明](data/README.md)。

**当前验收**　Python 3.10.12 下 44 项测试通过。本机 Ollama 的 `qwen2.5:7b` 完成了浏览器问答和 180 次测试集生成。候选答案和证据待人工核验，全部评测结果为 **provisional**。先读[学习笔记](LEARNING.md)，也可直接看[实验报告](results/REPORT.md)、[人工核验单](eval/REVIEW.md)和[实际执行记录](results/BUILD_LOG.md)。

## 本地运行体验

完成下方安装后，在项目根目录运行。默认访问 [http://localhost:8501](http://localhost:8501)。

```bash
source .venv/bin/activate
source .env.example
streamlit run app.py
```

1. 点击左侧 **加载示例库**，看到“10 份文档 · 40 个片段 · 500 / 80”后点击 **提问**。示例问题为“常规模式下每隔多久记录一次？一轮多长？”
2. 本次实测回答为“每隔30秒记录一次 [1]，一轮持续20分钟 [1]。”展开 [1] 可见 `02_采集设置.txt` 第 1 段。尝试切换到 BM25 或向量，再点提问。结果卡显示该次请求使用的策略和耗时。
3. 在示例提问中选择笔记本品牌问题，本次实测返回“资料不足，无法回答。”点击“有用”或“无用”记录对这一次结果的反馈。
4. 试用自己的资料时，选择多个文件，点击 **用上传文件建库**。建库成功会替换当前索引。调整分块参数后需重新建库。清空或刷新会话会丢弃内存索引，已提交的反馈会保留。

更多截图见[三种格式上传与 PDF 页码](results/upload.png)和[资料不足时的界面](results/refusal.png)。

## 从空环境安装

建议 Linux x86_64、Python 3.10 或 3.11。下面第一条安装命令使用直接依赖，Linux x86_64 固定 CPU 版 PyTorch。需要联网下载依赖与首次 BGE 权重，无需模型账户。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_model.py
pytest -q
```

- 要复用本次 Linux / Python 3.10 的传递依赖版本，安装时执行 `python -m pip install -r requirements.txt -c results/environment.txt`。第二个干净环境用同一约束和本地缓存验证过。
- 若系统 Python 缺少 `ensurepip`，可用已有的较新 pip 给目标环境装 pip，依次执行 `/usr/bin/python3 -m venv --without-pip .venv`、`python3 -m pip --python .venv/bin/python install pip==25.3`、`source .venv/bin/activate`，再执行上述安装、下载和测试。无需 sudo。
- [BGE 模型](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620)由脚本按固定版本下载到 `.cache/bge-small-zh-v1.5`，校验权重 SHA-256。权重不入库。下载中断可重跑脚本。建库和问答只从本地加载 BGE。
- **只做离线检索**时，打开未设置 `DOCQA_*` 的终端，激活环境后直接 `streamlit run app.py`。未下载 BGE 权重时仍可用 BM25。已配置模型时也能关闭界面中的“生成答案”。
- **本机生成**使用 OpenAI 兼容端点。先用 `curl --noproxy '*' http://127.0.0.1:11434/v1/models` 确认有 `qwen2.5:7b`。若已安装并运行 Ollama 但缺少模型，可在自己的机器上执行 `OLLAMA_HOST=http://127.0.0.1:11434 ollama pull qwen2.5:7b`。按上文加载 `.env.example` 后启动，示例 key 是本机占位值。
- **其他授权服务**在启动前设置 `DOCQA_BASE_URL`、`DOCQA_MODEL`、`DOCQA_API_KEY` 三个环境变量。地址包含服务的兼容路径，如 `/v1`。可用 `read -rs DOCQA_API_KEY && export DOCQA_API_KEY` 静默录入密钥。程序不自动加载 .env，不读取其他应用的登录信息。服务不可达时仍显示已检索的证据。

## 架构与代码入口

```mermaid
flowchart LR
  A[上传文件或示例] --> B[按页或段解析与滑窗]
  B --> C[BGE 文档向量矩阵]
  B --> D[jieba 分词与 BM25]
  Q[问题] --> E[带指令的 BGE 查询向量]
  Q --> D
  C --> F[NumPy 点积]
  E --> F
  F -->|前 10| G[RRF]
  D -->|前 10| G
  G --> H[前 4 条证据]
  F -->|纯向量| H
  D -->|纯关键词| H
  H --> I[证据展示]
  H --> J[可选 LLM 生成与引用校验]
  J --> I
  I --> K[反馈 JSONL]
```

| 文件 | 责任 |
|---|---|
| [app.py](app.py) | Streamlit 会话，编排建库、计时、显示证据和反馈 |
| [rag/ingest.py](rag/ingest.py) | PDF 逐页，UTF-8 文本按空行分段，页内或段内字符偏移 |
| [rag/embedding.py](rag/embedding.py) | CPU 批编码、长文本分段、归一化，只缓存公开模型 |
| [rag/retrieval.py](rag/retrieval.py) | 单个会话的向量矩阵和词项索引，三路模式共用同一批块 |
| [rag/generation.py](rag/generation.py) | 环境配置、证据约束、45 秒请求超时、最多重试一次、引用检查 |
| [rag/feedback.py](rag/feedback.py) | 将最小反馈写到本机 `results/feedback.jsonl`，Git 忽略此文件 |
| [eval/](eval/) | 语料哈希、候选问题、区间校验、运行和人工评分汇总 |
| [tests/](tests/) | 测试可在无 API、无 BGE 权重时运行 |

## 复现实验

所有命令在激活的项目环境中运行。下面各次运行写入不同子目录，若目标已有实验文件，请换新的 `--out` 路径。`results/` 根目录保存交付时的测试结果，`results/dev/` 单独保存开发结果。

```bash
# 无需 LLM。开发集用于调试
python -m eval.run_eval --split dev --out results/local/dev
# 只做固定测试集检索
python -m eval.run_eval --split test --out results/local/retrieval
# 没下载 BGE 时可单跑关键词检索
python -m eval.run_eval --split dev --bm25-only --out results/local/keywords
# 本机模型全量实测，6 组各 30 次请求
source .env.example
python -m eval.run_eval --split test --generate --out results/local/full
```

外部服务需另加 `--allow-remote`，会发送公开问题和每次最多四段证据，并可能产生费用。评测脚本只读 `data/sample/`。8 道开发题与 30 道测试题分开计分，没有调用模型时生成次数为 0，未测指标保留空白。

### 测试集观测值 · provisional

每组 25 道可答、5 道不可答，多证据题是 25 道中的 5 道。Hit@4 只要求命中任意一条候选证据。耗时为 30 次成功请求的实测值，单位为毫秒，保留一位小数。

| 策略 | 分块 / 重叠 | Hit@4 | MRR@4 | 多证据找全 | 检索 P50 / P95 | 端到端 P50 / P95 |
|---|---|---:|---:|---:|---:|---:|
| 向量 | 500 / 80 | 25/25 | 0.9533 | 4/5 | 21.7 / 24.3 | 374.4 / 500.9 |
| BM25 | 500 / 80 | 25/25 | 0.9800 | 2/5 | 0.8 / 1.7 | 350.7 / 488.9 |
| RRF | 500 / 80 | 25/25 | 0.9800 | 3/5 | 22.8 / 30.7 | 354.1 / 473.5 |
| 向量 | 800 / 100 | 24/25 | 0.9400 | 4/5 | 20.5 / 24.2 | 349.2 / 612.2 |
| BM25 | 800 / 100 | 25/25 | 0.9800 | 2/5 | 0.6 / 1.5 | 338.4 / 500.0 |
| RRF | 800 / 100 | 25/25 | 0.9600 | 3/5 | 19.8 / 23.7 | 367.1 / 545.9 |

小样本中，默认 RRF 和 BM25 的 MRR@4 持平，纯向量找全的多证据题更多。RRF 在 T22 只找齐一半候选证据，模型把 raw 目录答成 notes，仍给出了合法编号。模型输出与人工评判须分开看。详见[指标 CSV](results/metrics.csv)、[逐题记录](results/predictions.jsonl)及[人工评分方法](results/REPORT.md)。答案正确率、引用支持率和正确拒答率尚未人工评分。

## 使用边界

- 单人本地演示，默认只监听 127.0.0.1，无账号和权限隔离。不要直接暴露到公网。每份文件 ≤ 20 MiB，PDF 需未加密且含文本层，扫描页跳过，不做 OCR。双栏排版、表格和公式可能打乱抽取顺序。
- 上传内容与向量在会话内处理，问题不会加入索引。反馈只记录查询 ID、模式、分块配置、Top-K、证据 ID、耗时和有用性。点击反馈不改变答案或标签。
- 选择外部生成时，先确认传输范围。一次会发送系统指令、问题和最多 4 段原文，短文可能被完整发送。模型服务可有自身的日志策略。仅使用可授权传输的资料，不上传敏感内容。
- 问题最多 400 字符，证据正文合计最多 4000 字符，字符数仅是上下文预算的近似。向量检索即使无关也可能返回近邻。提示词、拒答与合法编号都无法保证事实正确或完全抵御文档中的恶意指令。
- 小语料使用内存精确排序，未做大规模并发压测。示例语料较短，结果不可外推至公司文档。简历建议见[可核实的项目表述](RESUME.md)。
