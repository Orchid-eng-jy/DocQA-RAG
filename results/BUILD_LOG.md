# 开发与验收记录

2026-12-15，Linux x86_64，本地时间 UTC+8。下列命令在项目根目录运行。未使用系统包管理器。日志只记环境与公开样例，不保留凭据或上传正文。

## A · 环境、解析和分块

- 用 `df -h .` 检查，开始时可用 552 GiB。`python3 -V` 为 3.14.9，`/usr/bin/python3 -V` 为 3.10.12，选后者。PyPI、Hugging Face 和 ModelScope 首页 HTTP 200，中文维基文库探测超时。Demo 使用项目原创资料。
- `ollama --version` 客户端 0.40.19 没有连上环境指定的服务。`curl --noproxy '*' http://127.0.0.1:11434/api/version` 返回 0.34.0，`/v1/models` 有 qwen2.5:7b。用 curl 向本机 `/v1/chat/completions` 发送“请只回复：连接成功”，temperature=0，max_tokens=16，真实返回“连接成功”（35 个输入 token，3 个输出 token）。应用通过项目专用环境变量显式选择地址。
- `/usr/bin/python3 -m venv .venv` 因 ensurepip 缺失失败。执行 `/usr/bin/python3 -m venv --without-pip .venv` 和 `python3 -m pip --python .venv/bin/python install pip==25.3 uv==0.9.18`，只写入项目环境。下载还没结束时首次运行 `.venv/bin/python -m pytest -q tests/test_ingest.py` 提示 No module named pytest。
- 使用 PyTorch CPU 官方索引的 2.8.0+cpu cp310 wheel，核对 SHA-256 为 `16d75fa4e96ea28a785dfd66083ca55eb1058b6d6c5413f01656ca965ee2077e`。使用 curl 从 Hugging Face 预取固定 revision 的权重，执行 `.venv/bin/python scripts/download_model.py` 下载剩余文件并核对权重 SHA-256。脚本支持从空缓存下载。
- 镜像站下载较慢，切换到 PyPI，核验 PyMuPDF wheel 后用 `python3 -m pip --python .venv/bin/python install .cache/pymupdf*.whl pytest==8.4.2` 安装，终止未完成的重复镜像下载。以下命令先 `source .venv/bin/activate`。
- `python scripts/make_pdfs.py` 生成两个文本 PDF。`pytest -q tests/test_ingest.py` → 19 passed。用 sample_sections 和 chunk_sections 读取十份文档，36 个页/段，默认分块 40 条，4 个 PDF 页长度分别为 600、585、603、573 字符。

## B · 双路检索

- 网络下载较慢。先过滤 requirements.txt 的索引和 torch 行为 .cache/deps.txt，`UV_INDEX_URL=https://pypi.org/simple/ UV_CACHE_DIR=$PWD/.cache/uv uv pip install -r .cache/deps.txt .cache/torch*.whl` 完成依赖解析。为加快大文件下载，用 curl 预取并按 PyPI JSON 中的 sha256 验证 wheel，终止未完成的重复下载。临时下载脚本最初只找 cp310，未找到 tokenizers、hf-xet，改为匹配 abi3。尝试 `uv pip compile` 时直接传 wheel 被当作文本读取，改用含 wheel 路径的 .in 文件、显式指定同一 PyPI 索引后成功。
- 临时用 `uv pip install --offline --target .cache/btest .cache/numpy*.whl jieba==0.42.1 rank-bm25==0.2.2 setuptools==80.9.0` 在项目内验证小依赖。`PYTHONPATH=.cache/btest pytest -q tests/test_retrieval.py` 初次 1 failed, 3 passed。jieba 把 TEMP_C 切成 temp、_、c，先用正则保留标识符再分中文，同命令复测 4 passed。jieba 使用旧 pkg_resources，固定 setuptools 80.9.0 后仍有弃用警告。
- 从 .cache/deps.txt 暂时排除 Streamlit 后，以 `uv pip install --offline -r .cache/b.txt $(ls .cache/*.whl | grep -v -E '(streamlit|pydeck|pandas|pyarrow)')` 安装本阶段依赖（同上 UV 环境变量）。`pytest -q` → 23 passed。
- 先生成开发候选 8 题和测试候选 30 题，分别保存，哈希固定。load_dataset 逐字比对 38 条证据区间，未做人工判断。用 `PYTHONPATH=. python .cache/check_b.py` 临时脚本对 dev 调用 Index.search，三种策略均返回 4 条。真实 BGE 归一化检查通过，矩阵分别为 (40, 512)、(36, 512)。800/100 纯向量在 D02 第一名返回回放操作页。可用后面的 dev 评测命令复测。未用测试集调参。

## C · 问答与浏览器验收

- PyPI 下载 PyArrow 中断，curl 续传超时，改用阿里云 PyPI 镜像续传，验证原索引 SHA-256（26bfd95f…d4b51）一致。`uv pip install --offline -r .cache/deps.txt .cache/*.whl` 完成安装，`python -m pip check` 输出 No broken requirements found。用 `python -m pip list --format=freeze` 导出 results/environment.txt（去除 pip 和 uv）。此处记录预取步骤，常规安装直接按 README 操作。
- `source .env.example` 后用 Python 运行 generate + Index.search。D02 真实输出“每隔30秒记录一次 [1]，一轮持续20分钟 [1]。”，提问“课程推荐使用哪个品牌的笔记本电脑？”返回“资料不足，无法回答。”。未使用测试题调试。
- `pytest -q tests/test_generation.py` → 16 passed，`pytest -q` → 39 passed。API 故障用单测模拟，浏览器测试走本机 Ollama。
- `streamlit run app.py --server.port 8501`，`curl -sSf --noproxy '*' http://127.0.0.1:8501/_stcore/health` 输出 ok。Playwright 1.52.0（仅装到 .cache/ui-tools）驱动 Chrome 158.0.8127.107。临时验收命令 `PYTHONPATH=.cache/ui-tools .venv/bin/python .cache/check_ui.py`。加载示例，提问、反馈、拒答、清空，再上传 01/02/09 三份文件得到 12 个块。三种检索策略分别提问回放速度，均显示“两倍速”。反馈写入已检查，自动化产生的试验记录移出反馈文件。实际截图见 demo.png、refusal.png、upload.png。

## D · 固定评测、复现与交付

- `python -m eval.run_eval --split dev --out results/dev` 跑完 8 题 × 6 组检索，无 API。用 `pytest -q tests/test_eval.py` 检查跨分块区间、分母和多证据覆盖，初次 3 passed，加入人工评分用例后 4 passed。
- `source .env.example` 后运行 `python -m eval.run_eval --split test --generate --out results`，固定 30 个测试问题 × 6 个配置，单次运行共收到 180 条真实模型输出，0 次请求报错。具体指标与失败样例见 REPORT.md。只统一了输出 CSV 的换行符，未修改标签或观测值。
- `python -m eval.score results/review.csv --split test` 在未填表时按预期提示 T01 缺少评分，未产生虚假的人工结果。测试集和开发集均标为 provisional。
- 复现使用第二个干净的项目内 Python 3.10.12 环境，先执行 `/usr/bin/python3 -m venv --without-pip .cache/fresh`，再执行 `UV_INDEX_URL=https://pypi.org/simple/ UV_CACHE_DIR=$PWD/.cache/uv uv pip install --python .cache/fresh/bin/python --offline --find-links .cache -r requirements.txt -c results/environment.txt`。复用已验证的安装包缓存和本地 BGE 权重，未测试从空网络缓存再次下载全部文件。`.cache/fresh/bin/python -m eval.run_eval --split dev --out .cache/fresh-dev` 的 6 组命中、MRR 与原开发集一致。
- Streamlit AppTest 在无权重场景遇到单选项 segmented_control 的 _widget_state 异常。只有一种策略时改成直接显示 BM25 文本，继续验证了无模型环境下加载、检索与清空。此变更只涉及无 BGE 的界面。原环境 `pytest -q` 和干净环境 `.cache/fresh/bin/python -m pytest -q` 最终均为 44 passed，保留 jieba 的弃用警告。
- `python -m eval.run_eval --split dev --bm25-only --out .cache/offline-eval` 运行两种分块配置，生成数 0。执行 LEARNING.md 的示例，第一名均为 02_采集设置.txt 第 1 段，RRF 得分 0.03279。开发过程中的 .cache 脚本、wheel 和第二个测试环境均为临时文件；读者按 README 中的仓库命令即可复现。
- 最终执行 `pytest -q | tee results/pytest.txt`。逐行复算两组 JSONL 和 CSV，验证 48 条开发记录、180 条测试记录、所有 chunk_id 与来源一致。检查本地 Markdown 链接时发现 data/README.md 被 data/* 误忽略，增加 Git 例外后复查通过。
