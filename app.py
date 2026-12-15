"""一个会话一个内存索引。运行 streamlit run app.py。"""
from time import perf_counter
from uuid import uuid4

import streamlit as st

from rag.embedding import MODEL_PATH
from rag.feedback import record_feedback
from rag.generation import GenerationError, MAX_QUESTION, Settings, generate
from rag.ingest import chunk_sections, parse_document, sample_sections
from rag.retrieval import Index

st.set_page_config(page_title="DocQA · 文档问答", page_icon="📚", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width: 1080px; padding: 2.8rem 3rem 3rem}
[data-testid="stSidebarUserContent"] {padding-top: 2.2rem}
[data-testid="stSidebar"] {border-right: 1px solid #deebe8}
[data-testid="stText"] {font: inherit; line-height: 1.8; overflow-wrap:anywhere}
[data-testid="stExpander"] details {border-radius: 12px}
.brand {color:#08766c;font-weight:800;letter-spacing:.08em;font-size:15px}
.brand span {background:#08766c;color:white;border-radius:7px;padding:4px 8px;margin-right:9px}
@media (max-width: 680px) {.stMainBlockContainer {padding: 3.5rem 1rem 2rem}}
</style>
""")

LABELS = {"rrf": "混合 RRF", "vector": "向量", "bm25": "关键词 BM25"}
EXAMPLES = ["常规模式下每隔多久记录一次？一轮多长？", "镜湖站的登记代号是什么？",
            "回放器初次播放用几倍速？", "课程推荐使用哪个品牌的笔记本电脑？"]
state = st.session_state
state.setdefault("revision", 0)
state.setdefault("index", None)
state.setdefault("result", None)


def clear():
    state.revision += 1
    state.index = state.result = None
    state.sample = False
    state.question = ""


def build(files, use_sample, size, overlap):
    if not use_sample and not files:
        st.warning("请先选择文件。")
        return
    if len({file.name for file in files}) != len(files) and not use_sample:
        st.warning("文件同名，请重命名后重新上传。")
        return
    try:
        with st.spinner("解析文档并建立索引…"):
            sections = sample_sections() if use_sample else [
                s for f in files for s in parse_document(f.name, f.getvalue())]
            chunks = chunk_sections(sections, size, overlap)
            vectors = (MODEL_PATH / "model.safetensors").is_file()
            index = Index(chunks, use_vectors=vectors)
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(f"建库失败，原索引未更改。{exc}")
        return
    state.index, state.size, state.overlap = index, size, overlap
    state.result, state.sample = None, use_sample
    state.question = EXAMPLES[0] if use_sample else ""


def ask(question, mode, settings):
    start = perf_counter()
    hits = state.index.search(question, mode)
    retrieval_ms = (perf_counter() - start) * 1000
    answer = error = None
    if settings and hits:
        try:
            answer = generate(question, hits, settings)
        except GenerationError as exc:
            error = str(exc)
    state.result = dict(query_id=uuid4().hex, mode=mode, question=question, hits=hits,
                        retrieval_ms=retrieval_ms, total_ms=(perf_counter() - start) * 1000,
                        answer=answer, error=error, rated=False)


def show_result(r):
    hits, ans = r["hits"], r["answer"]
    if not hits:
        st.info("没有检索到匹配证据，资料不足，无法回答。")
    if r["error"]:
        st.error(r["error"])
    with st.container(border=True):
        st.caption(f"本次查询  ·  {LABELS[r['mode']]}  /  检索 {r['retrieval_ms']:.1f} ms  /  "
                   f"总耗时 {r['total_ms']:.0f} ms")
        if state.question.strip() != r["question"]:
            st.text("上次提问　" + r["question"])
        if ans:
            if not ans.valid:
                st.warning("缺少有效引用或存在越界编号。以下为模型原始输出，请勿直接采信。")
            st.text(ans.text)
        elif hits:
            st.text("已返回检索原文，本次未生成答案。")
        if r["rated"]:
            st.caption("已记录本次反馈，感谢核对。")
        else:
            yes, no, _ = st.columns([1, 1, 4])
            good = yes.button("有用", icon=":material/thumb_up:", key="useful")
            bad = no.button("无用", icon=":material/thumb_down:", key="useless")
            if good or bad:
                try:
                    record_feedback(r["query_id"], r["mode"], state.size, state.overlap,
                                    hits, r["retrieval_ms"], r["total_ms"], good)
                    r["rated"] = True
                    st.rerun()
                except OSError:
                    st.error("反馈文件不可写，请检查 results 目录。")
    if not hits:
        return
    st.subheader("检索证据", anchor=False)
    st.caption("编号对应本次排名。引用标记仅表示编号有效，请对照原文核实答案。")
    for i, hit in enumerate(hits, 1):
        c = hit.chunk
        cited = ans and ans.valid and i in ans.citations
        # 展示上传内容使用纯文本，避免渲染文档中的 HTML 或远程图片。
        filename = c.filename.replace("[", "［").replace("]", "］")
        label = f"**[{i}]**　{filename}　·　{c.location}" + ("　:green[已引用]" if cited else "")
        with st.expander(label, expanded=bool(cited or i == 1)):
            st.text(c.text)
            st.caption(f"字符 [{c.char_start}, {c.char_end})　·　{LABELS[r['mode']]} 得分 {hit.score:.5f}")


with st.sidebar:
    st.html('<div class="brand"><span>Q</span> DOCQA / RAG</div>')
    st.subheader("知识库", anchor=False)
    uploaded = st.file_uploader("添加文档", ["pdf", "md", "txt"], accept_multiple_files=True,
                                key=f"uploads_{state.revision}", label_visibility="collapsed")
    st.caption("PDF 文本层、MD、TXT · 单份 ≤ 20 MB。无文字的页面会跳过。")
    with st.expander("分块参数"):
        size = st.number_input("长度（字符）", 100, 1000, 500, step=50)
        overlap = st.number_input("重叠（字符）", 0, 999, 80, step=10)
        st.caption("改动参数后，请重新建库或加载示例。")
    upload_btn = st.button("用上传文件建库", width="stretch", icon=":material/upload_file:",
                           disabled=not uploaded)
    sample_btn = st.button("加载示例库", width="stretch", icon=":material/library_books:")
    if sample_btn or upload_btn:
        build(uploaded, sample_btn, size, overlap)
    st.divider()
    if state.index:
        docs = sorted({c.filename for c in state.index.chunks.values()})
        st.markdown("**青禾校园观测实验**" if state.sample else "**我的文档**")
        st.caption(f"{len(docs)} 份文档 · {len(state.index.chunks)} 个片段 · {state.size} / {state.overlap}")
        with st.expander("查看文档列表"):
            for doc in docs:
                st.text(doc)
    st.button("清空知识库", icon=":material/delete:", on_click=clear,
              disabled=not state.index and not uploaded, width="stretch")
    st.caption("索引仅存于当前会话，重新建库会替换原索引。")

st.title("文档问答", anchor=False)
st.caption("在知识库中查找答案，展开编号即可核对原文。")
settings = None
try:
    settings = Settings.from_env()
except GenerationError as exc:
    st.info(str(exc))

if settings and not settings.local:
    st.warning("启用生成后，将向外部模型发送问题和最多 4 段原文（可能含整篇短文）。请勿发送敏感资料。")
    if not st.checkbox("我已确认资料可发送至 " + settings.base_url):
        settings = None

if not state.index:
    st.info("请在左侧加载示例库，或选择文档后点击“用上传文件建库”。")
    st.subheader("试试青禾校园观测实验", anchor=False)
    st.caption("示例库包含 10 份原创教学资料，涵盖采集、清洗、汇总和复核。")
    for text in EXAMPLES[:3]:
        st.text("•  " + text)
    st.stop()

modes = list(LABELS)
if state.index.vectors is None:
    modes = ["bm25"]
    st.warning("未安装 BGE，当前仅可使用 BM25。执行 python scripts/download_model.py 后重新建库。")
left, right = st.columns([3, 2], vertical_alignment="bottom")
if len(modes) == 1:
    mode = modes[0]
    left.caption("检索策略 · " + LABELS[mode])
else:
    mode = left.segmented_control("检索策略", modes, format_func=LABELS.get, default=modes[0]) or modes[0]
if settings:
    if not right.toggle("生成答案 · " + settings.model, value=True):
        settings = None

if state.sample:
    with st.expander("示例提问"):
        for text in EXAMPLES:
            if st.button(text, type="tertiary"):
                state.question = text

with st.form("qa"):
    input_col, run_col = st.columns([5, 1], vertical_alignment="bottom")
    question = input_col.text_input("问题", key="question", placeholder="输入与文档有关的问题…",
                                    label_visibility="collapsed", max_chars=MAX_QUESTION)
    run = run_col.form_submit_button("提问" if settings else "检索", type="primary", width="stretch")
if run:
    if question.strip():
        with st.spinner("正在查找证据并生成回答…" if settings else "正在查找证据…"):
            ask(question.strip(), mode, settings)
    else:
        state.result = None
        st.warning("请输入非空问题。")
if state.result:
    show_result(state.result)
