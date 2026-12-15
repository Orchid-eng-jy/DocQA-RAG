"""按 PDF 页或非空段定位。所有偏移均指清洗后的页内/段内字符。"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import pymupdf

MAX_BYTES = 20 * 1024 * 1024
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


@dataclass(frozen=True)
class Section:
    doc_id: str
    filename: str
    page: int | None
    paragraph: int | None
    text: str

    @property
    def location(self):
        return f"第 {self.page} 页" if self.page else f"第 {self.paragraph} 段"


@dataclass(frozen=True)
class Chunk(Section):
    chunk_id: str
    char_start: int
    char_end: int


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n(?:[ \t]*\n)+", "\n\n", text).strip()


def parse_document(name: str, data: bytes) -> list[Section]:
    name = Path(name).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".md", ".txt"}:
        raise ValueError("仅支持 PDF、Markdown (.md) 和 TXT")
    if not data:
        raise ValueError("文件为空")
    if len(data) > MAX_BYTES:
        raise ValueError("每份文件不能超过 20 MB")
    doc_id = sha256(name.encode() + b"\0" + data).hexdigest()[:16]
    if suffix == ".pdf":
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if not pdf.is_pdf or pdf.needs_pass:
                    raise ValueError("请上传未加密的 PDF")
                pages = [Section(doc_id, name, page.number + 1, None, text)
                         for page in pdf if (text := clean(page.get_text()))]
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise ValueError("PDF 文件损坏或格式不符") from exc
        if not pages:
            raise ValueError("未发现文本层，暂不支持扫描 PDF（无 OCR）")
        return pages
    try:
        text = clean(data.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ValueError("请上传 UTF-8 编码的文本") from exc
    if not text:
        raise ValueError("文本为空")
    if "\x00" in text or text.startswith("%PDF-"):
        raise ValueError("内容与文本格式不符")
    return [Section(doc_id, name, None, i, para.strip())
            for i, para in enumerate(text.split("\n\n"), 1)]


def chunk_sections(sections: list[Section], size=500, overlap=80) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("需要 0 ≤ 重叠长度 < 分块长度")
    chunks = []
    for s in sections:
        unit = f"p{s.page}" if s.page else f"s{s.paragraph}"
        for start in range(0, len(s.text), size - overlap):
            end = min(start + size, len(s.text))
            # 半开区间，最后一个窗口到达末尾即停止，避免多出纯重叠块。
            cid = f"{s.doc_id}:{unit}:{start}-{end}"
            chunks.append(Chunk(s.doc_id, s.filename, s.page, s.paragraph,
                                s.text[start:end], cid, start, end))
            if end == len(s.text):
                break
    return chunks


def sample_sections() -> list[Section]:
    return [s for file in sorted(SAMPLE_DIR.iterdir()) if file.is_file()
            for s in parse_document(file.name, file.read_bytes())]
