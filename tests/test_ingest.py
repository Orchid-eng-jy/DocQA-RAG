import pymupdf
import pytest

from rag.ingest import MAX_BYTES, chunk_sections, parse_document


@pytest.mark.parametrize("suffix", ["md", "TXT"])
def test_paragraphs(suffix):
    text = "\ufeff C++ / foo_bar --port=8\r\n\r\n  \r\n第二段\n下一行"
    a, b = parse_document("a." + suffix, text.encode())
    assert a.text == "C++ / foo_bar --port=8"
    assert b.text == "第二段\n下一行"
    assert a.paragraph == 1 and b.paragraph == 2 and a.doc_id == b.doc_id


def test_pdf_pages_and_scan():
    with pymupdf.open() as pdf:
        pdf.new_page()
        with pytest.raises(ValueError, match="扫描"):
            parse_document("scan.pdf", pdf.tobytes())
        for t in ["alpha", "beta"]:
            pdf.new_page().insert_text((30, 30), t)
        sections = parse_document("course.pdf", pdf.tobytes())
    assert [(s.page, s.text) for s in sections] == [(2, "alpha"), (3, "beta")]
    assert all(c.paragraph is None for c in chunk_sections(sections))


@pytest.mark.parametrize("name,content", [
    ("file.zip", b"xyz"), ("x.pdf", b"broken"), ("x.txt", b" "),
    ("x.txt", b""), ("x.md", b"\xff"), ("x.md", b"\x00text"), ("x.txt", b"%PDF-1.4")
])
def test_bad_input(name, content):
    with pytest.raises(ValueError):
        parse_document(name, content)


def test_too_big():
    with pytest.raises(ValueError, match="20 MB"):
        parse_document("x.txt", b"x" * (MAX_BYTES + 1))


@pytest.mark.parametrize("length,expected", [
    (1, [(0, 1)]), (5, [(0, 5)]), (6, [(0, 5), (3, 6)]),
    (8, [(0, 5), (3, 8)]), (9, [(0, 5), (3, 8), (6, 9)])
])
def test_windows(length, expected):
    s = parse_document("x.md", ("分" * length).encode())
    chunks = chunk_sections(s, 5, 2)
    assert [(c.char_start, c.char_end) for c in chunks] == expected
    assert len(set(c.chunk_id for c in chunks)) == len(expected)
    assert all(s[0].text[c.char_start:c.char_end] == c.text for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (1, 1), (3, -1)])
def test_invalid_window(size, overlap):
    with pytest.raises(ValueError):
        chunk_sections([], size, overlap)
