from streamlit.testing.v1 import AppTest

from rag import embedding


def test_ui_without_weights_or_api(tmp_path, monkeypatch):
    for name in ("DOCQA_BASE_URL", "DOCQA_MODEL", "DOCQA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(embedding, "MODEL_PATH", tmp_path)
    app = AppTest.from_file("app.py", default_timeout=20).run()

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    click("加载示例库")
    assert any("仅检索" in i.value for i in app.info)
    assert any("BM25" in w.value for w in app.warning)
    click("检索")
    assert any("每 30 秒" in t.value for t in app.text)
    click("清空知识库")
    assert app.session_state["index"] is None and app.session_state["result"] is None
