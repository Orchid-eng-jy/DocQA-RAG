"""只下载固定版本的公开 BGE 文件，不使用账号或令牌。"""
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

REVISION = "7999e1d3359715c523056ef9478215996d62a620"
WEIGHTS_SHA = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
TARGET = Path(__file__).resolve().parents[1] / ".cache" / "bge-small-zh-v1.5"
FILES = ("config.json", "modules.json", "1_Pooling/config.json", "tokenizer.json",
         "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
         "config_sentence_transformers.json", "sentence_bert_config.json", "model.safetensors")


def download():
    for filename in FILES:
        path = TARGET / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = filename.endswith(".safetensors")
        if path.exists() and (not weights or sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA):
            continue
        url = f"https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/{REVISION}/{filename}"
        tmp = path.with_suffix(".part")
        print(f"下载 {filename}", flush=True)
        with urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
            copyfileobj(src, dst)
        if weights and sha256(tmp.read_bytes()).hexdigest() != WEIGHTS_SHA:
            raise ValueError("权重哈希不匹配，请重新下载")
        tmp.replace(path)
    print(f"BGE 已就绪：{TARGET}")


if __name__ == "__main__":
    download()
