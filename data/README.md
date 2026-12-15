# 青禾校园观测实验 · 资料包 v1.0

为 DocQA-RAG 编写的原创教学示例，允许公开复制、修改、再分发，采用 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。课程、设备、字段、参数、流程和站点均为虚构的教学约定，不代表任何真实机构或测量结果。没有个人数据或从外部抓取的正文。

sample/ 中的十份文件即固定输入，包含两个两页文本 PDF、四个 Markdown、四个 TXT。PDF 源文在 scripts/make_pdfs.py 中。复现评测直接使用已提交 PDF，无需重新生成。为避免内容漂移，评测前验证 eval/manifest.json 中的 SHA-256。修改语料请另建版本并重新核验区间。
