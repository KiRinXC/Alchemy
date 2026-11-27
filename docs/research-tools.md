# 科研工具

在 Alchemy 的 Codex 会话里可以直接搜索公开网页、阅读论文，或点名使用仓库内的 Skill。

| 需求 | 用法 |
|---|---|
| 查数学理论、技术文档和论文原文 | 让 Codex 搜索公开关键词，打开作者、出版社或官方文档页面。 |
| 查论文、版本、引用和开放全文 | `$paper-lookup 按题名查找 Deep Residual Learning for Image Recognition，核对 arXiv 编号、发表版 DOI 和公开 PDF。` |
| 从其他学科借鉴方法 | `$scientific-brainstorming 从数值优化和统计估计两个角度解释收敛变慢，给出能区分两种解释的观测。` Skill 提供构思指引，可选的评分脚本在本机运行。 |

两项 Skill 分别为 `paper-lookup` 2.4 和 `scientific-brainstorming` 1.4，安装在 `.agents/skills/`。说明、参考资料和脚本均取自同一上游提交，按原样保留。[K-Dense 源码 c21d13b](https://github.com/K-Dense-AI/scientific-agent-skills/tree/c21d13b3cc2894680229ba9959a53281acb9200e/skills) · [MIT 许可证](../.agents/skills/LICENSE-K-Dense.md)

`literature-review` 留待需要系统综述、文献筛选或证据综合时选用。其 DOI 检查使用 `requests`，综述 PDF 导出使用 Pandoc 和 XeLaTeX，可选的 Parallel 检索和 OpenRouter 绘图各需相应认证。[上游实现](https://github.com/K-Dense-AI/scientific-agent-skills/tree/c21d13b3cc2894680229ba9959a53281acb9200e/skills/literature-review)

## 学术数据库

| 数据库 | 常用检索 | 访问条件 |
|---|---|---|
| arXiv | 按题名、关键词或编号找预印本。Atom 记录提供版本和 PDF 链接。 | 无需密钥，同一客户端的连续 API 请求至少间隔 3 秒。[API 手册](https://info.arxiv.org/help/api/user-manual.html) |
| Semantic Scholar | 用题名或 arXiv 编号对齐发表版 DOI，沿参考文献和被引记录扩展阅读。 | 基础查询可匿名，共享配额可能返回 429。有专用密钥时可用 `S2_API_KEY` 设置 `x-api-key` 请求头。[Academic Graph API](https://api.semanticscholar.org/api-docs/graph) |
| OpenAlex | 跨学科搜索，查询开放版本、引文和摘要。 | 基础查询可匿名，跨过首页继续使用游标需要密钥。Skill 的分页脚本读取 `OPENALEX_API_KEY`。[认证说明](https://help.openalex.org/api/authentication/) |

## 本地命令

从项目根目录运行。项目环境包含锁定的 PDF 阅读工具 `pypdfium2`。两个 Skill 的辅助脚本使用独立的 Python 3.11 标准库。新检出项目时可用以下命令恢复这两个环境。

```bash
python3 run/env/setup.py
.tools/uv python install 3.11.18 --install-dir .tools/python --cache-dir .cache/uv --no-bin
```

按公开题名查 arXiv，并用 Skill 自带的解析器读取 Atom 记录。

```bash
skill_python=.tools/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11
curl -fsSG https://export.arxiv.org/api/query \
  --data-urlencode 'search_query=ti:"Deep Residual Learning for Image Recognition"' \
  --data-urlencode 'max_results=1' |
  "$skill_python" -B .agents/skills/paper-lookup/scripts/arxiv_atom.py -
```

公开 PDF 可以按页提取正文。公式、图表或扫描页可在本地渲染成图片查看。下面用临时目录试读一篇论文，需要长期引用的论文可保存在 `docs/`。

```bash
paper_dir=$(mktemp -d tests/paper.XXXXXXXX)
curl -fLsS https://arxiv.org/pdf/1512.03385 -o "$paper_dir/paper.pdf"
.venv/bin/pypdfium2 extract-text "$paper_dir/paper.pdf" --pages 1-2
.venv/bin/pypdfium2 render "$paper_dir/paper.pdf" --pages 2 --format png --output "$paper_dir"
```
