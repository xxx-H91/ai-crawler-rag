# AI 爬虫工具动态 · 智能知识库

实验 4：使用 Streamlit 构建 Web 应用，并通过 GitHub 部署到 Streamlit Community Cloud。

- **线上地址**：<https://ai-crawler-rag.streamlit.app/>
- **代码仓库**：<https://github.com/xxx-H91/ai-crawler-rag>

本项目把《Python 数据采集与处理》综合实验的 RAG 数据管道成果做成一个可公开访问的检索与质量分析应用：围绕 Crawl4AI、Firecrawl、ScrapeGraphAI、EasySpider 等 AI 爬虫工具，提供混合检索、来源溯源、语料质量评估与文档浏览。

## 功能

| 页面 | 说明 |
|---|---|
| 知识检索 | BM25 关键词 + 字符 n-gram TF-IDF 向量余弦的混合检索；片段高亮、参考回答（抽取式摘要）、引用编号与来源链接 |
| 文档库 | 按标签多选、关键词过滤、四种排序方式浏览文档，展开阅读 Markdown 全文 |
| 数据管道与质量 | 六环节数据管道展示；实时统计字段完整率、重复度、残留 HTML / 噪声、过短预警与分块长度分布，自动生成质量结论 |
| 关于应用 | 实验要求、技术栈、部署链路、真实语料替换方法与常见问题 |

侧边栏支持上传自定义语料（`.jsonl` / `.json` / `.md` / `.txt`），上传后检索与质量指标自动基于新语料重算。

## 目录结构

```
ai-crawler-rag/
├── app.py                    # Streamlit 应用入口（单文件）
├── requirements.txt          # 云端与本地依赖
├── .streamlit/config.toml    # 主题与服务配置
├── data/demo_corpus.json     # 内置示例语料（21 篇，约 1.1 万字）
├── scripts/build_demo_corpus.py  # 示例语料生成脚本（可复现）
├── README.md
└── .gitignore
```

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器打开 http://localhost:8501 。应用不依赖任何外部 API Key，所有检索与统计均在本地完成。

## 部署到 Streamlit Community Cloud

本项目已完成部署：

- 仓库：<https://github.com/xxx-H91/ai-crawler-rag>（分支 `main`，入口 `app.py`）
- 应用：<https://ai-crawler-rag.streamlit.app/>

复现部署步骤如下：

1. 在 GitHub 新建一个公开仓库（例如 `ai-crawler-rag`）；
2. 在本地目录执行：

   ```bash
   git init
   git add .
   git commit -m "feat: AI 爬虫工具动态智能知识库（实验4）"
   git branch -M main
   git remote add origin https://github.com/<你的用户名>/ai-crawler-rag.git
   git push -u origin main
   ```

3. 打开 <https://share.streamlit.io>，使用 GitHub 账号登录并授权；
4. 点击 **Create app** → 选择仓库、分支 `main`、入口文件 `app.py` → **Deploy**；
5. 等待构建完成，得到公网域名 `https://<应用名>.streamlit.app`，提交该域名即可；
6. 之后每次 `git push` 到 `main`，云端应用会自动重新部署。

## 使用真实采集语料

当前内置语料为围绕「AI 爬虫工具动态」整理的示例文档，用于演示完整流程。两种方式换成综合实验的真实数据：

1. **应用内上传**：侧边栏「上传自定义语料」上传 `.md` / `.txt`，或每行含 `title`、`content` 字段的 `.jsonl`；
2. **随仓库部署**：把综合实验产出的 `documents.jsonl` 与 `markdown/` 目录复制到本目录（与 `app.py` 同级），提交并推送。应用检测到 `documents.jsonl` 后会优先读取真实语料（元数据来自 JSONL，正文来自对应 Markdown 文件）。

## 技术说明

- **检索**：jieba 分词 → BM25（k1=1.5，b=0.75）；字符 2-gram TF-IDF 余弦；混合得分 = 0.6 × BM25 归一化 + 0.4 × 向量余弦 + 标题/标签提权（≤ 0.2）。
- **分块**：按 Markdown 二级/三级标题切小节，相邻小节合并到约 420 字，超过则另起一块；尾块不足 90 字并入前一块。
- **参考回答**：从 Top 3 片段挑选与问题词重合度最高的原文句子，带引用编号展示，不调用大模型。
- **依赖**：`streamlit`、`pandas`、`numpy`、`jieba`，体积小、安装快，适合 Community Cloud 免费实例。

## 许可与声明

示例语料依据各工具公开资料整理，仅用于课程学习与实验演示；引用请以各工具官方文档为准。
