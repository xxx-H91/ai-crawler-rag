"""AI 爬虫工具动态 · 智能知识库（实验 4：Streamlit Web 应用）

功能：
1. 知识检索：BM25 关键词检索 + 字符 n-gram TF-IDF 向量余弦的混合检索，片段高亮、来源溯源、抽取式参考回答；
2. 文档库：按标签、关键词筛选并阅读全文；
3. 数据管道与质量：展示六环节数据管道，并实时统计当前语料的完整性、重复度、噪声与分块情况；
4. 关于应用：实验要求、技术栈、部署链路与接入真实采集语料的说明。

数据：默认载入 data/demo_corpus.json（围绕「AI 爬虫工具动态」整理的示例语料）；
若根目录存在综合实验产出的 documents.jsonl 与 markdown/，则自动切换为真实语料；
也支持在侧边栏上传自定义的 .jsonl / .md / .txt 语料。
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import jieba
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- 路径与常量
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEMO_CORPUS_PATH = DATA_DIR / "demo_corpus.json"
REAL_JSONL_PATH = BASE_DIR / "documents.jsonl"

PAGE_SEARCH = "知识检索"
PAGE_LIBRARY = "文档库"
PAGE_PIPELINE = "数据管道与质量"
PAGE_ABOUT = "关于应用"
NAV_PAGES = [PAGE_SEARCH, PAGE_LIBRARY, PAGE_PIPELINE, PAGE_ABOUT]

CHUNK_MAX_CHARS = 420
CHUNK_MIN_CHARS = 90

MODE_LABELS = {
    "hybrid": "混合检索（BM25 + 字符向量）",
    "bm25": "关键词检索（BM25）",
    "vec": "字符向量检索（TF-IDF）",
}

EXAMPLE_QUERIES = [
    "Crawl4AI 和 Firecrawl 有什么区别？",
    "动态渲染页面抓不到内容怎么办？",
    "不会编程可以做网页采集吗？",
    "ScrapeGraphAI 怎么用自然语言抽取数据？",
    "RAG 语料应该怎么分块？",
    "爬虫怎样做才合规？",
]

# 工具名加入 jieba 词典，避免被切碎（如 Crawl4AI、ScrapeGraphAI）
for _word in [
    "Crawl4AI", "Firecrawl", "ScrapeGraphAI", "EasySpider", "Playwright",
    "Browser Use", "Scrapy", "Jina Reader", "Apify", "Crawlee", "Diffbot",
    "Tavily", "Exa", "BM25", "Embedding", "Markdown", "JSON", "RAG", "MCP",
    "Agent", "Playwright MCP", "LLM", "Prompt", "robots.txt",
    # 领域常用词，避免 jieba 把「去重」「剪枝」等术语切碎
    "去重", "剪枝", "分块", "语料", "反爬", "爬取", "抽取", "清洗", "去噪",
    "正文", "指纹", "近重复", "延时", "向量数据库", "并发", "重试", "代理",
]:
    jieba.add_word(_word, freq=200000)

STOPWORDS = set(
    """
    的 了 是 在 和 与 及 或 对 就 都 而 也 很 更 被 把 让 给 从 到 于 以 为 并 且 着 过 之 其
    这 那 这些 那些 这个 那个 一个 一种 一些 我们 你们 他们 它们 自己 可以 能够 需要 应该
    如何 怎么 怎样 什么 哪个 哪些 哪里 为什么 是否 以及 或者 还是 但是 不过 因为 所以
    如果 那么 虽然 然后 通过 使用 进行 关于 对于 根据 包括 例如 比如 一样 一下
    介绍 说明 分析 对比 比较 区别 多少 有哪些 是多少 吗 呢 吧 啊 呀 嘛 么 请 问
    想 知道 了解 告诉 我 你 他 它 她 有没有 能不能 可不可以
    """.split()
)

NOISE_KEYWORDS = ["阅读原文", "扫码关注", "点击关注", "责任编辑", "原标题", "本文转载"]


# ---------------------------------------------------------------- 页面配置与样式
st.set_page_config(
    page_title="AI 爬虫工具动态 · 智能知识库",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
<style>
:root{
  --ink:#0f2a25; --muted:#64748b; --line:#e2ebe8; --brand:#0f766e;
  --brand-2:#115e52; --soft:#f4f9f7; --amber:#b45309;
}
html, body, [class*="css"]{
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
}
.stApp{background:linear-gradient(180deg,#f2f7f5 0%,#f8fbfa 320px,#fbfdfc 100%);}
.block-container{max-width:1180px;padding-top:1.4rem;padding-bottom:3rem;}
section[data-testid="stSidebar"]{background:#ffffff;border-right:1px solid var(--line);}
section[data-testid="stSidebar"] .block-container{padding-top:1.2rem;}

/* 顶部 Hero */
.hero{position:relative;overflow:hidden;padding:30px 34px 26px;border-radius:22px;
  background:radial-gradient(900px 420px at 92% -20%,#1d8a79 0%,transparent 60%),
             linear-gradient(135deg,#06211d 0%,#0d3a32 55%,#115e52 100%);
  color:#f0fdf9;box-shadow:0 18px 44px rgba(7,35,31,.20);margin-bottom:22px;}
.hero::after{content:"";position:absolute;right:-70px;top:-90px;width:260px;height:260px;border-radius:50%;
  border:1px solid rgba(255,255,255,.14);
  box-shadow:0 0 0 38px rgba(255,255,255,.045),0 0 0 80px rgba(255,255,255,.03);pointer-events:none;}
.hero-kicker{display:inline-flex;align-items:center;gap:8px;font-size:12px;letter-spacing:.12em;
  padding:5px 12px;border:1px solid rgba(167,243,208,.35);border-radius:999px;color:#a7f3d0;
  background:rgba(16,185,129,.12);}
.hero-kicker i{width:6px;height:6px;border-radius:50%;background:#34d399;display:inline-block;}
.hero h1{font-size:32px;line-height:1.28;margin:15px 0 9px;font-weight:800;color:#ffffff;letter-spacing:-.01em;}
.hero p{margin:0;max-width:660px;color:#c7e7df;font-size:14.5px;line-height:1.75;}
.hero-stats{display:flex;flex-wrap:wrap;gap:10px;margin-top:20px;position:relative;z-index:1;align-items:center;}
.hero-stat{background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.13);border-radius:12px;padding:9px 15px;min-width:98px;}
.hero-stat b{display:block;font-size:20px;color:#ffffff;line-height:1.25;font-weight:700;}
.hero-stat span{font-size:11.5px;color:#a7d8cd;letter-spacing:.02em;}
.hero-source{display:inline-block;align-self:center;background:rgba(253,230,138,.14);border:1px solid rgba(253,230,138,.35);
  color:#fde68a;border-radius:999px;padding:5px 13px;font-size:12px;white-space:nowrap;}

/* 区块标题 */
.sec-head{margin:4px 0 16px;}
.sec-head h2{font-size:21px;font-weight:750;color:var(--ink);margin:0 0 4px;letter-spacing:-.01em;}
.sec-head p{margin:0;color:var(--muted);font-size:13.5px;line-height:1.6;}
.sec-mini{font-size:12px;font-weight:700;letter-spacing:.1em;color:var(--brand);text-transform:uppercase;margin:18px 0 8px;}

/* 侧边栏 */
.side-brand{display:flex;align-items:center;gap:11px;padding:2px 0 14px;}
.side-logo{width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,#0f766e,#14b8a6);
  color:#fff;font-weight:800;font-size:14px;display:flex;align-items:center;justify-content:center;letter-spacing:.04em;}
.side-brand b{display:block;font-size:14.5px;color:var(--ink);line-height:1.3;}
.side-brand span{font-size:11.5px;color:var(--muted);}
.side-label{font-size:11px;font-weight:700;letter-spacing:.12em;color:#94a3b8;margin:14px 0 4px;}
.side-stat-card{background:var(--soft);border:1px solid var(--line);border-radius:14px;padding:12px 14px;margin-top:10px;}
.side-stat-card .row{display:flex;justify-content:space-between;align-items:center;padding:4px 0;font-size:12.5px;color:#475569;}
.side-stat-card .row b{color:var(--ink);font-size:13px;}
.side-stat-card .src{font-size:11.5px;color:var(--brand);font-weight:600;margin-bottom:4px;}

/* 搜索区 */
.quick-label{font-size:12.5px;color:var(--muted);margin:10px 0 4px;}
div[data-testid="stTextInput"] input{border-radius:12px;border:1px solid #d6e3df;padding:12px 14px;font-size:15px;background:#fff;}
div[data-testid="stTextInput"] input:focus{border-color:#0f766e;box-shadow:0 0 0 3px rgba(15,118,110,.12);}
div[data-testid="stPills"] button{border-radius:999px !important;font-size:12.5px !important;padding:4px 12px !important;}
.result-count{font-size:13.5px;color:var(--muted);margin:16px 0 10px;}
.result-count b{color:var(--ink);}

/* 参考回答卡片 */
.answer-card{background:linear-gradient(135deg,#ecfdf5 0%,#f7fefb 100%);border:1px solid #c6eadf;
  border-radius:16px;padding:16px 20px 14px;margin:14px 0 16px;}
.answer-head{display:flex;align-items:center;gap:8px;font-size:13.5px;font-weight:750;color:#115e52;margin-bottom:8px;}
.answer-dot{width:8px;height:8px;border-radius:50%;background:#14b8a6;display:inline-block;}
.answer-tag{font-size:11px;font-weight:600;color:#0f766e;background:#d1fae5;border-radius:999px;padding:2px 9px;}
.answer-card ul{margin:0;padding-left:0;list-style:none;}
.answer-card li{font-size:14px;line-height:1.85;color:#1f3a35;margin:4px 0;padding-left:2px;}
.answer-card .cite{font-size:11px;font-weight:700;color:#0f766e;background:#ccfbf1;border-radius:5px;padding:1px 6px;margin-right:7px;vertical-align:1px;}
.answer-note{font-size:11.5px;color:#6b8f87;margin-top:9px;border-top:1px dashed #c6eadf;padding-top:8px;}

/* 结果卡片 */
.hit-top{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:2px;}
.hit-rank{display:inline-flex;align-items:center;justify-content:center;min-width:28px;height:24px;padding:0 8px;
  border-radius:7px;background:#0f766e;color:#fff;font-size:12px;font-weight:700;margin-right:9px;}
.hit-score{font-size:12px;font-weight:600;color:#0f766e;background:#e6f6f3;border-radius:999px;padding:3px 10px;white-space:nowrap;}
.hit-title{font-size:16.5px;font-weight:750;color:var(--ink);line-height:1.5;}
.hit-meta{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12.5px;color:var(--muted);margin:7px 0 11px;}
.hit-meta .tag{background:#eef6f4;color:#0f5c53;border-radius:6px;padding:1px 8px;margin-right:4px;font-size:11.5px;}
.snippet{font-size:14.5px;line-height:1.9;color:#25322f;background:#f6faf9;border-left:3px solid #0f766e;
  border-radius:0 10px 10px 0;padding:11px 14px;margin-bottom:4px;}
mark{background:linear-gradient(transparent 38%,#fde68a 38%);color:inherit;padding:0 2px;border-radius:2px;font-weight:600;}
.score-detail{font-size:12px;color:var(--muted);}
.empty-box{background:#fff;border:1px dashed #cbdcd7;border-radius:16px;padding:26px 22px;text-align:center;color:var(--muted);font-size:14px;}

/* 首页功能区 */
.feature-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:8px;}
.feature{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 18px 16px;}
.feature .num{font-size:12px;font-weight:800;color:#0f766e;letter-spacing:.08em;margin-bottom:8px;}
.feature b{display:block;font-size:15px;color:var(--ink);margin-bottom:5px;}
.feature span{font-size:13px;color:var(--muted);line-height:1.7;}

/* 文档库 */
.doc-summary{background:var(--soft);border-left:3px solid #14b8a6;border-radius:0 10px 10px 0;padding:10px 14px;
  font-size:13.5px;color:#334155;line-height:1.75;margin:4px 0 10px;}
.doc-tags{font-size:12px;color:var(--brand);margin:2px 0 10px;}

/* 质量页 */
.flow{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin:6px 0 8px;}
.step{background:#fff;border:1px solid var(--line);border-radius:14px;padding:13px 12px 12px;position:relative;overflow:hidden;}
.step::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:linear-gradient(180deg,#14b8a6,#0f766e);}
.step .idx{font-size:10.5px;font-weight:800;color:#0f766e;letter-spacing:.08em;}
.step b{display:block;font-size:13px;color:var(--ink);margin:4px 0 3px;line-height:1.4;}
.step .tool{font-size:11.5px;color:#0f766e;font-weight:600;margin-bottom:4px;}
.step span{font-size:11.5px;color:var(--muted);line-height:1.55;display:block;}
.metric-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:8px 0 6px;}
.mcard{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;}
.mcard .v{font-size:24px;font-weight:800;color:var(--ink);line-height:1.25;}
.mcard .v small{font-size:12px;font-weight:600;color:var(--muted);margin-left:3px;}
.mcard .l{font-size:12.5px;color:#475569;margin-top:3px;}
.mcard .s{font-size:11.5px;color:#94a3b8;margin-top:2px;}
.panel{background:#fff;border:1px solid var(--line);border-radius:16px;padding:16px 18px;height:100%;}
.panel h4{font-size:13.5px;font-weight:750;color:var(--ink);margin:0 0 12px;}
.bar-row{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:12.5px;}
.bar-row .n{width:92px;color:#475569;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bar-row .track{flex:1;height:8px;background:#edf4f2;border-radius:99px;overflow:hidden;}
.bar-row .fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#14b8a6,#0f766e);}
.bar-row .val{width:52px;text-align:right;color:var(--ink);font-weight:600;white-space:nowrap;}
.vbars{display:flex;align-items:flex-end;gap:10px;height:110px;padding-top:6px;}
.vbar{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;gap:4px;height:100%;}
.vbar .col{width:100%;max-width:46px;border-radius:7px 7px 0 0;background:linear-gradient(180deg,#2dd4bf,#0f766e);min-height:4px;}
.vbar .v{font-size:11.5px;font-weight:700;color:var(--ink);}
.vbar .lab{font-size:11px;color:var(--muted);white-space:nowrap;}
.q-table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden;font-size:13px;}
.q-table th{text-align:left;padding:9px 12px;background:#f1f7f5;color:#334155;font-weight:700;font-size:12px;border-bottom:1px solid var(--line);}
.q-table td{padding:9px 12px;border-bottom:1px solid #eef4f2;color:#334155;vertical-align:top;line-height:1.6;}
.q-table tr:last-child td{border-bottom:none;}
.verdict{border-radius:14px;padding:14px 16px;font-size:13.5px;line-height:1.8;margin-top:8px;}
.verdict.ok{background:#ecfdf5;border:1px solid #a7f3d0;color:#065f46;}
.verdict.warn{background:#fffbeb;border:1px solid #fde68a;color:#92400e;}
.verdict b{display:block;margin-bottom:2px;}

/* 关于页 */
.info-card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 20px;margin-bottom:12px;}
.info-card h4{margin:0 0 8px;font-size:15px;color:var(--ink);}
.info-card p,.info-card li{font-size:13.5px;color:#3f4f4b;line-height:1.85;}
.chain{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:8px 0 4px;}
.chain span{background:#eef6f4;border:1px solid #d5e8e2;color:#0f5c53;border-radius:9px;padding:6px 11px;font-size:12.5px;font-weight:600;}
.chain i{color:#94a3b8;font-style:normal;font-size:12px;}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;font-size:12.5px;background:#0f2a25;color:#d1fae5;border-radius:10px;padding:11px 14px;display:block;overflow-x:auto;line-height:1.7;}

/* 展开器微调 */
div[data-testid="stExpander"]{border-radius:12px;}
div[data-testid="stExpander"] summary{font-size:13.5px;}

@media (max-width: 900px){
  .hero{padding:24px 20px 22px;} .hero h1{font-size:25px;}
  .flow{grid-template-columns:repeat(2,minmax(0,1fr));}
  .metric-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
  .feature-grid{grid-template-columns:1fr;}
  .block-container{padding-left:1rem;padding-right:1rem;}
}
</style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- 工具函数：语料读取
def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_front_matter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def _make_doc_id(seed: str) -> str:
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def _normalize_doc(item: dict[str, Any], default_tags: list[str] | None = None) -> dict[str, Any] | None:
    content = _clean_text(str(item.get("content") or item.get("text") or item.get("markdown") or ""))
    if len(content) < 20:
        return None
    title = str(item.get("title") or item.get("name") or "").strip() or "未命名文档"
    summary = str(item.get("summary") or "").strip()
    if not summary:
        plain = re.sub(r"(?m)^#{1,6}\s+.*$", " ", content)  # 摘要生成先跳过标题行
        plain = re.sub(r"[*`>|]", "", plain)
        plain = re.sub(r"\s+", " ", plain).strip()
        if not plain:
            plain = re.sub(r"\s+", " ", content).strip()
        summary = plain[:72] + ("…" if len(plain) > 72 else "")
    tags = item.get("tags") or default_tags or []
    if isinstance(tags, str):
        tags = [t.strip() for t in re.split(r"[,，/|]", tags) if t.strip()]
    date = str(item.get("date") or "").strip()
    url = str(item.get("url") or "").strip()
    doc_id = str(item.get("id") or item.get("article_id") or _make_doc_id(title + content[:80]))
    return {
        "id": doc_id,
        "title": title,
        "url": url,
        "date": date,
        "summary": summary,
        "tags": [str(t).strip() for t in tags if str(t).strip()][:6],
        "content": content,
    }


@st.cache_data(show_spinner=False)
def load_demo_docs() -> list[dict[str, Any]]:
    try:
        raw = json.loads(DEMO_CORPUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    docs = []
    for item in raw if isinstance(raw, list) else []:
        doc = _normalize_doc(item) if isinstance(item, dict) else None
        if doc:
            docs.append(doc)
    return docs


def load_pipeline_docs() -> list[dict[str, Any]]:
    """读取综合实验产出的 documents.jsonl + markdown/（放在应用根目录时自动生效）。"""
    if not REAL_JSONL_PATH.exists():
        return []
    docs: list[dict[str, Any]] = []
    try:
        lines = REAL_JSONL_PATH.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        content = str(obj.get("content") or "")
        if not content:
            rel = str(obj.get("content_path") or "")
            if rel:
                for cand in (BASE_DIR / rel, DATA_DIR / rel, DATA_DIR / Path(rel).name):
                    if cand.exists():
                        try:
                            content = cand.read_text(encoding="utf-8")
                        except Exception:
                            content = ""
                        if content:
                            break
        content = _strip_front_matter(content)
        obj = dict(obj)
        obj["content"] = content
        obj.setdefault("tags", ["采集数据"])
        doc = _normalize_doc(obj, default_tags=["采集数据"])
        if doc:
            docs.append(doc)
    return docs


def parse_uploaded_docs(files: list[Any]) -> tuple[list[dict[str, Any]], list[str]]:
    docs: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_hashes: set[str] = set()
    for f in files:
        name = f.name
        low = name.lower()
        text = _decode_bytes(f.getvalue())
        if low.endswith((".jsonl", ".json")):
            items: list[Any]
            if low.endswith(".json"):
                try:
                    data = json.loads(text)
                    if isinstance(data, dict):
                        data = data.get("documents") or data.get("docs") or [data]
                    items = data if isinstance(data, list) else []
                except Exception as exc:
                    errors.append(f"{name}：JSON 解析失败（{type(exc).__name__}）")
                    continue
            else:
                items = []
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        items.append(json.loads(line))
                    except Exception:
                        errors.append(f"{name}：存在无法解析的 JSON 行，已跳过")
            skipped = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                doc = _normalize_doc(item, default_tags=["上传语料"])
                if not doc:
                    skipped += 1
                    continue
                h = hashlib.sha1(doc["content"].encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                docs.append(doc)
            if skipped:
                errors.append(f"{name}：{skipped} 条缺少正文（content/text）已跳过")
        elif low.endswith((".md", ".txt", ".markdown")):
            content = _strip_front_matter(_clean_text(text))
            if len(content) < 20:
                errors.append(f"{name}：正文过短，已跳过")
                continue
            title = Path(name).stem
            for line in content.splitlines():
                m = re.match(r"^#\s+(.+)$", line.strip())
                if m:
                    title = m.group(1).strip()
                    break
            doc = _normalize_doc(
                {"title": title, "content": content, "tags": ["上传语料"]},
                default_tags=["上传语料"],
            )
            if not doc:
                continue
            h = hashlib.sha1(doc["content"].encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            docs.append(doc)
        else:
            errors.append(f"{name}：不支持的文件类型")
    # 错误提示去重并保持顺序
    dedup_errors = list(dict.fromkeys(errors))
    return docs, dedup_errors


# ---------------------------------------------------------------- 分块
def split_sections(content: str) -> list[tuple[str, str]]:
    """按 Markdown 的 ## / ### 标题切成小节，没有标题时整篇作为一节。"""
    sections: list[tuple[str, str]] = []
    cur_title = "概述"
    cur_lines: list[str] = []
    for line in content.strip().splitlines():
        m = re.match(r"^#{2,3}\s+(.*)$", line.strip())
        if m:
            if cur_lines and any(x.strip() for x in cur_lines):
                sections.append((cur_title, "\n".join(cur_lines).strip()))
            cur_title = m.group(1).strip()
            cur_lines = [line.strip()]
        else:
            cur_lines.append(line)
    if cur_lines and any(x.strip() for x in cur_lines):
        sections.append((cur_title, "\n".join(cur_lines).strip()))
    return [(t, b) for t, b in sections if b]


def chunk_document(doc: dict[str, Any]) -> list[tuple[str, str]]:
    """语义分块：按标题/段落组织，相邻小节合并打包，过短尾块并入上一块。"""
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0
    first_title = ""

    def flush() -> None:
        nonlocal buf, buf_len, first_title
        if buf:
            chunks.append((first_title or "概述", "\n\n".join(buf)))
            buf = []
            buf_len = 0
            first_title = ""

    sections = split_sections(doc["content"])
    if not sections:
        sections = [("概述", doc["content"])]
    for title, block in sections:
        add_len = len(block) + 2
        if buf and buf_len + add_len > CHUNK_MAX_CHARS:
            flush()
        if not buf:
            first_title = title
        buf.append(block)
        buf_len += add_len
    flush()
    if len(chunks) >= 2 and len(chunks[-1][1]) < CHUNK_MIN_CHARS:
        _, tail = chunks.pop()
        chunks[-1] = (chunks[-1][0], chunks[-1][1] + "\n\n" + tail)
    return chunks


@st.cache_data(show_spinner=False)
def build_chunks(docs_json: str) -> list[dict[str, Any]]:
    docs = json.loads(docs_json)
    chunks: list[dict[str, Any]] = []
    for d in docs:
        parts = chunk_document(d)
        for i, (section, text) in enumerate(parts, 1):
            chunks.append(
                {
                    "chunk_id": f"{d['id']}-{i:02d}",
                    "doc_id": d["id"],
                    "title": d["title"],
                    "url": d.get("url", ""),
                    "date": d.get("date", ""),
                    "summary": d.get("summary", ""),
                    "tags": d.get("tags", []),
                    "section": section,
                    "text": text,
                    "char_len": len(text),
                }
            )
    return chunks


# ---------------------------------------------------------------- 检索模型
_PUNCT_RE = re.compile(r"^[0-9a-zA-Z\u4e00-\u9fff]+$")


@lru_cache(maxsize=8192)
def tokenize(text: str) -> tuple[str, ...]:
    """jieba 精确模式 + 搜索模式切词，过滤停用词与单字噪声。"""
    tokens: list[str] = []
    for w in jieba.cut_for_search(text):
        w = w.strip().lower()
        if not w or w in STOPWORDS or len(w) < 2:
            continue
        if not _PUNCT_RE.match(w):
            continue
        tokens.append(w)
    return tuple(tokens)


class BM25:
    """Okapi BM25，标准实现，参数 k1=1.5、b=0.75。"""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_len = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.doc_len) / self.n_docs if self.n_docs else 1.0
        self.tf = [Counter(d) for d in tokenized_docs]
        df: Counter[str] = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }

    def scores(self, query_tokens: list[str] | tuple[str, ...]) -> np.ndarray:
        result = np.zeros(self.n_docs, dtype=np.float64)
        for i, tf in enumerate(self.tf):
            dl = self.doc_len[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            for term in query_tokens:
                f = tf.get(term, 0)
                if not f:
                    continue
                result[i] += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_norm)
        return result


def char_bigrams(text: str) -> list[str]:
    """字符 2-gram：中文按单字滑窗，英文数字按字符滑窗，去除 URL 与标点。"""
    clean = re.sub(r"https?://\S+", " ", text.lower())
    clean = "".join(
        ch for ch in clean if ("\u4e00" <= ch <= "\u9fff") or ("0" <= ch <= "9") or ("a" <= ch <= "z")
    )
    return [clean[i:i + 2] for i in range(len(clean) - 1)]


class CharTfidf:
    """字符 n-gram TF-IDF 余弦相似度：补充 BM25 对词形变化与未登录词的召回。"""

    def __init__(self, texts: list[str]) -> None:
        self.n_docs = len(texts)
        counter_list = [Counter(char_bigrams(t)) for t in texts]
        df: Counter[str] = Counter()
        for c in counter_list:
            df.update(c.keys())
        self.terms = sorted(df.keys())
        self.vocab = {g: i for i, g in enumerate(self.terms)}
        self.idf = np.array(
            [math.log((1.0 + self.n_docs) / (1.0 + df[g])) + 1.0 for g in self.terms],
            dtype=np.float32,
        )
        mat = np.zeros((self.n_docs, len(self.terms)), dtype=np.float32)
        for row, c in enumerate(counter_list):
            for g, freq in c.items():
                mat[row, self.vocab[g]] = (1.0 + math.log(freq)) * self.idf[self.vocab[g]]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = mat / norms

    def similarity(self, query: str) -> np.ndarray:
        if not self.terms:
            return np.zeros(0, dtype=np.float32)
        q = Counter(char_bigrams(query))
        vec = np.zeros(len(self.terms), dtype=np.float32)
        for g, freq in q.items():
            idx = self.vocab.get(g)
            if idx is not None:
                vec[idx] = (1.0 + math.log(freq)) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return np.zeros(self.n_docs, dtype=np.float32)
        return self.matrix @ (vec / norm)


class Retriever:
    """BM25 + 字符向量的混合检索器（含字段提权与多实体覆盖重排）。"""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.search_texts: list[str] = []
        self.title_tokens: list[set[str]] = []
        self.tag_tokens: list[set[str]] = []
        for c in chunks:
            tags = " ".join(c.get("tags") or [])
            # 标题重复两次做字段加权：标题命中比正文命中更能代表主题相关
            self.search_texts.append(f"{c['title']} {c['title']} {c['section']} {tags} {c['text']}")
            self.title_tokens.append(set(tokenize(c["title"])))
            self.tag_tokens.append(set(tokenize(tags)))
        tokenized = [list(tokenize(t)) for t in self.search_texts]
        self.bm25 = BM25(tokenized)
        self.vec = CharTfidf(self.search_texts)
        # 具名实体词表：取自带英文/数字的标签（工具名、协议名等），用于对比类问题的多实体覆盖重排
        self.entity_vocab: set[str] = set()
        for c in chunks:
            for tag in c.get("tags") or []:
                if re.search(r"[A-Za-z0-9]", str(tag)):
                    self.entity_vocab.update(tokenize(str(tag)))

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict[str, Any]]:
        if not self.chunks or not query.strip():
            return []
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))
        vec_scores = self.vec.similarity(query)

        bm25_max = float(bm25_scores.max()) if len(bm25_scores) else 0.0
        bm25_norm = bm25_scores / bm25_max if bm25_max > 0 else np.zeros_like(bm25_scores)
        vec_norm = np.clip(vec_scores, 0.0, 1.0)

        # 标题 / 标签命中提权：查询词出现在标题或标签里，说明主题高度相关
        q_lower = query.lower()
        boost = np.zeros(len(self.chunks), dtype=np.float64)
        for i, c in enumerate(self.chunks):
            title_lower = c["title"].lower()
            hit = 0.0
            for tok in q_tokens:
                if tok in self.title_tokens[i]:
                    hit += 0.10
                elif tok in self.tag_tokens[i]:
                    hit += 0.05
            if c["title"].lower() in q_lower:
                hit += 0.10
            boost[i] = min(hit, 0.25)

        if mode == "bm25":
            scores = bm25_norm + boost
        elif mode == "vec":
            scores = vec_norm + boost
        else:
            scores = 0.60 * bm25_norm + 0.40 * vec_norm + boost

        order = [int(i) for i in np.argsort(-scores) if float(scores[int(i)]) > 1e-4]

        # 多实体覆盖重排：问题里同时提到多个工具（如「Crawl4AI 和 Firecrawl 有什么区别」）时，
        # 保证每个被提及的实体都有一段代表片段优先入选，避免单个实体霸榜。
        entity_tokens = [t for t in dict.fromkeys(q_tokens) if t in self.entity_vocab]
        if len(entity_tokens) >= 2 and order:
            max_score = float(scores[order[0]]) or 1.0
            head: list[int] = []
            for tok in entity_tokens:
                best_idx, best_score = None, -1.0
                for i in order:
                    if tok in self.tag_tokens[i] and float(scores[i]) > best_score:
                        best_idx, best_score = i, float(scores[i])
                if (
                    best_idx is not None
                    and best_score >= 0.30 * max_score
                    and best_idx not in head
                ):
                    head.append(best_idx)
            head = [i for i in head if i in order][:top_k]
            head.sort(key=lambda i: -float(scores[i]))
            order = head + [i for i in order if i not in head]

        results: list[dict[str, Any]] = []
        for idx in order[:top_k]:
            chunk = dict(self.chunks[idx])
            chunk["score"] = round(float(scores[idx]), 4)
            chunk["bm25_score"] = round(float(bm25_norm[idx]), 4)
            chunk["vec_score"] = round(float(vec_norm[idx]), 4)
            results.append(chunk)
        return results


def corpus_signature(docs_json: str) -> str:
    return hashlib.sha1(docs_json.encode("utf-8")).hexdigest()[:16]


@st.cache_resource(show_spinner=False)
def get_retriever(signature: str, chunks_json: str) -> Retriever:
    return Retriever(json.loads(chunks_json))


# ---------------------------------------------------------------- 展示辅助
def make_snippet(text: str, query: str, max_len: int = 185) -> str:
    clean = re.sub(r"```.*?```", " ", text, flags=re.S)
    clean = re.sub(r"`([^`]*)`", r"\1", clean)
    clean = re.sub(r"^#{1,6}\s*", "", clean, flags=re.M)
    clean = clean.replace("**", "").replace("__", "")
    clean = re.sub(r"\s+", " ", clean).strip()

    terms: list[str] = []
    for tok in tokenize(query):
        if len(tok) >= 2 and tok not in terms:
            terms.append(tok)
    raw_q = query.strip()
    if 2 <= len(raw_q) <= 36:
        terms.append(raw_q)
    terms = sorted({t for t in terms if t}, key=len, reverse=True)

    lower = clean.lower()
    positions = [lower.find(t.lower()) for t in terms]
    positions = [p for p in positions if p >= 0]
    if positions:
        pos = min(positions)
        start = max(0, min(pos - 42, max(0, len(clean) - max_len)))
    else:
        start = 0
    snippet = clean[start:start + max_len]
    if start > 0:
        snippet = "…" + snippet
    if start + max_len < len(clean):
        snippet = snippet + "…"

    escaped = html.escape(snippet)
    if terms:
        pattern = re.compile("|".join(re.escape(html.escape(t)) for t in terms), re.I)
        escaped = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped)
    return escaped


def build_reference_answer(hits: list[dict[str, Any]], query: str, max_sentences: int = 3) -> list[tuple[str, int]]:
    """从命中的片段里挑与问题词重合度最高的原句，生成带引用编号的抽取式回答。"""
    q_tokens = set(tokenize(query))
    picked: list[tuple[str, int]] = []
    seen: set[str] = set()
    for rank, hit in enumerate(hits[:3], 1):
        text = re.sub(r"^#{1,6}\s*", "", hit["text"], flags=re.M)
        text = text.replace("**", "").replace("`", "")
        lines = re.sub(r"^\s*[-*]\s*", "", text, flags=re.M)
        sentences = re.split(r"(?<=[。！？!?])|\n+", lines)
        scored: list[tuple[int, int, str]] = []
        for order, sent in enumerate(sentences):
            sent = sent.strip()
            if len(sent) < 14 or len(sent) > 150:
                continue
            overlap = sum(1 for t in tokenize(sent) if t in q_tokens)
            scored.append((overlap, -order, sent))
        scored.sort(reverse=True)
        taken = 0
        for overlap, _, sent in scored:
            if taken >= 2 or len(picked) >= max_sentences:
                break
            if overlap <= 0 and picked:
                continue
            key = sent[:40]
            if key in seen:
                continue
            seen.add(key)
            picked.append((sent, rank))
            taken += 1
        if len(picked) >= max_sentences:
            break
    return picked[:max_sentences]


def compute_metrics(docs: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(docs)
    contents = [d["content"] for d in docs]
    char_counts = [len(c) for c in contents]
    field_desc = [("title", "标题"), ("url", "链接"), ("date", "日期"), ("summary", "摘要")]
    completeness: list[tuple[str, float]] = []
    for key, label in field_desc:
        filled = sum(1 for d in docs if str(d.get(key) or "").strip())
        completeness.append((label, round(filled / n * 100, 1) if n else 0.0))

    content_hashes = [hashlib.sha1(c.strip().encode("utf-8")).hexdigest() for c in contents]
    title_hashes = [hashlib.sha1(d["title"].strip().encode("utf-8")).hexdigest() for d in docs]
    dup_content = n - len(set(content_hashes))
    dup_title = n - len(set(title_hashes))

    html_docs = sum(1 for c in contents if re.search(r"</?[a-zA-Z][^>]*>", c))
    noise_hits = sum(sum(c.count(k) for k in NOISE_KEYWORDS) for c in contents)
    short_docs = sum(1 for c in char_counts if c < 300)

    chunk_lens = [c["char_len"] for c in chunks]
    short_chunks = sum(1 for l in chunk_lens if l < 80)

    return {
        "n_docs": n,
        "n_chunks": len(chunks),
        "total_chars": sum(char_counts),
        "avg_chars": round(sum(char_counts) / n) if n else 0,
        "min_chars": min(char_counts) if char_counts else 0,
        "max_chars": max(char_counts) if char_counts else 0,
        "avg_chunk": round(sum(chunk_lens) / len(chunk_lens)) if chunk_lens else 0,
        "max_chunk": max(chunk_lens) if chunk_lens else 0,
        "min_chunk": min(chunk_lens) if chunk_lens else 0,
        "completeness": completeness,
        "min_completeness": min((v for _, v in completeness), default=0.0),
        "dup_content": dup_content,
        "dup_title": dup_title,
        "html_docs": html_docs,
        "noise_hits": noise_hits,
        "short_docs": short_docs,
        "short_chunks": short_chunks,
        "dup_rate": round(dup_content / n * 100, 1) if n else 0.0,
        "chunk_lens": chunk_lens,
        "content_chars": char_counts,
    }


def render_section_head(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="sec-head"><h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def render_bars(items: list[tuple[str, float, str]], max_val: float | None = None) -> str:
    """items: [(标签, 数值, 显示文本)]，生成横向进度条 HTML。"""
    if not items:
        return '<div class="score-detail">暂无数据</div>'
    top = max_val if max_val is not None else max((v for _, v, _ in items), default=1)
    top = top if top > 0 else 1
    rows = []
    for label, val, display in items:
        width = max(2.0, min(100.0, val / top * 100.0))
        rows.append(
            f'<div class="bar-row"><span class="n" title="{html.escape(label)}">{html.escape(label)}</span>'
            f'<div class="track"><div class="fill" style="width:{width:.1f}%"></div></div>'
            f'<span class="val">{html.escape(display)}</span></div>'
        )
    return "".join(rows)


def render_vbars(items: list[tuple[str, int]]) -> str:
    if not items:
        return '<div class="score-detail">暂无数据</div>'
    top = max((v for _, v in items), default=1) or 1
    cols = []
    for label, val in items:
        height = 8 + int(88 * val / top)
        cols.append(
            f'<div class="vbar"><span class="v">{val}</span>'
            f'<div class="col" style="height:{height}%"></div>'
            f'<span class="lab">{html.escape(label)}</span></div>'
        )
    return f'<div class="vbars">{"".join(cols)}</div>'


# ---------------------------------------------------------------- 侧边栏
def render_sidebar_header() -> None:
    st.sidebar.markdown(
        '<div class="side-brand"><div class="side-logo">AI</div>'
        '<div><b>爬虫工具知识库</b><span>实验 4 · Streamlit Web 应用</span></div></div>',
        unsafe_allow_html=True,
    )


def render_hero(docs: list[dict[str, Any]], chunks: list[dict[str, Any]], source_label: str) -> None:
    tag_count = len({t for d in docs for t in d.get("tags") or []})
    avg_chunk = round(sum(c["char_len"] for c in chunks) / len(chunks)) if chunks else 0
    st.markdown(
        '<div class="hero">'
        '<div class="hero-kicker"><i></i>实验 4 · Streamlit Community Cloud</div>'
        "<h1>AI 爬虫工具动态 · 智能知识库</h1>"
        "<p>围绕 Crawl4AI、Firecrawl、ScrapeGraphAI、EasySpider 等工具，"
        "提供语义分块检索、来源溯源与语料质量分析。让采集来的网页，变成可查询、可验证的知识。</p>"
        '<div class="hero-stats">'
        f'<div class="hero-stat"><b>{len(docs)}</b><span>文档 / 篇</span></div>'
        f'<div class="hero-stat"><b>{len(chunks)}</b><span>语义分块 / 块</span></div>'
        f'<div class="hero-stat"><b>{tag_count}</b><span>覆盖标签</span></div>'
        f'<div class="hero-stat"><b>{avg_chunk}</b><span>平均块长 / 字</span></div>'
        f'<span class="hero-source">{html.escape(source_label)}</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- 页面：知识检索
def render_search_home(docs: list[dict[str, Any]], chunks: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    st.markdown(
        '<div class="feature-grid">'
        '<div class="feature"><div class="num">01</div><b>混合检索</b>'
        "<span>BM25 关键词检索与字符 n-gram TF-IDF 向量检索按 6:4 加权融合，"
        "既命中专业术语，也照顾口语化提问。</span></div>"
        '<div class="feature"><div class="num">02</div><b>来源可溯</b>'
        "<span>每个片段都保留文档标题、小节、日期、标签与原文链接，"
        "可直接下钻到完整段落，回答不凭空产生。</span></div>"
        '<div class="feature"><div class="num">03</div><b>质量可量化</b>'
        "<span>从字段完整率、重复度、残留 HTML 与分块长度分布等维度，"
        "实时给出语料质量评估与结论。</span></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sec-mini">语料库速览</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="metric-grid">'
        f'<div class="mcard"><div class="v">{metrics["n_docs"]}<small>篇</small></div><div class="l">文档总数</div><div class="s">覆盖标题、日期、摘要与链接</div></div>'
        f'<div class="mcard"><div class="v">{metrics["n_chunks"]}<small>块</small></div><div class="l">语义分块</div><div class="s">平均 {metrics["avg_chunk"]} 字 / 块</div></div>'
        f'<div class="mcard"><div class="v">{metrics["total_chars"]}<small>字</small></div><div class="l">正文总量</div><div class="s">平均 {metrics["avg_chars"]} 字 / 篇</div></div>'
        f'<div class="mcard"><div class="v">{metrics["dup_rate"]}<small>%</small></div><div class="l">内容重复率</div><div class="s">按正文哈希统计</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"当前语料共 {len(docs)} 篇文档、{len(chunks)} 个语义块。"
        "点击上方示例问题，或在搜索框输入关键词（支持工具名、技术术语与自然语言提问）。"
    )


def render_search_page(
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    retriever: Retriever,
    metrics: dict[str, Any],
    top_k: int,
    mode: str,
) -> None:
    render_section_head(
        "知识检索",
        "混合检索：BM25 关键词 + 字符 n-gram 向量余弦，支持片段高亮、来源溯源与抽取式参考回答。",
    )

    def _apply_example() -> None:
        picked = st.session_state.get("example_pills")
        if picked:
            st.session_state["query_box"] = picked

    q_val = st.text_input(
        "输入你的问题",
        key="query_box",
        placeholder="输入问题或关键词，例如：Crawl4AI 和 Firecrawl 有什么区别？",
        label_visibility="collapsed",
    )
    st.markdown('<div class="quick-label">试试这些问题</div>', unsafe_allow_html=True)
    st.pills(
        "示例问题",
        EXAMPLE_QUERIES,
        selection_mode="single",
        key="example_pills",
        on_change=_apply_example,
        label_visibility="collapsed",
    )

    query = (q_val or "").strip()
    if not query:
        render_search_home(docs, chunks, metrics)
        return

    t0 = time.perf_counter()
    hits = retriever.search(query, top_k=top_k, mode=mode)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if not hits:
        st.markdown(
            '<div class="empty-box">没有找到与当前问题匹配的片段。<br>'
            "可以换一个更具体的说法（如工具名 Crawl4AI、ScrapeGraphAI），"
            "或把检索方式切换为「混合检索」。</div>",
            unsafe_allow_html=True,
        )
        return

    hit_docs = {h["doc_id"] for h in hits}
    st.markdown(
        f'<div class="result-count">共命中 <b>{len(hits)}</b> 个片段，来自 <b>{len(hit_docs)}</b> 篇文档'
        f" · 耗时 {elapsed_ms:.1f} ms · {MODE_LABELS.get(mode, mode)}</div>",
        unsafe_allow_html=True,
    )

    answer_items = build_reference_answer(hits, query)
    if answer_items:
        lis = "".join(
            f'<li><span class="cite">[{rank}]</span>{html.escape(sent)}</li>'
            for sent, rank in answer_items
        )
        st.markdown(
            '<div class="answer-card">'
            '<div class="answer-head"><span class="answer-dot"></span>参考回答'
            '<span class="answer-tag">抽取式摘要</span></div>'
            f"<ul>{lis}</ul>"
            '<div class="answer-note">由检索片段中的原文语句抽取拼接而成，未调用外部大模型；'
            "编号对应下方结果卡片，请以引用来源为准。</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    for rank, hit in enumerate(hits, 1):
        tags_html = "".join(
            f'<span class="tag">{html.escape(t)}</span>' for t in (hit.get("tags") or [])[:4]
        )
        date_text = hit.get("date") or "无日期"
        snippet = make_snippet(hit["text"], query)
        with st.container(border=True):
            st.markdown(
                '<div class="hit-top">'
                f'<div><span class="hit-rank">#{rank}</span></div>'
                f'<span class="hit-score">相关度 {hit["score"]:.2f}</span>'
                "</div>"
                f'<div class="hit-title">{html.escape(hit["title"])}</div>'
                f'<div class="hit-meta"><span>{html.escape(date_text)}</span>'
                f"<span>{html.escape(hit.get('section') or '概述')}</span>"
                f"<span>{hit['char_len']} 字</span>{tags_html}</div>"
                f'<div class="snippet">{snippet}</div>',
                unsafe_allow_html=True,
            )
            with st.expander("查看完整片段与检索得分"):
                st.markdown(hit["text"])
                st.markdown(
                    f'<div class="score-detail">综合得分 {hit["score"]:.3f} = '
                    f'BM25 归一化 {hit["bm25_score"]:.3f} × 0.6 + 字符向量余弦 {hit["vec_score"]:.3f} × 0.4 + 标题/标签提权'
                    "</div>",
                    unsafe_allow_html=True,
                )
                meta_bits = [f"文档 ID：{hit['doc_id']}", f"分块 ID：{hit['chunk_id']}"]
                st.caption(" · ".join(meta_bits))
                if hit.get("url"):
                    st.markdown(f"[打开来源页面]({hit['url']})")


# ---------------------------------------------------------------- 页面：文档库
def render_library_page(
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> None:
    render_section_head(
        "文档库",
        "浏览当前加载的全部语料；支持按标签筛选、关键词过滤与排序，展开即可阅读 Markdown 全文。",
    )
    all_tags = sorted({t for d in docs for t in d.get("tags") or []})
    c1, c2, c3 = st.columns([2.2, 2.2, 1.4])
    with c1:
        selected_tags = st.multiselect("按标签筛选", all_tags, default=[], placeholder="选择标签（可多选）")
    with c2:
        keyword = st.text_input("关键词过滤", placeholder="按标题 / 摘要 / 正文过滤").strip()
    with c3:
        sort_by = st.selectbox(
            "排序方式",
            ["日期（新→旧）", "日期（旧→新）", "字数（多→少）", "字数（少→多）"],
        )

    filtered = list(docs)
    if selected_tags:
        filtered = [d for d in filtered if set(selected_tags) & set(d.get("tags") or [])]
    if keyword:
        kw = keyword.lower()
        filtered = [
            d
            for d in filtered
            if kw in d["title"].lower()
            or kw in d["summary"].lower()
            or kw in d["content"].lower()
        ]

    if sort_by == "日期（新→旧）":
        filtered.sort(key=lambda d: d.get("date") or "", reverse=True)
    elif sort_by == "日期（旧→新）":
        filtered.sort(key=lambda d: d.get("date") or "")
    elif sort_by == "字数（多→少）":
        filtered.sort(key=lambda d: len(d["content"]), reverse=True)
    else:
        filtered.sort(key=lambda d: len(d["content"]))

    chunk_count = Counter(c["doc_id"] for c in chunks)
    total_chars = sum(len(d["content"]) for d in filtered)
    st.markdown(
        f'<div class="result-count">筛选结果 <b>{len(filtered)}</b> 篇 · 正文合计 <b>{total_chars}</b> 字</div>',
        unsafe_allow_html=True,
    )

    if not filtered:
        st.markdown('<div class="empty-box">没有符合条件的文档，请调整筛选条件。</div>', unsafe_allow_html=True)
        return

    for doc in filtered:
        date_text = doc.get("date") or "无日期"
        chars = len(doc["content"])
        n_chunks = chunk_count.get(doc["id"], 0)
        label = f"{doc['title']} · {date_text} · {chars} 字 / {n_chunks} 块"
        with st.expander(label):
            st.markdown(f'<div class="doc-summary">{html.escape(doc["summary"])}</div>', unsafe_allow_html=True)
            tags_text = " · ".join(f"#{t}" for t in doc.get("tags") or [])
            st.markdown(f'<div class="doc-tags">{html.escape(tags_text)}</div>', unsafe_allow_html=True)
            if doc.get("url"):
                st.markdown(f"[查看来源链接]({doc['url']})")
            st.divider()
            st.markdown(doc["content"])


# ---------------------------------------------------------------- 页面：数据管道与质量
def render_pipeline_page(
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    metrics: dict[str, Any],
    source_label: str,
) -> None:
    render_section_head(
        "数据管道与质量",
        "六个环节串成可复现的数据生产线；下方指标基于当前语料实时计算，随语料切换自动更新。",
    )

    steps = [
        ("01", "列表采集", "EasySpider", "可视化配置列表页规则，导出标题与详情页链接 CSV"),
        ("02", "正文清洗", "Crawl4AI + 异步抓取", "浏览器渲染、内容剪枝、噪声行清理，统一转 Markdown"),
        ("03", "结构化提取", "ScrapeGraphAI + Prompt", "大模型按自然语言 Prompt 抽取标题 / 日期 / 摘要"),
        ("04", "合并落地", "documents.jsonl + markdown/", "按稳定 ID 合并元数据与正文，一行一篇、一篇一文件"),
        ("05", "质量报告", "自动统计", "总条数、字段缺失率、重复度、字数与噪声检测"),
        ("06", "语义分块", "Embedding 向量化", "按标题与段落分块、相邻重叠，写入向量索引供检索"),
    ]
    steps_html = "".join(
        f'<div class="step"><div class="idx">STEP {idx}</div><b>{title}</b>'
        f'<div class="tool">{tool}</div><span>{desc}</span></div>'
        for idx, title, tool, desc in steps
    )
    st.markdown(f'<div class="flow">{steps_html}</div>', unsafe_allow_html=True)
    if source_label == "内置示例语料":
        st.caption(
            "当前指标针对应用内置的示例语料计算；将综合实验产出的 documents.jsonl 与 markdown/ "
            "放入应用根目录后，会自动切换为真实采集数据并重新统计。"
        )
    else:
        st.caption(f"当前指标基于：{source_label}。")

    st.markdown('<div class="sec-mini">核心指标</div>', unsafe_allow_html=True)
    completeness_values = [v for _, v in metrics["completeness"]]
    completeness_avg = round(sum(completeness_values) / len(completeness_values), 1) if completeness_values else 0.0
    issues = []
    if metrics["n_docs"] < 20:
        issues.append(f"文档总数 {metrics['n_docs']} 篇，低于 20 篇的建议下限")
    if metrics["min_completeness"] < 100:
        issues.append(f"{sum(1 for v in completeness_values if v < 100)} 个关键字段存在缺失")
    if metrics["dup_content"] > 0 or metrics["dup_title"] > 0:
        issues.append(f"发现 {metrics['dup_content']} 篇正文重复、{metrics['dup_title']} 篇标题重复")
    if metrics["html_docs"] > 0 or metrics["noise_hits"] > 0:
        issues.append(f"残留 HTML {metrics['html_docs']} 篇、噪声关键词 {metrics['noise_hits']} 处")
    if metrics["short_docs"] > 0 or metrics["short_chunks"] > 0:
        issues.append(f"过短文档 {metrics['short_docs']} 篇、过短分块 {metrics['short_chunks']} 个")

    st.markdown(
        '<div class="metric-grid">'
        f'<div class="mcard"><div class="v">{metrics["n_docs"]}<small>篇</small></div><div class="l">文档总数</div><div class="s">目标：不低于 20 篇</div></div>'
        f'<div class="mcard"><div class="v">{metrics["n_chunks"]}<small>块</small></div><div class="l">语义分块数</div><div class="s">最长 {metrics["max_chunk"]} 字 · 最短 {metrics["min_chunk"]} 字</div></div>'
        f'<div class="mcard"><div class="v">{metrics["avg_chars"]}<small>字</small></div><div class="l">平均正文长度</div><div class="s">范围 {metrics["min_chars"]} – {metrics["max_chars"]} 字</div></div>'
        f'<div class="mcard"><div class="v">{completeness_avg}<small>%</small></div><div class="l">关键字段完整率</div><div class="s">标题 / 链接 / 日期 / 摘要</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="metric-grid">'
        f'<div class="mcard"><div class="v">{metrics["dup_rate"]}<small>%</small></div><div class="l">正文重复率</div><div class="s">重复 {metrics["dup_content"]} 篇 · 标题重复 {metrics["dup_title"]} 篇</div></div>'
        f'<div class="mcard"><div class="v">{metrics["html_docs"]}<small>篇</small></div><div class="l">残留 HTML 标签</div><div class="s">噪声关键词命中 {metrics["noise_hits"]} 处</div></div>'
        f'<div class="mcard"><div class="v">{metrics["short_docs"]}<small>篇</small></div><div class="l">过短文档告警</div><div class="s">阈值：正文少于 300 字</div></div>'
        f'<div class="mcard"><div class="v">{metrics["short_chunks"]}<small>块</small></div><div class="l">碎块告警</div><div class="s">阈值：分块少于 80 字</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-mini">分布与明细</div>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 1.0])

    with left:
        comp_items = [(label, val, f"{val:.0f}%") for label, val in metrics["completeness"]]
        st.markdown(
            '<div class="panel"><h4>关键字段完整率</h4>'
            + render_bars(comp_items, max_val=100.0)
            + '<div style="font-size:11.5px;color:#94a3b8;margin-top:10px;">'
            "统计标题、来源链接、发布日期、摘要四项元数据的非空比例。"
            "</div></div>",
            unsafe_allow_html=True,
        )

    with right:
        lens = metrics["chunk_lens"]
        bins = [("<100", 0, 100), ("100–199", 100, 200), ("200–299", 200, 300), ("300–399", 300, 400), ("400+", 400, 10 ** 9)]
        dist = [(label, sum(1 for l in lens if lo <= l < hi)) for label, lo, hi in bins]
        st.markdown(
            '<div class="panel"><h4>分块长度分布（字）</h4>'
            + render_vbars(dist)
            + '<div style="font-size:11.5px;color:#94a3b8;margin-top:10px;">'
            f"共 {len(lens)} 块，平均 {metrics['avg_chunk']} 字；按语义小节合并打包，避免按固定字符硬截断。"
            "</div></div>",
            unsafe_allow_html=True,
        )

    # 发布月份分布与标签分布
    c_left, c_right = st.columns([1.05, 1.0])
    with c_left:
        months = Counter((d.get("date") or "未知")[:7] for d in docs if d.get("date"))
        month_items = [(m, cnt) for m, cnt in sorted(months.items())]
        st.markdown(
            '<div class="panel"><h4>文档发布日期分布（按月）</h4>'
            + render_vbars(month_items)
            + "</div>",
            unsafe_allow_html=True,
        )
    with c_right:
        tag_counter = Counter(t for d in docs for t in d.get("tags") or [])
        tag_items = [(t, cnt) for t, cnt in tag_counter.most_common(8)]
        st.markdown(
            '<div class="panel"><h4>高频标签 Top 8</h4>'
            + render_bars([(t, cnt, f"{cnt} 篇") for t, cnt in tag_items])
            + "</div>",
            unsafe_allow_html=True,
        )

    # 质量评估明细表
    comp_min = metrics["min_completeness"]
    q_rows = [
        ("文档总数", "documents 条数", f"{metrics['n_docs']} 篇", "达标" if metrics["n_docs"] >= 20 else "偏少（建议 ≥ 20 篇）", metrics["n_docs"] >= 20),
        ("字段完整率", "四项元数据非空占比", f"最低 {comp_min:.0f}%", "完整" if comp_min >= 100 else "存在缺失字段", comp_min >= 100),
        ("重复度", "正文 / 标题 SHA-1 哈希去重", f"正文 {metrics['dup_content']} · 标题 {metrics['dup_title']}", "无重复" if metrics["dup_content"] == 0 and metrics["dup_title"] == 0 else "存在重复", metrics["dup_content"] == 0 and metrics["dup_title"] == 0),
        ("残留噪声", "HTML 标签与噪声关键词检测", f"HTML {metrics['html_docs']} 篇 · 关键词 {metrics['noise_hits']} 处", "干净" if metrics["html_docs"] == 0 and metrics["noise_hits"] == 0 else "需清洗", metrics["html_docs"] == 0 and metrics["noise_hits"] == 0),
        ("长度预警", "正文 < 300 字 / 分块 < 80 字", f"短文档 {metrics['short_docs']} · 碎块 {metrics['short_chunks']}", "正常" if metrics["short_chunks"] == 0 and metrics["short_docs"] == 0 else "存在过短内容", metrics["short_chunks"] == 0 and metrics["short_docs"] == 0),
    ]
    rows_html = "".join(
        f"<tr><td><b>{name}</b></td><td>{how}</td><td>{value}</td>"
        f'<td><span style="color:{"#0f766e" if ok else "#b45309"};font-weight:600;">{verdict}</span></td></tr>'
        for name, how, value, verdict, ok in q_rows
    )
    st.markdown(
        '<div class="sec-mini">质量评估明细</div>'
        '<table class="q-table"><thead><tr><th>指标</th><th>计算方式</th><th>当前值</th><th>判定</th></tr></thead>'
        f"<tbody>{rows_html}</tbody></table>",
        unsafe_allow_html=True,
    )

    if not issues:
        verdict_html = (
            '<div class="verdict ok"><b>质量结论：通过，可直接进入向量检索</b>'
            f"当前语料共 {metrics['n_docs']} 篇、{metrics['n_chunks']} 个语义块，"
            "关键字段完整、无重复内容、未检出残留 HTML 与噪声关键词，分块长度分布合理。</div>"
        )
    else:
        verdict_html = (
            '<div class="verdict warn"><b>质量结论：存在待改进项</b>'
            + "；".join(html.escape(x) for x in issues)
            + "。建议在清洗与字段抽取环节修复后重新入库。</div>"
        )
    st.markdown(f'<div style="margin-top:12px;">{verdict_html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 页面：关于应用
def render_about_page(docs: list[dict[str, Any]], chunks: list[dict[str, Any]], source_label: str) -> None:
    render_section_head(
        "关于应用",
        "实验 4：使用 Streamlit 构建 Web 应用，并通过 GitHub 部署到 Streamlit Community Cloud。",
    )
    left, right = st.columns([1.12, 1.0])

    with left:
        st.markdown(
            '<div class="info-card">'
            "<h4>实验要求与实现</h4>"
            "<p><b>任务要求：</b>使用 Streamlit 构建一个 Web 应用，并通过 GitHub 部署到 "
            "Streamlit Community Cloud 上，提交最终的域名即可。</p>"
            "<p><b>本应用：</b>「AI 爬虫工具动态 · 智能知识库」——把综合实验的 RAG 数据管道成果"
            "做成一个可公开访问的检索与质量分析应用。</p>"
            "<ul>"
            "<li>知识检索：BM25 关键词 + 字符 n-gram TF-IDF 向量余弦的混合检索，支持片段高亮、"
            "抽取式参考回答与来源溯源；</li>"
            "<li>文档库：标签筛选、关键词过滤、多字段排序与 Markdown 全文阅读；</li>"
            "<li>数据管道与质量：六环节管道展示，实时统计完整率、重复度、噪声与分块分布；</li>"
            "<li>自定义语料：侧边栏上传 .jsonl / .md / .txt，或放置真实采集结果自动切换。</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="info-card">'
            "<h4>技术栈</h4>"
            "<ul>"
            "<li>界面与交互：Streamlit 1.69，自定义 CSS 主题与响应式布局；</li>"
            "<li>检索：jieba 中文分词 + 自实现 Okapi BM25 + NumPy 字符 n-gram TF-IDF；</li>"
            "<li>数据：Pandas / NumPy，纯本地计算，不依赖外部 API Key 与付费服务；</li>"
            "<li>部署：GitHub 仓库 + Streamlit Community Cloud，推送即自动重新部署。</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            '<div class="info-card">'
            "<h4>部署链路</h4>"
            '<div class="chain"><span>本地开发</span><i>→</i><span>git push</span><i>→</i>'
            "<span>GitHub 仓库</span><i>→</i><span>Streamlit Community Cloud</span>"
            "<i>→</i><span>*.streamlit.app</span></div>"
            "<p style=\"margin-top:8px;\">Streamlit Community Cloud 直接读取仓库中的 "
            "<code>app.py</code> 与 <code>requirements.txt</code>，安装依赖并启动应用，"
            "每次向默认分支推送代码后自动重新部署。</p>"
            '<span class="mono">pip install -r requirements.txt<br>streamlit run app.py</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="info-card">'
            "<h4>如何替换为真实采集语料</h4>"
            "<p><b>方式一（应用内上传）：</b>在侧边栏「上传自定义语料」中上传 .jsonl"
            "（每行一个 JSON，含 <code>title</code> 与 <code>content</code> 字段）或 .md / .txt 文件。</p>"
            "<p><b>方式二（随仓库部署）：</b>把综合实验产出的 <code>documents.jsonl</code> 与 "
            "<code>markdown/</code> 目录复制到应用根目录（与 <code>app.py</code> 同级），"
            "提交并推送后应用会自动识别真实语料。</p>"
            f"<p style=\"color:#64748b;font-size:12.5px;\">当前数据来源：{html.escape(source_label)}"
            f"（{len(docs)} 篇文档 / {len(chunks)} 个分块）。内置示例语料依据各工具公开资料整理，"
            "仅用于演示检索与质量分析流程。</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    with st.expander("常见问题：检索结果是如何产生的？"):
        st.markdown(
            "1. **语义分块**：按 Markdown 的 `##` 标题与自然段切分小节，相邻小节合并打包到约 420 字以内，"
            "少于 90 字的尾块并入上一块，避免碎块；\n"
            "2. **关键词检索**：使用 jieba 分词后建立 BM25 倒排统计，衡量查询词与片段的词频匹配度；\n"
            "3. **向量检索**：把文本转成字符 2-gram 的 TF-IDF 稀疏向量，计算余弦相似度，"
            "弥补分词边界与未登录词带来的漏召回；\n"
            "4. **融合与提权**：混合模式按 BM25 0.6 + 向量 0.4 加权，查询词命中标题或标签时额外提权；\n"
            "5. **参考回答**：从 Top 3 片段中挑选与问题词重合度最高的原句，带引用编号拼接展示，"
            "不调用外部大模型，因此不会编造内容。"
        )
    with st.expander("常见问题：为什么没有接入大模型生成答案？"):
        st.markdown(
            "实验 4 的考核点是 Web 应用构建与公网部署。公开部署环境不应包含个人 API Key，"
            "而纯本地检索可以在免费实例上零成本、稳定运行。抽取式摘要保留了原文措辞与引用编号，"
            "便于核查；如需生成式回答，可在部署平台的 Secrets 中配置大模型 Key，"
            "并将 Top-K 片段拼入 Prompt 即可扩展。"
        )
    with st.expander("常见问题：部署到 Streamlit Community Cloud 的步骤"):
        st.markdown(
            "1. 在 GitHub 新建公开仓库，把本目录的 `app.py`、`requirements.txt`、`data/`、"
            "`.streamlit/` 推送到默认分支；\n"
            "2. 打开 [share.streamlit.io](https://share.streamlit.io)，使用 GitHub 账号登录并授权；\n"
            "3. 点击 **Create app**，选择仓库、分支与入口文件 `app.py`，点击 **Deploy**；\n"
            "4. 等待依赖安装完成，应用会获得形如 `https://<名称>.streamlit.app` 的公网域名；\n"
            "5. 之后每次 `git push`，云端应用会自动重新部署。"
        )

    st.caption("AI 爬虫工具动态 · 智能知识库 —— 实验 4 交付应用")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    inject_css()
    render_sidebar_header()

    with st.sidebar:
        page = st.radio("页面导航", NAV_PAGES, key="nav_page", label_visibility="collapsed")

        top_k = 5
        mode = "hybrid"
        if page == PAGE_SEARCH:
            st.markdown('<div class="side-label">检索设置</div>', unsafe_allow_html=True)
            top_k = st.slider("返回片段数", min_value=3, max_value=10, value=5, step=1, key="top_k")
            mode_label = st.selectbox(
                "检索方式",
                [MODE_LABELS["hybrid"], MODE_LABELS["bm25"], MODE_LABELS["vec"]],
                index=0,
                key="mode_label",
            )
            mode = next((k for k, v in MODE_LABELS.items() if v == mode_label), "hybrid")

        st.markdown('<div class="side-label">语料管理</div>', unsafe_allow_html=True)
        with st.expander("上传自定义语料", expanded=False):
            files = st.file_uploader(
                "支持 .jsonl / .json / .md / .txt",
                type=["jsonl", "json", "md", "txt"],
                accept_multiple_files=True,
                key="corpus_uploader",
            )
            uploaded_docs: list[dict[str, Any]] = []
            upload_errors: list[str] = []
            if files:
                uploaded_docs, upload_errors = parse_uploaded_docs(files)
                if uploaded_docs:
                    st.caption(f"已解析 {len(uploaded_docs)} 篇上传语料")
                for err in upload_errors[:3]:
                    st.caption(f"提示：{err}")
                if len(upload_errors) > 3:
                    st.caption(f"另有 {len(upload_errors) - 3} 条提示未显示")

                def _clear_uploads() -> None:
                    st.session_state.pop("corpus_uploader", None)

                st.button("清除上传，恢复默认语料", key="clear_upload", on_click=_clear_uploads)
            else:
                st.caption("不上传时使用内置示例语料或根目录的真实采集结果。")

    # 语料优先级：用户上传 > 根目录真实采集结果 > 内置示例语料
    if uploaded_docs:
        docs, source_label = uploaded_docs, "上传语料"
    else:
        real_docs = load_pipeline_docs()
        if real_docs:
            docs, source_label = real_docs, "真实采集语料"
        else:
            docs, source_label = load_demo_docs(), "内置示例语料"

    docs_json = json.dumps(docs, ensure_ascii=False)
    chunks = build_chunks(docs_json)
    metrics = compute_metrics(docs, chunks)
    signature = corpus_signature(docs_json)
    retriever = get_retriever(signature, json.dumps(chunks, ensure_ascii=False))

    with st.sidebar:
        st.markdown(
            '<div class="side-stat-card">'
            f'<div class="src">数据来源：{html.escape(source_label)}</div>'
            f'<div class="row"><span>文档总数</span><b>{len(docs)} 篇</b></div>'
            f'<div class="row"><span>语义分块</span><b>{len(chunks)} 块</b></div>'
            f'<div class="row"><span>正文总量</span><b>{metrics["total_chars"]} 字</b></div>'
            f'<div class="row"><span>平均块长</span><b>{metrics["avg_chunk"]} 字</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption("AI 爬虫工具动态 · 智能知识库 | 实验 4")

    render_hero(docs, chunks, source_label)

    if not docs:
        st.warning("当前没有可用语料，请上传语料文件或恢复默认示例语料。")
        return

    if page == PAGE_SEARCH:
        render_search_page(docs, chunks, retriever, metrics, top_k, mode)
    elif page == PAGE_LIBRARY:
        render_library_page(docs, chunks)
    elif page == PAGE_PIPELINE:
        render_pipeline_page(docs, chunks, metrics, source_label)
    else:
        render_about_page(docs, chunks, source_label)


if __name__ == "__main__":
    main()
