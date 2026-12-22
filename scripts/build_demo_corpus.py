"""生成演示语料 data/demo_corpus.json。

说明：内置语料为围绕「AI 爬虫工具动态」主题整理的示例文档（依据各工具公开资料编写），
仅用于演示检索与知识库功能。正式提交《Python 数据采集与处理》综合实验时，
可用项目真实产出的 documents.jsonl 与 markdown/ 替换，也可在应用侧边栏直接上传。
"""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "demo_corpus.json"

DOCS = [
    {
        "id": "crawl4ai-llm-crawler",
        "title": "Crawl4AI：面向大模型的异步开源爬虫框架",
        "url": "https://docs.crawl4ai.com/",
        "date": "2026-11-18",
        "summary": "Crawl4AI 用 AsyncWebCrawler 把网页转成 LLM 友好的 Markdown，内置正文剪枝、结构化抽取与深度爬取。",
        "tags": ["Crawl4AI", "开源", "异步抓取", "Markdown"],
        "content": """## 工具定位

Crawl4AI 是面向大语言模型应用的开源 Python 爬虫框架，核心目标是低成本地把网页转换成干净、结构化的 Markdown，直接用于 RAG 语料库与模型训练数据。它基于浏览器自动化引擎，可以处理由 JavaScript 动态渲染的页面。

## 核心能力

- 异步并发：AsyncWebCrawler 原生支持 async/await，可以在单进程内并发抓取多个 URL。
- Markdown 生成：DefaultMarkdownGenerator 把页面 DOM 转换成 Markdown，并可通过 content_filter 输出剪枝后的 fit_markdown。
- 内容剪枝：PruningContentFilter 依据文本密度与节点权重去掉导航栏、侧边栏和页脚；也可以使用 BM25ContentFilter 按关键词只保留相关内容。
- 结构化抽取：支持 CSS、XPath 选择器抽取字段，也可以对接大模型做结构化输出。
- 深度爬取：支持按深度与 URL 规则遍历站内链接。

## 使用方式

安装 `pip install crawl4ai` 后执行 `crawl4ai-setup` 初始化浏览器内核。调用时先创建 BrowserConfig 配置 headless、user_agent，再创建 CrawlerRunConfig 配置缓存模式、超时与 markdown_generator，最后用 `async with AsyncWebCrawler(...)` 逐条抓取。

## 注意事项与局限

动态页面需要配置等待条件，否则拿到的可能只是骨架屏。强登录态或验证码站点需要额外处理。批量抓取建议加随机延时并控制并发，遵守目标站点的 robots.txt。""",
    },
    {
        "id": "firecrawl-api",
        "title": "Firecrawl：把整站转成 LLM 可用数据的抓取 API",
        "url": "https://docs.firecrawl.dev/",
        "date": "2026-11-26",
        "summary": "Firecrawl 提供 scrape、crawl、map、search、extract 等接口，自动渲染 JS 并把网页转成干净的 Markdown 或结构化 JSON。",
        "tags": ["Firecrawl", "商业API", "Markdown", "爬取API"],
        "content": """## 工具定位

Firecrawl 是面向大模型应用的网页抓取 API 服务，主打开箱即用：输入一个 URL，返回干净的 Markdown、HTML 或结构化 JSON，省去自建浏览器集群与反爬处理的成本。

## 核心接口

- scrape：抓取单个 URL 并返回 Markdown、HTML 或截图。
- crawl：从入口 URL 出发，按规则爬取整站并异步返回结果。
- map：快速列出一个站点下的全部 URL，便于先发现再定向抓取。
- search：先做网页搜索，再对结果页面抓取并返回 Markdown。
- extract：用自然语言或 JSON Schema 从页面中抽取结构化字段。

## 技术特点

底层自动完成 JavaScript 渲染、页面滚动、代理轮换与反爬对抗，也支持解析 PDF、DOCX 等文档。接口提供缓存策略与批量任务能力，返回内容带有来源链接，方便接入 RAG 管道或 AI Agent。

## 局限与适用场景

按调用量计费，大规模长期采集成本不低；数据需要经过第三方服务，涉及合规与隐私时要评估。它适合快速验证、Agent 联网工具和中小规模内容采集，深度定制清洗规则或需要完全离线时仍建议自建。""",
    },
    {
        "id": "scrapegraphai-prompt-extract",
        "title": "ScrapeGraphAI：用自然语言 Prompt 驱动的 LLM 抽取框架",
        "url": "https://github.com/ScrapeGraphAI/Scrapegraph-ai",
        "date": "2026-11-08",
        "summary": "ScrapeGraphAI 把抓取流程抽象成图，用户用自然语言描述目标字段，由大模型从页面中抽取标准 JSON。",
        "tags": ["ScrapeGraphAI", "LLM抽取", "自然语言Prompt", "JSON"],
        "content": """## 工具定位

ScrapeGraphAI 是一个开源的 Python 抓取库，理念是「用 Prompt 代替选择器」：开发者不再手写 CSS 或 XPath，而是用自然语言说明想要哪些字段，由大模型阅读页面内容后输出 JSON。

## 工作原理

它把任务拆成多个图节点：抓取节点负责获取页面 HTML，解析节点把页面压缩成模型可读的文本，生成节点负责构造抽取 Prompt 并调用模型，最后返回结构化结果。常见入口有 SmartScraperGraph（单页抽取）、SearchGraph（搜索后抽取）和 ScriptCreatorGraph（生成抓取脚本）。

## 配置与使用

通过 graph_config 指定大模型与参数，可接入 OpenAI 兼容接口、Ollama 本地模型等，需要配置 API Key 或本地模型地址。Prompt 中应明确要求「只返回 JSON、不要解释文字」，并约定字段名、类型以及找不到时填 null。

## 实践建议与局限

模型输出存在波动，必须做 JSON 容错解析与失败重试，并把原始页面文本落盘方便复核。复杂页面可先用 Crawl4AI 转成干净 Markdown 再交给大模型。它适合课程实验和中小规模抽取，超大规模批量任务更适合规则选择器。""",
    },
    {
        "id": "easyspider-visual",
        "title": "EasySpider：无需编程的可视化网页采集器",
        "url": "https://github.com/naiboWang/EasySpider",
        "date": "2026-10-30",
        "summary": "EasySpider 通过图形界面点选网页元素设计采集流程，支持翻页、循环、表单输入与流程图导出，适合快速完成列表数据采集。",
        "tags": ["EasySpider", "无代码", "可视化", "列表采集"],
        "content": """## 工具定位

EasySpider 是一款开源的可视化网页数据采集工具，面向不会写代码的用户。在图形界面里像日常浏览网页一样点选需要的数据，就能生成采集任务并导出 CSV、JSON 或 Excel。

## 主要特性

- 可视化点选：在界面上框选标题、链接、价格等字段，自动生成定位规则。
- 流程设计：支持循环、翻页、点击、输入、下拉选择以及条件分支，可把复杂采集过程画成流程图。
- 批量执行：可以按 URL 列表批量运行，也能用命令行在无人值守模式下定时抓取。
- 任务导出：设计好的任务可以导出为 JSON 流程图文件，方便分享与复现。

## 使用流程

打开目标站点，输入入口网址后进入元素选择模式，依次指定容器与字段；随后添加翻页或滚动加载规则并试运行。确认结果无误后导出数据，任务本身可保存为流程图 JSON 一并提交。

## 适用与局限

适合快速采集资讯列表、商品列表等结构固定的页面，入门门槛极低。遇到强验证码、复杂登录态或需要精细并发控制时能力有限，这类场景通常转向代码级框架。""",
    },
    {
        "id": "playwright-mcp",
        "title": "Playwright 与 Playwright MCP：浏览器自动化的两种用法",
        "url": "https://github.com/microsoft/playwright-mcp",
        "date": "2026-12-02",
        "summary": "Playwright 负责稳定的浏览器自动化；Playwright MCP 把浏览器能力通过 MCP 协议暴露给大模型，让 Agent 直接操作网页。",
        "tags": ["Playwright", "MCP", "浏览器自动化", "AI Agent"],
        "content": """## 工具定位

Playwright 是微软开源的浏览器自动化工具，支持 Chromium、Firefox 与 WebKit，广泛用于自动化测试、页面截图和动态页面抓取。Playwright MCP 则是在其之上实现的 Model Context Protocol 服务器，把浏览器操作能力标准化地提供给大模型。

## Playwright 能做什么

它支持自动等待元素就绪、监听网络请求、拦截资源、多标签页与多上下文，还能模拟不同设备。相比 Selenium，它的 API 更简洁，速度与稳定性也更好，是处理动态渲染页面的主力方案之一。

## Playwright MCP 是什么

MCP 是连接大模型与外部工具的开放协议。Playwright MCP 启动一个浏览器后，把当前页面的无障碍树快照交给模型，模型据此决定点击、输入、跳转或截图等动作。它主要依赖页面结构而非纯视觉识别，因此比截屏方案更省 token、定位也更准确。

## 使用场景与注意事项

它适合让 AI Agent 完成表单填写、后台操作和探索式点击，也方便调试页面。但由于每一步都要调用模型推理，速度较慢、成本较高，不适合大规模批量采集；高频确定性任务仍应使用普通 Playwright 脚本或专用爬虫框架。""",
    },
    {
        "id": "browser-use-agent",
        "title": "Browser Use：让大模型像人一样操作浏览器的开源 Agent",
        "url": "https://github.com/browser-use/browser-use",
        "date": "2026-12-05",
        "summary": "Browser Use 把浏览器控制能力封装成 Agent 工具，大模型根据页面 DOM 信息规划并执行点击、输入、滚动等操作。",
        "tags": ["Browser Use", "AI Agent", "浏览器自动化", "开源"],
        "content": """## 工具定位

Browser Use 是 2025 年走红的开源浏览器 Agent 框架，目标是让大模型直接操作浏览器完成任务：在网页上搜索、点击链接、填写表单、读取页面内容，并给出最终结果。

## 工作原理

它基于浏览器自动化库驱动真实浏览器，先把页面中可交互的元素提取成带编号的列表，再把任务目标与元素信息一起交给大模型，由模型决定下一步操作。执行后重新观察页面，循环往复直到任务结束，同时支持视觉截图辅助理解页面。

## 典型用途

适合开放式、步骤不确定的网页任务，例如跨网站比价、自动填写多步表单、探索性收集信息，以及作为 Agent 的网页操作工具。

## 局限与分工

每一步都需要调用大模型，速度慢、token 成本高，页面复杂时还容易迷路或误点，稳定性需要人工兜底。因此它不适合确定性的批量采集任务：批量列表采集交给 Scrapy 或 EasySpider，正文清洗交给 Crawl4AI，而 Browser Use 更适合需要理解与决策的交互场景。""",
    },
    {
        "id": "scrapy-playwright",
        "title": "Scrapy：成熟异步爬虫框架与动态渲染的结合方案",
        "url": "https://scrapy.org/",
        "date": "2026-10-22",
        "summary": "Scrapy 以异步调度、中间件和 Item Pipeline 支撑大规模采集，配合 scrapy-playwright 或 Splash 可处理 JS 渲染页面。",
        "tags": ["Scrapy", "爬虫框架", "动态渲染", "工程化"],
        "content": """## 工具定位

Scrapy 是 Python 生态中最经典的爬虫框架，基于异步事件循环实现高并发调度，适合规则明确、规模较大的结构化数据采集。

## 架构组件

- 引擎：协调调度器、下载器与爬虫之间的数据流。
- 调度器：对请求去重、排队并控制优先级。
- 下载器与中间件：负责发送请求，可在中间件里统一设置请求头、代理、重试与限速策略。
- Spider：编写解析规则，把页面解析成结构化数据与新请求。
- Item Pipeline：负责数据清洗、校验、去重与落库。

## 动态渲染集成

Scrapy 默认只拿到静态 HTML。通过 scrapy-playwright 可以指定某些请求走真实浏览器渲染，再返回渲染后的页面；也可以接入 Splash 服务。配置时应对不需要渲染的请求关闭浏览器，避免资源浪费。

## 优点与适用场景

它吞吐高、扩展性好、工程化成熟，适合几十万级以上的规则化采集。学习曲线相对陡峭，浏览器渲染资源消耗大，因此更常用于中大型生产项目而不是一次性小任务。""",
    },
    {
        "id": "jina-reader",
        "title": "Jina Reader：给 URL 加个前缀就能得到干净 Markdown",
        "url": "https://jina.ai/reader/",
        "date": "2026-11-12",
        "summary": "Jina Reader 提供 r.jina.ai 接口，只需在 URL 前拼接前缀即可返回适合 LLM 阅读的 Markdown，支持标题层级、链接与图片处理。",
        "tags": ["Jina Reader", "Markdown", "网页转文本", "API"],
        "content": """## 工具定位

Jina Reader 是一个把网页转成 LLM 友好文本的在线服务。最简用法是在任意 URL 前拼接 `https://r.jina.ai/`，直接请求就能拿到清洗后的 Markdown。

## 使用方式

基础请求无需代码，浏览器访问 `https://r.jina.ai/目标网址` 即可；也可以通过 API Key 提高调用额度。请求头可以控制返回格式、超时、是否缓存以及是否保留链接等，返回内容带标题层级，并自动去掉大部分导航与广告。

## 适用场景

适合快速原型验证、把单篇网页喂给大模型、为 RAG 临时补充内容。例如在问答系统里，用户贴出一个链接，可以先用 Reader 转成 Markdown 再放进上下文。

## 局限

免费额度有限，响应速度和稳定性受服务端影响；返回内容的清洗策略由平台决定，难以针对特定站点做精细规则。大规模批量采集或需要深度定制时，应该使用 Crawl4AI、Firecrawl 或自建 Playwright 管道。""",
    },
    {
        "id": "apify-crawlee",
        "title": "Apify 与 Crawlee：工程化采集的云平台与开源库",
        "url": "https://crawlee.dev/",
        "date": "2026-11-30",
        "summary": "Crawlee 是 Apify 开源的 Node.js 爬虫库，内置请求队列、指纹伪装和代理管理；Apify 平台提供托管运行与现成 Actor。",
        "tags": ["Apify", "Crawlee", "云平台", "反爬"],
        "content": """## 工具定位

Apify 是一个云端网页抓取与自动化平台，Crawlee 则是它开源的 Node.js 爬虫库。两者关系类似「托管平台 + 核心框架」，既可以在本地用 Crawlee 写爬虫，也可以部署到 Apify 云端运行。

## Crawlee 的特性

它内置 RequestQueue 请求队列、自动并发伸缩、SessionPool 会话池、代理轮换与浏览器指纹管理，支持 Cheerio 轻量抓取和 Playwright、Puppeteer 浏览器渲染两种模式，对反爬有一定对抗能力。

## Apify 平台的能力

平台提供现成的 Actor 市场，许多常见站点已有开箱即用的采集器；运行环境托管在云端，支持定时任务、数据集存储与 API 调用，抓到的数据可以直接导出或通过接口消费。

## 计费与适用

适合没有自建运维团队、需要快速上线稳定采集任务的团队，也方便把爬虫作为服务对外提供。按使用量计费，长期大规模使用成本较高；个人学习阶段用 Crawl4AI 或 Scrapy 更轻量。""",
    },
    {
        "id": "diffbot-knowledge-graph",
        "title": "Diffbot：基于计算机视觉与知识图谱的抽取 API",
        "url": "https://www.diffbot.com/",
        "date": "2026-10-15",
        "summary": "Diffbot 用视觉识别与机器学习自动判断页面类型并抽取正文、商品、文章等结构化字段，同时维护大规模知识图谱。",
        "tags": ["Diffbot", "商业API", "知识图谱", "结构化抽取"],
        "content": """## 工具定位

Diffbot 是较早提供自动网页结构化抽取的商业服务。它的思路不是为每个网站写规则，而是通过视觉识别与机器学习模型自动判断页面类型，再抽取标准化字段。

## 核心产品

- Article API：自动识别文章正文、作者、发布时间与配图。
- Product API：从商品详情页抽取名称、价格、规格与评价。
- Discussion API：解析论坛和评论页的讨论结构。
- Knowledge Graph：基于长期抓取积累的实体知识图谱，提供公司与人物等实体数据。

## 技术特点

它维护了全球范围的分布式抓取网络，可以按需重新访问网站获取最新页面；抽取规则由模型统一维护，对改版有一定适应性，不依赖用户配置选择器。

## 适用与成本

适合企业级商业情报、电商监控和竞品分析，能省去大量规则维护工作。缺点是按量付费价格较高，中文站点的抽取准确率需要实际验证，且数据需经过第三方服务，国内访问与合规都要提前评估。""",
    },
    {
        "id": "tavily-exa-search-api",
        "title": "Exa 与 Tavily：为 AI Agent 设计的搜索与内容获取 API",
        "url": "https://tavily.com/",
        "date": "2026-12-10",
        "summary": "Tavily 与 Exa 把网页搜索、正文提取和答案生成打包成 API，返回结构化结果与来源链接，是 Agent 联网检索的常用组件。",
        "tags": ["Tavily", "Exa", "搜索API", "AI Agent"],
        "content": """## 工具定位

Tavily 与 Exa 都是面向大模型和 AI Agent 的搜索 API，和传统搜索引擎的区别在于：它们直接返回清洗过的页面正文与来源链接，方便模型直接引用，而不是让用户逐个点开蓝色链接。

## Tavily 的能力

Tavily 定位为 AI Agent 的搜索工具，提供 search、extract、crawl 等接口。一次搜索就能返回相关性排序、正文片段和综合答案，支持按域名白名单或黑名单过滤，也支持只抓取指定 URL 的内容，接入 RAG 与 Agent 框架很方便。

## Exa 的能力

Exa 走的是语义搜索路线，底层使用向量嵌入理解查询意图，可以做「找一个和某页面相似的网站」「按描述找公司」这类检索，并提供全文获取接口。

## 对比与注意事项

两者都按调用量计费，适合用来做检索增强中的「发现召回」环节，也就是先找到相关页面，再交给 Crawl4AI 或 Firecrawl 做深度抓取。它们返回的摘要和答案仍可能出错，生产环境需要保留来源链接并做人工或规则核查。""",
    },
    {
        "id": "tool-selection-guide",
        "title": "AI 爬虫工具怎么选：五类方案横向对比与选型建议",
        "url": "https://github.com/topics/web-scraping",
        "date": "2026-12-15",
        "summary": "从无代码可视化、规则爬虫框架、批量转换工具、LLM 抽取框架到浏览器 Agent，五类 AI 爬虫工具各有适用边界。",
        "tags": ["选型", "对比", "爬虫工具", "趋势"],
        "content": """## 五类方案全景

当前网页采集工具大致可以分为五类，各自解决的问题不同：

1. 无代码可视化工具（EasySpider）：点选页面即可出数据，适合快速完成结构固定的列表采集。
2. 工程化爬虫框架（Scrapy、Crawlee）：吞吐高、可控性强，适合中大规模、规则明确的采集。
3. 抓取与转换 API（Firecrawl、Jina Reader、Diffbot）：上手最快，按量付费，适合快速验证和 Agent 接入。
4. 开源转换清洗框架（Crawl4AI）：专注把页面转成干净 Markdown，是 RAG 语料管道里的常用组件。
5. LLM 抽取与 Agent（ScrapeGraphAI、Browser Use、Playwright MCP）：能理解自然语言与复杂页面，但成本高、延迟大、稳定性依赖模型。

## 选型五个维度

- 规模：单页或几十页选 API 与可视化工具，百万级必须用 Scrapy 或 Crawlee 这类框架。
- 页面类型：静态页面直接用 requests 或 Scrapy；动态渲染用 Playwright、Crawl4AI；需要交互操作的才考虑 Agent。
- 团队技能：无编程基础优先 EasySpider，有 Python 基础可从 Crawl4AI 或 Scrapy 入手。
- 预算：API 按量计费，大规模长期使用通常自建更划算。
- 合规要求：涉及敏感数据或出境时要评估数据边界，优先官方 API 与授权数据源。

## 组合使用才是常态

实际项目很少只用一种工具：常见组合是 EasySpider 采列表链接，Crawl4AI 清洗正文，ScrapeGraphAI 做结构化抽取，最后用 Embedding 模型建向量库供问答检索。选型时不必追求单一最强工具，而应关注环节之间的衔接和可复现性。""",
    },
    {
        "id": "rag-corpus-engineering",
        "title": "RAG 语料工程：从网页清洗到语义分块与向量检索",
        "url": "https://www.elastic.co/what-is/retrieval-augmented-generation",
        "date": "2026-12-18",
        "summary": "高质量 RAG 的关键在上游语料：正文去噪、按结构语义分块、向量化入库和可量化的质量评估缺一不可。",
        "tags": ["RAG", "分块", "Embedding", "质量评估"],
        "content": """## 正文清洗与去噪

网页原始 HTML 里混着导航栏、侧边栏、广告位、推荐位和页脚。如果直接切片入库，检索结果往往被这些噪声占据。常见做法是用正文提取算法按文本密度与节点权重剪枝，再配合规则删除残留的噪声行，最终统一成干净的 Markdown。

## 结构化与字段补齐

仅有正文还不够，还需要标题、发布日期、摘要和来源链接等元数据。可以调用大模型按固定 Prompt 抽取这些字段并统一格式化为 JSONL，每行一个完整对象，方便下游筛选与溯源。

## 语义分块

分块质量直接决定检索效果。应优先按 Markdown 标题层级或自然段落切分，禁止按固定字符数硬截断。单块通常控制在 300 到 500 字，过短的碎片并入相邻块，相邻块之间保留约 10% 到 20% 的重叠，避免语义在边界处被切断。

## 向量化与检索

用中文友好的 Embedding 模型把文本块编码成向量并归一化，存入 FAISS、Milvus 等向量库。检索阶段可以使用 BM25 关键词检索与向量语义检索的混合方案，再按排名融合，能同时兼顾术语命中与语义相近。

## 质量评估指标

可量化的指标包括：文档总条数、关键字段缺失率、标题与正文哈希重复率、残留 HTML 标签数与过短内容预警。把这些指标自动化产出报告，才能在语料进入向量库前发现质量问题。""",
    },
    {
        "id": "compliance-robots",
        "title": "爬虫合规与反爬应对：频率控制、robots.txt 与数据边界",
        "url": "https://www.robotstxt.org/",
        "date": "2026-12-12",
        "summary": "采集前先看 robots.txt，控制并发与随机延时，只采公开数据、不绕过登录与验证码，是爬虫工程的基本底线。",
        "tags": ["合规", "robots.txt", "频率控制", "反爬"],
        "content": """## robots.txt 规范

robots.txt 是网站告诉爬虫哪些路径可以抓取的约定，通常放在站点根目录。它通过 User-agent、Disallow、Allow 和 Crawl-delay 等指令声明规则，Python 标准库 urllib.robotparser 可以解析并判断某个地址是否允许抓取。

## 频率控制策略

即便站点允许抓取，也应主动控制请求节奏：单次请求之间加入随机延时，例如 1.5 到 4 秒；并发数不宜过高，一般控制在个位数；遇到限流码时进行指数退避重试，并避开网站访问高峰。抓取结果应本地缓存，避免重复请求同一页面。

## 常见反爬机制

网站常见的防护手段包括校验 User-Agent、按 IP 限流、弹出验证码、要求登录态以及分析访问行为指纹。合理的应对方式是降低频率、使用官方开放接口与数据合作渠道、遵守站点规则，而不是使用对抗性手段强行绕过验证码或登录。

## 法律与伦理边界

采集应当只针对公开信息，不收集个人信息和敏感数据，不绕过技术保护措施，不干扰网站正常运行。我国《网络安全法》《数据安全法》《个人信息保护法》都对数据收集与使用作出规定，同时也要尊重网站的著作权与用户协议。合规的做法是：在项目文档与 README 中写明采集范围、频率控制策略，并声明数据仅用于课程学习与研究。""",
    },
    {
        "id": "ai-crawler-trends-2026",
        "title": "2026 年 AI 爬虫趋势：MCP 协议、Agent 化与合规化",
        "url": "https://github.com/topics/ai-crawler",
        "date": "2026-12-20",
        "summary": "AI 爬虫正从固定选择器走向 Agent 与 MCP 协议驱动，同时版权与合规压力上升，推动确定性工具与大模型能力走向混合架构。",
        "tags": ["趋势", "MCP", "AI Agent", "合规"],
        "content": """## 从选择器到自然语言

传统爬虫依赖人工编写 CSS 或 XPath 选择器，一旦页面改版就失效。大模型加入后，开发者可以用自然语言描述想要的字段，由模型理解页面结构并抽取，ScrapeGraphAI 等框架就是这一方向的代表。

## MCP 协议带来标准化

Model Context Protocol 正在成为连接 AI 与外部工具的通用标准。Playwright MCP、Firecrawl MCP 等服务让大模型可以直接调用浏览器和抓取能力，Agent 无需为每个工具单独写集成代码，这大幅降低了构建联网 Agent 的门槛。

## 生产环境仍是混合架构

尽管 Agent 很热，但生产系统普遍采用混合架构：用确定性强的工具负责批量抓取与渲染（Playwright、Scrapy、Crawl4AI），用大模型负责抽取规则生成、字段理解与异常处理。这样既保证吞吐与成本，也保留了对复杂页面的适应能力。

## 合规化压力上升

随着版权诉讼和数据监管增多，网站对 AI 爬虫的限制越来越严格。官方 API、授权数据和公开数据集变得更受青睐，遵守 robots.txt、控制抓取频率、声明数据用途已成为行业共识。

## 语料质量比数量更重要

RAG 应用普及后，评价爬虫的指标从「抓了多少」转向「语料多干净、检索多准确」。去噪、去重、语义分块与可量化的质量报告，正在成为数据采集流程中的标准环节。""",
    },
    {
        "id": "zenrows-scrapingbee",
        "title": "ZenRows 与 ScrapingBee：托管式反爬抓取 API 怎么选",
        "url": "https://www.zenrows.com/",
        "date": "2026-11-05",
        "summary": "ZenRows 与 ScrapingBee 把无头浏览器、代理轮换与反爬处理托管成 API，适合不想自建浏览器集群的团队。",
        "tags": ["ZenRows", "ScrapingBee", "商业API", "反爬"],
        "content": """## 工具定位

ZenRows 和 ScrapingBee 都是托管式网页抓取 API：开发者只需要发一个 HTTP 请求并传入目标网址，服务端自动完成浏览器渲染、代理轮换、请求头伪装与常见反爬处理，直接返回 HTML 或 JSON 结果。

## 核心能力

- ZenRows：提供通用抓取接口，可开启 JavaScript 渲染、优质代理、截图与结构化返回；内置自动解析与反检测策略，适合页面改版频繁的目标站点。
- ScrapingBee：支持 JS 渲染、优质住宅代理、自定义请求头与截图，提供多步骤抓取脚本能力，接口风格简单直观。

## 计费与成本

两者都按调用次数或积分计费，开启 JS 渲染、优质代理或截图会消耗更多额度。大规模采集前应先用免费额度做小样本测试，统计目标站点的成功率与单页成本，再把结果缓存到本地，避免重复付费抓取同一页面。

## 合规与适用场景

适合没有运维团队、目标站点反爬较强、需要快速拿到数据的场景。使用时仍应遵守目标站点的服务条款与 robots.txt，不抓取登录后的私密数据；涉及敏感数据出境时，需要评估第三方托管带来的合规风险。""",
    },
    {
        "id": "serpapi-search-api",
        "title": "SerpApi 与 SearchApi：搜索引擎结果页（SERP）采集 API",
        "url": "https://serpapi.com/",
        "date": "2026-11-22",
        "summary": "SerpApi 等 SERP API 通过稳定通道返回结构化搜索结果，免去自己维护验证码与代理池，适合 SEO 监控与市场调研。",
        "tags": ["SerpApi", "SearchApi", "SERP", "搜索数据"],
        "content": """## 工具定位

搜索引擎结果页采集通常面临验证码、IP 封禁与页面结构频繁变化等问题。SerpApi、SearchApi 这类服务把搜索请求代理到受控通道，直接返回解析好的 JSON 结构化结果，省去维护代理池与解析规则的精力。

## 返回内容

常见字段包括自然搜索结果（标题、链接、摘要）、广告位、相关搜索、知识图谱卡片，以及新闻、图片、购物、地图等垂直搜索结果。多数服务同时支持 Google、Bing、百度等不同搜索引擎与地区参数。

## 使用方式与计费

调用方式为 REST API，按搜索次数计费，通常提供一定量的免费额度。接入时把关键词、地区、语言、时间范围等参数写入请求，结果可直接写入数据库或表格，再按需二次抓取目标页面正文。

## 适用场景与注意事项

适合 SEO 排名监控、品牌舆情、市场调研和 AI Agent 的联网检索。需要注意：搜索结果是动态变化的，历史数据应自行留档；同时要遵守搜索引擎与数据来源的条款，控制调用频率，并区分广告与自然结果。""",
    },
    {
        "id": "rendering-optimization",
        "title": "动态页面抓取优化：等待策略、并发控制与资源拦截",
        "url": "https://playwright.dev/docs/best-practices",
        "date": "2026-10-28",
        "summary": "动态页面抓取慢且容易失败，关键在于显式等待、拦截无关资源、控制并发与缓存结果，而不是盲目增加超时。",
        "tags": ["Playwright", "动态渲染", "性能优化", "工程实践"],
        "content": """## 为什么动态抓取又慢又容易失败

无头浏览器需要加载脚本、样式、图片与字体，再执行前端渲染逻辑。很多页面还使用懒加载和骨架屏，如果只等页面加载完成事件，拿到的可能仍是空壳。盲目使用固定长延时既拖慢速度，又不能保证内容出现。

## 等待策略

应优先基于条件等待：等待目标元素出现在 DOM 中、等待某个网络响应返回，或等待网络空闲。为每一步设置合理超时并捕获超时异常，失败时保存页面截图与 HTML 便于排查。骨架屏站点要等待真实内容的选择器，而不是容器骨架。

## 资源拦截

抓取正文时通常不需要图片、字体、媒体文件与统计脚本。通过路由拦截直接中止这些请求，可以显著减少流量与渲染时间。但要注意部分站点依赖样式或脚本懒加载正文，拦截后需实际验证正文是否仍然完整。

## 并发、重试与缓存

并发数建议控制在个位数，同一域名保持随机延时，失败请求按指数退避重试。已经抓取成功的页面按 URL 哈希落盘缓存，重跑时跳过；浏览器实例尽量复用上下文，避免每条请求都重新启动。最后把成功率、平均耗时与超时原因记录到日志，便于发现问题。""",
    },
    {
        "id": "readability-extraction",
        "title": "网页正文抽取算法：Readability、文本密度与混合剪枝",
        "url": "https://github.com/mozilla/readability",
        "date": "2026-10-18",
        "summary": "正文抽取决定语料质量：从 Readability 的语义评分到文本密度剪枝，再到规则与大模型结合的混合清洗。",
        "tags": ["正文抽取", "Readability", "内容剪枝", "清洗"],
        "content": """## 为什么需要正文抽取

资讯页面除了文章正文，还包含导航栏、侧边栏、推荐位、广告、评论区与页脚。如果直接保存整个页面，向量化后这些模板噪声会稀释正文语义，导致检索命中导航文字而不是核心内容。

## Readability 的思路

Readability 是经典的正文抽取算法：先给所有段落按文本长度、标点数量、链接密度与语义标签打分，找到最可能承载正文的容器节点，再移除广告、脚本与低分节点，输出干净的正文 HTML 或纯文本。

## 文本密度与链接密度

文本密度剪枝不依赖特定站点规则，而是按节点内文字长度与链接占比判断：链接密度高的区域通常是导航或推荐列表，文字很少的节点多是按钮或广告标签。设定阈值即可批量去除这类噪声，Crawl4AI 的剪枝过滤器就采用了类似思想。

## 规则与大模型的混合清洗

规则剪枝速度快、成本低、确定性好，适合做第一层兜底；大模型可以理解复杂页面结构，但调用成本高、结果有波动。推荐流程是先用算法剪枝与规则去噪，再用大模型处理少数疑难页面。

## 如何评估清洗效果

可以统计残留 HTML 标签数量、噪声关键词命中数、正文长度分布以及人工抽样结果。把剪枝前后字符数差值与噪声残留率写进质量报告，才能证明清洗步骤确实生效，而不是形同虚设。""",
    },
    {
        "id": "vector-db-selection",
        "title": "向量数据库选型：FAISS、Chroma、Milvus 与 pgvector",
        "url": "https://github.com/facebookresearch/faiss",
        "date": "2026-11-15",
        "summary": "RAG 的向量存储从本地轻量到生产集群各有选择：FAISS、Chroma、Milvus 与 pgvector 的适用场景对比。",
        "tags": ["向量数据库", "FAISS", "Chroma", "Milvus", "RAG"],
        "content": """## 向量检索的常见选择

完成语义分块与 Embedding 后，需要把向量存入索引并支持相似度检索。常见方案从轻量到生产级依次有 FAISS、Chroma、Milvus 和 pgvector。

## FAISS

FAISS 是 Meta 开源的向量检索库，不是独立服务。它提供 Flat、IVF、HNSW 等多种索引，检索速度很快，适合离线实验与中小规模数据。缺点是持久化、元数据过滤和增删改需要自己实现。

## Chroma

Chroma 是面向 AI 应用的轻量向量数据库，支持内存模式与本地服务，API 友好，内置集合管理与元数据过滤，开发体验好，适合快速搭建原型。

## Milvus 与 pgvector

Milvus 是云原生分布式向量数据库，支持十亿级向量与多种索引，适合大规模生产集群，但部署与运维成本较高。pgvector 是 PostgreSQL 的向量扩展，可以直接在关系库中做向量检索并复用事务与权限体系，适合已经使用 Postgres 的团队。

## 选型建议

几千到几十万条分块时，FAISS 或 Chroma 足够；已有 Postgres 且需要关系过滤与事务一致性，用 pgvector；数据量达到千万级以上再考虑 Milvus。无论选哪个，都要保证查询向量与入库向量使用同一个模型、相同的归一化方式与距离度量。""",
    },
    {
        "id": "dedup-cleaning",
        "title": "语料去重与清洗：精确哈希、SimHash 与 MinHash",
        "url": "https://en.wikipedia.org/wiki/SimHash",
        "date": "2026-12-08",
        "summary": "重复语料会放大检索偏差并浪费向量空间；精确哈希去重之后，可用 SimHash 与 MinHash 识别近重复文本。",
        "tags": ["去重", "SimHash", "MinHash", "数据清洗"],
        "content": """## 为什么必须去重

网页采集语料里常见转载文章、聚合页镜像与模板重复内容。重复内容进入向量库后，会占用存储空间，并在检索结果里霸占多个名额，让回答内容单一化。因此去重是数据清洗中投入产出比最高的一步。

## 精确去重

先把正文做标准化：去除多余空白与统一全半角，然后计算 SHA-1 或 MD5 哈希。哈希相同即视为完全重复，只保留一条并记录来源。同时可以对标题单独做哈希，发现标题重复但正文不同的情况。

## 近重复识别

转载文章常常改动标题或增删少量段落，精确哈希无法识别。SimHash 把文本分词后映射成固定长度签名，通过汉明距离判断相似程度，计算快、适合中等规模；MinHash 配合局部敏感哈希可以近似估计 Jaccard 相似度，适合更长的文本与大规模去重。

## 清洗顺序

推荐的清洗顺序是：去除脚本与样式、正文抽取、去掉导航与广告噪声、统一空白与编码、精确去重、近重复识别、最后做长度过滤，把过短的异常内容剔除或预警。

## 写进质量报告

工程上应记录去重前后的文档数量、重复率、被去除来源样例以及近重复阈值。把这些数字输出到质量报告，才能说明去重规则既清理了冗余，又没有误删正常内容。""",
    },
]

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(DOCS, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(len(d["content"]) for d in DOCS)
    print(f"已写入 {OUT}：{len(DOCS)} 篇，正文合计 {total} 字")
