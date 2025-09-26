import os
import io
import json
import re
import tempfile
from pathlib import Path
import datetime as _dt
import urllib.parse as _url

import streamlit as st
import pandas as pd
import httpx  # Wikipedia/Wikidata API

# LangChain (0.3.x 계열 임포트)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.tools.retriever import create_retriever_tool
from langchain.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.utilities import SerpAPIWrapper
from langchain.agents import Tool
from langchain_core.documents import Document

# 선택 로더(설치되어 있으면 사용)
try:
    from langchain_community.document_loaders import Docx2txtLoader
except Exception:
    Docx2txtLoader = None
try:
    from langchain_community.document_loaders import UnstructuredPowerPointLoader
except Exception:
    UnstructuredPowerPointLoader = None

# 환경 변수 (MKL/OMP 충돌 회피)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ======================================================
# 0) Celebrity Search (Wikipedia + Pageviews)
#    - 유명 순 정렬 + 이미지 카드 출력 (return_direct=True)
# ======================================================
_WIKI_SUMMARY = "https://{lang}.wikipedia.org/api/rest_v1/page/summary/{title}"
_WIKI_SEARCH  = "https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch={q}&format=json&srlimit={n}"
_WIKI_PAGEVIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                   "{project}/all-access/user/{title}/daily/{start}/{end}")

def _days_ago_yyyymmdd(days=60):
    return (_dt.datetime.utcnow() - _dt.timedelta(days=days)).strftime("%Y%m%d")

def _wiki_search(query: str, n: int = 15, lang: str = "ko") -> list[dict]:
    url = _WIKI_SEARCH.format(lang=lang, q=_url.quote(query), n=n)
    with httpx.Client(timeout=20) as client:
        r = client.get(url)
        r.raise_for_status()
        items = r.json().get("query", {}).get("search", [])
    return [{"title": it["title"], "snippet": it.get("snippet", "")} for it in items]

def _wiki_summary(title: str, lang: str = "ko") -> dict:
    url = _WIKI_SUMMARY.format(lang=lang, title=_url.quote(title))
    with httpx.Client(timeout=20) as client:
        r = client.get(url)
        if r.status_code == 404:
            return {}
        r.raise_for_status()
        data = r.json()
    return {
        "title": data.get("title"),
        "description": data.get("description"),
        "extract": data.get("extract"),
        "thumbnail": (data.get("thumbnail") or {}).get("source"),
        "image": (data.get("originalimage") or {}).get("source") or (data.get("thumbnail") or {}).get("source"),
        "url": data.get("content_urls", {}).get("desktop", {}).get("page"),
    }

def _wiki_pageviews(title: str, days: int = 60, project: str = "ko.wikipedia.org") -> int:
    start = _days_ago_yyyymmdd(days)
    end   = _days_ago_yyyymmdd(1)
    url = _WIKI_PAGEVIEWS.format(project=project, title=_url.quote(title.replace(" ", "_")), start=start, end=end)
    with httpx.Client(timeout=20) as client:
        r = client.get(url)
        if r.status_code == 404:
            return 0
        r.raise_for_status()
        items = r.json().get("items", [])
    return sum(it.get("views", 0) for it in items)

def _enrich_titles(titles: list[str], lang: str = "ko") -> list[dict]:
    out = []
    for t in titles:
        s = _wiki_summary(t, lang=lang)
        if not s.get("title"):
            continue
        s["views"] = _wiki_pageviews(s["title"], 60, f"{lang}.wikipedia.org")
        out.append(s)
    return out

def _dedupe_keep_best(items: list[dict]) -> list[dict]:
    best = {}
    for it in items:
        k = it.get("title")
        if not k:
            continue
        if k not in best or (it.get("views",0) > best[k].get("views",0)):
            best[k] = it
    return list(best.values())

def rank_celebrities_enhanced(query: str, topk: int = 10) -> list[dict]:
    # 1) ko 우선, 없으면 en
    ko_candidates = _wiki_search(query, n=20, lang="ko")
    en_candidates = _wiki_search(query, n=20, lang="en") if not ko_candidates else []
    titles = [c["title"] for c in (ko_candidates or en_candidates)]
    enriched = _enrich_titles(titles, lang="ko" if ko_candidates else "en")
    # 2) 페이지뷰 정렬
    deduped = _dedupe_keep_best(enriched)
    deduped.sort(key=lambda x: x.get("views", 0), reverse=True)
    return deduped[:topk]

def _as_md_cards(items: list[dict]) -> str:
    lines = []
    for r in items:
        title = r.get("title","")
        desc  = r.get("description") or ""
        url   = r.get("url") or ""
        img   = r.get("image") or r.get("thumbnail") or ""
        views = r.get("views", 0)
        img_md = f"![{title}]({img})" if img else ""
        lines.append(
f"""{img_md}

**[{title}]({url})** — {desc if desc else "No short description"}  
조회수(최근 60일): {views:,}

---
""")
    return "\n".join(lines)

def celebrity_search_tool():
    def _run(q: str) -> str:
        res = rank_celebrities_enhanced(q, topk=10)
        if not res:
            return "검색 결과가 없습니다."
        return _as_md_cards(res)
    return Tool(
        name="celebrity_search",
        func=_run,
        description="연예인/유명인 요청 시 사용. 인기(페이지뷰) 순으로 카드(이미지/링크/요약) 반환.",
        return_direct=True  # 툴 출력 그대로 표시
    )


# ======================================================
# 1) Relationship Search (Wikidata SPARQL)
#    - 같은 작품 공동 출연자만 반환 (return_direct=True)
# ======================================================
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"

def get_wikidata_qid_from_ko_title(title: str) -> str | None:
    url = f"https://ko.wikipedia.org/w/api.php?action=query&prop=pageprops&titles={_url.quote(title)}&format=json"
    with httpx.Client(timeout=20) as c:
        r = c.get(url); r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        for _, p in pages.items():
            qid = p.get("pageprops", {}).get("wikibase_item")
            if qid:
                return qid
    return None

def get_costars_by_qid(person_qid: str, limit: int = 40) -> list[dict]:
    sparql = f"""
    SELECT ?person2 ?person2Label ?work ?workLabel WHERE {{
      VALUES ?person1 {{ wd:{person_qid} }}
      ?work wdt:P161 ?person1 .
      ?work wdt:P161 ?person2 .
      FILTER(?person1 != ?person2)
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ko,en". }}
    }} LIMIT {limit}
    """
    with httpx.Client(timeout=30) as c:
        r = c.get(WIKIDATA_SPARQL, params={"query": sparql, "format": "json"},
                  headers={"User-Agent": "streamlit-rag-bot/1.0"})
        r.raise_for_status()
        rows = r.json()["results"]["bindings"]
    out = []
    for row in rows:
        out.append({
            "qid": row["person2"]["value"].split("/")[-1],
            "label": row["person2Label"]["value"],
            "work": row["workLabel"]["value"],
        })
    return out

def related_people_tool():
    def _run(name_ko: str) -> str:
        name_ko = name_ko.strip()
        # 배우 원빈으로 강제 고정(동명이인 혼선 방지). 필요하면 토글로 바꿀 수 있음.
        person_qid = "Q494856" if name_ko in {"원빈", "Won Bin"} else (get_wikidata_qid_from_ko_title(name_ko) or "")
        if not person_qid:
            return f"'{name_ko}' 에 대한 위키데이터 항목(QID)을 찾지 못했습니다."
        items = get_costars_by_qid(person_qid, limit=40)
        if not items:
            return "직접적인 공동 출연 관계가 확인되지 않았습니다."
        lines = [f"- **{t['label']}** (공동 작품: {t['work']})" for t in items[:20]]
        return "다음 인물들이 동일 작품에 함께 출연했습니다:\n\n" + "\n".join(lines)
    return Tool(
        name="related_people",
        func=_run,
        description="입력 인물과 같은 작품에 공동 출연한 사람들만 반환합니다(위키데이터 기반).",
        return_direct=True
    )


# ======================================================
# 2) Web 검색 툴 (SerpAPI)
# ======================================================
def search_web():
    search = SerpAPIWrapper()
    def run_with_source(query: str) -> str:
        results = search.results(query)
        organic = results.get("organic_results", [])
        lines = []
        for r in organic[:5]:
            title = r.get("title")
            link = r.get("link")
            source = r.get("source")
            snippet = r.get("snippet")
            if link:
                lines.append(f"- [{title}]({link}) ({source})\n  {snippet}")
            else:
                lines.append(f"- {title} (출처: {source})\n  {snippet}")
        return "\n".join(lines) if lines else "검색 결과가 없습니다."
    return Tool(
        name="web_search",
        func=run_with_source,
        description="실시간 뉴스 및 웹 정보를 검색합니다(제목/출처/링크/요약)."
    )


# ======================================================
# 3) 파일 로더들
# ======================================================
def _load_pdf(path: Path):
    return PyPDFLoader(str(path)).load()

def _load_txt(path: Path):
    return TextLoader(str(path), autodetect_encoding=True).load()

def _df_to_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()

def _load_csv(path: Path):
    df = pd.read_csv(path)
    return [Document(page_content=_df_to_text(df),
                     metadata={"source": str(path), "type": "csv", "rows": len(df), "cols": len(df.columns)})]

def _load_excel(path: Path):
    x = pd.ExcelFile(path)
    docs = []
    for sheet in x.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet)
        docs.append(Document(
            page_content=_df_to_text(df),
            metadata={"source": str(path), "type": "excel", "sheet": sheet, "rows": len(df), "cols": len(df.columns)}
        ))
    return docs

def _load_docx(path: Path):
    if Docx2txtLoader:
        return Docx2txtLoader(str(path)).load()
    return _load_txt(path)  # fallback

def _load_pptx(path: Path):
    if UnstructuredPowerPointLoader:
        return UnstructuredPowerPointLoader(str(path)).load()
    return [Document(page_content="", metadata={"source": str(path), "note": "pptx loader not installed"})]


# ======================================================
# 4) 업로드 파일 → VectorDB → Retriever Tool
# ======================================================
def load_files_to_retriever_tool(uploaded_files):
    all_documents = []

    for uf in uploaded_files:
        suffix = Path(uf.name).suffix.lower() if hasattr(uf, "name") else ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.read())
            tmp_path = Path(tmp.name)

        try:
            if suffix == ".pdf":
                docs = _load_pdf(tmp_path)
            elif suffix in {".txt", ".md", ".log", ".htm", ".html"}:
                docs = _load_txt(tmp_path)
            elif suffix == ".csv":
                docs = _load_csv(tmp_path)
            elif suffix in {".xls", ".xlsx"}:
                docs = _load_excel(tmp_path)
            elif suffix == ".docx":
                docs = _load_docx(tmp_path)
            elif suffix == ".pptx":
                docs = _load_pptx(tmp_path)
            elif suffix in {".json", ".jsonl"}:
                raw = tmp_path.read_text(encoding="utf-8", errors="ignore")
                try:
                    raw = json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
                except Exception:
                    pass
                docs = [Document(page_content=raw, metadata={"source": str(tmp_path), "type": "json"})]
            else:
                docs = _load_txt(tmp_path)
        except Exception as e:
            docs = [Document(page_content="", metadata={"source": str(tmp_path), "error": f"{type(e).__name__}: {e}"})]

        for d in docs:
            d.metadata = {"source": uf.name, **d.metadata}
        all_documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250)
    split_docs = splitter.split_documents(all_documents)

    embeddings = OpenAIEmbeddings()  # 필요 시 model="text-embedding-3-large"
    vector = FAISS.from_documents(split_docs, embeddings)
    retriever = vector.as_retriever(search_kwargs={"k": 5})

    retriever_tool = create_retriever_tool(
        retriever,
        name="file_search",
        description="업로드한 문서들(PDF/Excel/CSV/TXT/DOCX/PPTX/JSON)에서 정보를 검색합니다."
    )
    return retriever_tool


# ======================================================
# 5) Agent 실행 헬퍼
# ======================================================
def chat_with_agent(user_input, agent_executor):
    result = agent_executor({"input": user_input})
    return result["output"]


# ======================================================
# 6) Streamlit App
# ======================================================
def main():
    st.set_page_config(page_title="AI 비서", layout="wide", page_icon="🤖")

    with st.container():
        st.image("./chatbot_logo.png", use_container_width=True)
        st.markdown("---")
        st.title("안녕하세요! RAG를 활용한 'AI 비서' 입니다 🤖")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    with st.sidebar:
        st.session_state["OPENAI_API"] = st.text_input("OPENAI API 키", placeholder="Enter Your API Key", type="password")
        st.session_state["SERPAPI_API"] = st.text_input("SERPAPI_API 키", placeholder="Enter Your API Key", type="password")
        celeb_mode = st.toggle("연예인 모드 (유명인 순 & 관계 탐색)", value=True)
        st.markdown("---")
        uploaded_files = st.file_uploader(
            "Upload your files (PDF/CSV/Excel/TXT/DOCX/PPTX/JSON)",
            accept_multiple_files=True,
            type=["pdf", "csv", "xls", "xlsx", "txt", "md", "log", "docx", "pptx", "json", "jsonl", "htm", "html"],
            key="file_uploader"
        )

    if st.session_state["OPENAI_API"] and st.session_state["SERPAPI_API"]:
        os.environ["OPENAI_API_KEY"] = st.session_state["OPENAI_API"]
        os.environ["SERPAPI_API_KEY"] = st.session_state["SERPAPI_API"]

        # 도구 준비
        tools = []
        if uploaded_files:
            tools.append(load_files_to_retriever_tool(uploaded_files))
        tools.append(search_web())
        # 연예인 & 관계 도구 (항상 등록; 프롬프트에서 호출 규칙 제어)
        tools.append(celebrity_search_tool())
        tools.append(related_people_tool())

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

        # === Prompt (영어로 정리: 규칙 강화) ===
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system",
                 "You are a helpful assistant named `AI 비서 톡톡이`.\n"
                 "- Always answer in Korean.\n"
                 "- For document-related questions, first use the `file_search` tool.\n"
                 "- If the answer is not found in uploaded files, use the `web_search` tool for web results.\n"
                 "- When the user asks about celebrities/public figures (profiles, images, 'who is X', 'show pictures'), you MUST call `celebrity_search` and RETURN ITS OUTPUT DIRECTLY without rewriting or summarizing.\n"
                 "- When the user asks about why someone is related to another person, or requests people who have actually worked together (e.g., 'who is related to Won Bin', 'who appeared together'), you MUST call `related_people` and RETURN ITS OUTPUT DIRECTLY.\n"
                 "- If the question implies recency (contains '최신', '현재', '오늘'), additionally call `web_search` to provide recent news.\n"
                 "- Keep a concise, business-like tone. When showing tool outputs directly, do not add extra text unless it improves clarity."
                ),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )

        agent = create_tool_calling_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

        user_input = st.chat_input("질문이 무엇인가요?")
        if user_input:
            # 간단 이름 패턴: 인물 검색 힌트(정보 메시지)
            if re.fullmatch(r"[가-힣]{2,6}( [가-힣]{2,6})?", user_input.strip()):
                st.info("연예인 모드: 인기순 카드 및 실제 공동 출연 관계를 우선 탐색합니다.")
            response = chat_with_agent(user_input, agent_executor)
            st.session_state["messages"].append({"role": "user", "content": user_input})
            st.session_state["messages"].append({"role": "assistant", "content": response})

        # 대화 출력
        for msg in st.session_state["messages"]:
            st.chat_message(msg["role"]).write(msg["content"])

    else:
        st.warning("OpenAI API 키와 SerpAPI API 키를 입력하세요.")


if __name__ == "__main__":
    main()
