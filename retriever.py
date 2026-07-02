# RunningBot – LangGraph Agent (Agent03-Multi)
# Neu: FAQ_KW/REC_KW öffentlich (vorher _FAQ_KW/_REC_KW) → app.py UC1-Check
# Graph: classify_question → retrieve | web_search | hybrid_search → generate_or_ask
#        generate_or_ask → price_enrich → generate_final  (Empfehlung mit URLs)
#        generate_or_ask → END                             (Rückfragen / FAQ / extern)
# Conda-Env: pa-chainlit (Chainlit) | pa (Notebooks)

import re
import httpx
import concurrent.futures
from typing import Annotated, Literal, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from qdrant_client.http.models import Distance, VectorParams
from pydantic import BaseModel, Field

try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain.retrievers import EnsembleRetriever  # type: ignore

try:
    from langchain_tavily import TavilySearch as _TavilyTool
except ImportError:
    from langchain_community.tools.tavily_search import TavilySearchResults as _TavilyTool  # type: ignore

from prompts import (
    classify_prompt,
    generate_prompt,
    generate_draft_prompt,
    generate_final_prompt,
    faq_prompt,
    web_query_prompt,
    build_system_message,
    estimate_collected_score,
    extract_excluded_brands,
    extract_gender_constraint,
    MIN_SCORE_FOR_RECOMMENDATION,
    MIN_SCORE_EXPLICIT_REC,
    MAX_QUESTION_ROUNDS,
)

# ── Kauftipp – programmatisch angehängt (nicht LLM-generiert) ────────────────
_KAUFTIPP = (
    '\n\n💡 Kauftipp: Laufschuhe eine halbe bis ganze Nummer grösser als '
    'Alltagsschuhe wählen – Füsse schwellen beim Laufen an.'
)

# ── Keyword-Listen für Stage-1-Pre-Filter ─────────────────────────────────────
_EXTERNAL_KW = [
    'nachfolger', 'neuestes modell', 'neue version', 'neuester',
    'gibt es schon', 'wann kommt', 'schon erschienen', 'neu erschienen',
    'gerade erschienen', 'ist schon raus', 'bereits erschienen',
    'neues modell', 'folgemodell', 'nachfolgemodell',
]
_WEB_KW = [
    'aktuell', 'aktuelle', 'aktueller', 'kostet', 'kosten', 'preis', 'preise',
    'was kostet', 'wie viel kostet', 'was kosten',
]
# Öffentlich exportiert für app.py (UC1 FAQ-Check, UC2 Empfehlungs-Check)
REC_KW = [
    'empfiehl', 'empfehlung', 'empfehle', 'welcher schuh', 'welche schuhe',
    'für mich', 'ich brauche', 'suche einen', 'training', 'laufe', 'ich bin',
    'ich habe', 'für den', 'für die', 'für halbmarathon', 'für marathon',
    'profil:',  # Profil-Button-Format überspringt LLM-Klassifikation
]
FAQ_KW = [
    'was ist', 'was sind', 'was bedeutet', 'was heisst', 'was heißt',
    'erkläre', 'erklärung', 'wie funktioniert', 'unterschied zwischen',
    'warum', 'was meinst du', 'was versteht man', 'kannst du erklären',
    'was macht', 'wie wirkt', 'was bringt', 'wozu dient', 'was versteht',
]


# ── Keyword Pre-Filter (Stage 1) – gemeinsam für classify_intent und Graph-Node ──
def _keyword_classify(question: str) -> str | None:
    """Regelbasierte Klassifikation ohne LLM. Gibt None zurück wenn kein Match."""
    q = question.lower()
    is_web = any(kw in q for kw in _WEB_KW)
    is_rec = any(kw in q for kw in REC_KW)
    is_ext = any(kw in q for kw in _EXTERNAL_KW)
    is_faq = any(kw in q for kw in FAQ_KW)
    if is_ext:
        return 'external'
    if is_web and is_rec:
        return 'hybrid'
    if is_faq and not is_rec and not is_web:
        return 'faq'
    if is_rec and not is_web:
        return 'local'
    return None


# ── Modul-Level Pydantic-Modelle (einmal definiert, nicht pro Aufruf) ────────
class _IntentClassification(BaseModel):
    source: Literal['local', 'external', 'hybrid', 'faq'] = Field(
        description='local=Empfehlung/Vergleich, external=nur Web, hybrid=DB+Web, faq=Wissensfrage'
    )


class _DraftRec(BaseModel):
    answer_text: str
    recommended_models: list[str]


def classify_intent(question: str, llm) -> str:
    """Keyword Pre-Filter (Stage 1) + LLM Few-Shot (Stage 2) ohne Graph-Overhead.
    Aufrufbar direkt aus app.py vor dem Button-Flow.
    Gibt 'faq' zurück für Wissensfragen → Button-Flow wird übersprungen.
    """
    kw_result = _keyword_classify(question)
    if kw_result is not None:
        return kw_result
    try:
        chain = classify_prompt | llm.with_structured_output(_IntentClassification)
        return chain.invoke({'question': question}).source
    except Exception:
        q = question.lower()
        has_web = any(kw in q for kw in _WEB_KW)
        has_rec = any(kw in q for kw in REC_KW)
        return 'hybrid' if (has_web and has_rec) else ('external' if has_web else 'local')


# ── AgentState03 (Agent03: MemorySaver) ──────────────────────────────────────
class AgentState03(TypedDict):
    messages:            Annotated[Sequence[BaseMessage], add_messages]
    question_source:     str
    routing_stage:       str
    retrieved_context:   str
    web_context:         str
    final_context:       str
    question_round:      int
    collected_score:     int
    draft_answer:        str
    recommended_models:  list
    price_context:       str          # Tavily-Ergebnisse pro Modell (bereinigt nach verify_links)
    is_recommendation:   bool         # True → price_enrich → verify_links → generate_final
    verified_links:      int          # Anzahl gültige URLs nach HEAD-Check
    removed_links:       int          # Anzahl entfernte URLs (404/Timeout)


# ── Setup-Funktionen (einmalig beim App-Start) ────────────────────────────────
def setup_retriever(
    qdrant_client,
    all_docs: list,
    embedding_model,
    collection_name: str,
    embed_dim: int,
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
) -> EnsembleRetriever:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=['\n\n', '\n', '.', ' '],
    )
    chunks = splitter.split_documents(all_docs)

    existing = [c.name for c in qdrant_client.get_collections().collections]
    needs_index = collection_name not in existing
    if not needs_index:
        cnt = qdrant_client.get_collection(collection_name).points_count
        if cnt != len(chunks):
            print(f'⚠ Collection "{collection_name}" veraltet ({cnt} vs. {len(chunks)} Chunks) – re-indexiere...')
            qdrant_client.delete_collection(collection_name)
            needs_index = True

    if needs_index:
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embed_dim, distance=Distance.COSINE),
        )
        vs = QdrantVectorStore(client=qdrant_client, collection_name=collection_name,
                               embedding=embedding_model)
        vs.add_documents(chunks)
        print(f'✓ {len(chunks)} Chunks indexiert in "{collection_name}"')
    else:
        vs = QdrantVectorStore(client=qdrant_client, collection_name=collection_name,
                               embedding=embedding_model)
        print(f'✓ Collection "{collection_name}" aus Cache ({cnt} Vektoren)')

    dense_retriever = vs.as_retriever(search_kwargs={'k': top_k})
    sparse_retriever = BM25Retriever.from_documents(chunks, k=top_k)
    return EnsembleRetriever(retrievers=[dense_retriever, sparse_retriever],
                             weights=[0.5, 0.5], c=0)


def setup_web_search(max_results: int = 4) -> _TavilyTool:
    return _TavilyTool(max_results=max_results)


# ── Graph-Factory (Agent03 / Agent03-Multi) ───────────────────────────────────
def create_graph(llm, ensemble_retriever, web_search_tool, memory=None):
    """Erstellt und kompiliert den RunningBot LangGraph-Agenten (Agent03)."""
    str_parser = StrOutputParser()

    def classify_question(state: AgentState03) -> dict:
        question = state['messages'][-1].content
        kw_result = _keyword_classify(question)
        if kw_result is not None:
            return {'question_source': kw_result, 'routing_stage': 'keyword'}
        try:
            chain = classify_prompt | llm.with_structured_output(_IntentClassification)
            result = chain.invoke({'question': question})
            return {'question_source': result.source, 'routing_stage': 'llm'}
        except Exception:
            q = question.lower()
            has_web = any(kw in q for kw in _WEB_KW)
            has_rec = any(kw in q for kw in REC_KW)
            src = 'hybrid' if (has_web and has_rec) else ('external' if has_web else 'local')
            return {'question_source': src, 'routing_stage': 'fallback'}

    def route_after_classify(
        state: AgentState03,
    ) -> Literal['retrieve', 'web_search', 'hybrid_search']:
        return {'local': 'retrieve', 'faq': 'retrieve', 'external': 'web_search', 'hybrid': 'hybrid_search'}.get(
            state.get('question_source', 'local'), 'retrieve'
        )

    def retrieve(state: AgentState03) -> dict:
        question = state['messages'][-1].content
        docs = ensemble_retriever.invoke(question)
        context = '\n\n---\n\n'.join(d.page_content for d in docs)
        return {'retrieved_context': context, 'web_context': '',
                'final_context': f'[Produktdatenbank & Wissensbasis]\n{context}'}

    def _do_web_search(question: str) -> tuple[str, str]:
        try:
            query = (web_query_prompt | llm | str_parser).invoke({'question': question}).strip()
            if 'schweiz' not in query.lower() and 'chf' not in query.lower():
                query = f'{query} Schweiz CHF'
        except Exception:
            query = question
        try:
            results = web_search_tool.invoke(query)
            text = '\n\n'.join(
                r.get('content', str(r)) if isinstance(r, dict) else str(r)
                for r in (results if isinstance(results, list) else [])
            )
        except Exception as e:
            text = f'[Web-Suche nicht verfügbar: {e}]'
        return query, text

    def web_search(state: AgentState03) -> dict:
        question = state['messages'][-1].content
        query, text = _do_web_search(question)
        ctx = f'[Aktuelle Web-Informationen – Suche: {query!r}]\n{text}'
        return {'retrieved_context': '', 'web_context': ctx, 'final_context': ctx}

    def hybrid_search(state: AgentState03) -> dict:
        question = state['messages'][-1].content
        docs = ensemble_retriever.invoke(question)
        rag = '\n\n---\n\n'.join(d.page_content for d in docs)
        query, text = _do_web_search(question)
        web_ctx = f'[Aktuelle Web-Informationen – Suche: {query!r}]\n{text}'
        return {'retrieved_context': rag, 'web_context': web_ctx,
                'final_context': f'[Produktdatenbank & Wissensbasis]\n{rag}\n\n{web_ctx}'}

    def generate_or_ask(state: AgentState03) -> dict:
        source = state.get('question_source', 'local')
        question = state['messages'][-1].content
        context = state.get('final_context', '')

        if source in ('external', 'hybrid'):
            response = (generate_prompt | llm | str_parser).invoke(
                {'context': context, 'question': question})
            return {'messages': [response], 'is_recommendation': False}

        # Lokaler Dialog-Modus: Score aus MemorySaver-History berechnen
        user_msgs = [{'role': 'user', 'content': m.content}
                     for m in state['messages'] if isinstance(m, HumanMessage)]
        score = estimate_collected_score(user_msgs)
        question_round = state.get('question_round', 0)

        # Expliziter Empfehlungswunsch + Grundprofil bekannt → direkt Draft
        # Fehlende Attribute werden per REGEL 5 (Pronation) / REGEL 7 (km) aufgefüllt
        q_lower = question.lower()
        is_explicit_rec = any(kw in q_lower for kw in REC_KW)
        rec_threshold = MIN_SCORE_EXPLICIT_REC if is_explicit_rec else MIN_SCORE_FOR_RECOMMENDATION

        if score >= rec_threshold or question_round >= MAX_QUESTION_ROUNDS:
            history_str = '\n'.join(
                f"{'Nutzer' if isinstance(m, HumanMessage) else 'RunningBot'}: {getattr(m, 'content', str(m))}"
                for m in state['messages']
            )
            full_user_text = '\n'.join(
                m.content for m in state['messages'] if isinstance(m, HumanMessage)
            )
            excluded_brands = extract_excluded_brands(full_user_text)
            gender_constraint = extract_gender_constraint(full_user_text)
            try:
                chain = generate_draft_prompt | llm.with_structured_output(_DraftRec)
                draft = chain.invoke({
                    'context': context,
                    'chat_history': history_str,
                    'excluded_brands': excluded_brands,
                    'gender_constraint': gender_constraint,
                })
                text, models = draft.answer_text, draft.recommended_models
                models = [re.sub(r'\s*[\u2013\u2014-]\s*ca\.?\s*CHF.*', '', m).strip() for m in models]
            except Exception:
                text = (generate_prompt | llm | str_parser).invoke(
                    {'context': context, 'question': question})
                models = re.findall(r'\*\*\d+\.\s+(.+?)\s*[–—-]', text)
            return {'draft_answer': text, 'recommended_models': models,  # Kauftipp → generate_final
                    'collected_score': score, 'is_recommendation': True}
        else:
            system_msg = build_system_message(context, question_round, score)
            history_dicts = [
                {'role': 'human' if isinstance(m, HumanMessage) else 'assistant',
                 'content': m.content}
                for m in state['messages']
            ]
            msgs = [{'role': 'system', 'content': system_msg}, *history_dicts]
            response = (llm | str_parser).invoke(msgs)
            new_round = question_round + (1 if '?' in response else 0)
            return {'messages': [response], 'question_round': new_round,
                    'collected_score': score, 'is_recommendation': False}

    def price_enrich(state: AgentState03) -> dict:
        """Tavily-Suche pro empfohlenem Modell (max 3 Anfragen, 2 Resultate à 400 Zeichen)."""
        models = state.get('recommended_models', [])[:3]
        results = []
        for model in models:
            query = f'"{model}" Laufschuh Preis CHF Schweiz'
            try:
                raw = web_search_tool.invoke(query)
                if isinstance(raw, list):
                    snippets = []
                    for r in raw[:2]:  # max 2 Resultate pro Modell
                        if isinstance(r, dict):
                            content = r.get('content', '')[:400]  # Rohdaten kürzen
                            url = r.get('url', '')
                            if content:
                                snippets.append(f'{content}\nURL: {url}')
                    text = '\n'.join(snippets)
                else:
                    text = str(raw)[:800]
                results.append(f'=== {model} ===\n{text}')
            except Exception as e:
                results.append(f'=== {model} ===\n[Nicht verfügbar: {e}]')
        return {'price_context': '\n\n'.join(results)}


    def verify_links(state: AgentState03) -> dict:
        """HTTP HEAD-Check: entfernt ungültige URLs aus price_context.
        Alle URLs werden parallel geprüft (max 6 Threads, 5s Timeout pro URL).
        """
        price_ctx = state.get('price_context', '')
        if not price_ctx:
            return {}

        def _is_valid(url: str) -> bool:
            try:
                r = httpx.head(url, follow_redirects=True, timeout=5)
                return r.status_code < 400
            except Exception:
                return False

        url_lines = [line[5:].strip() for line in price_ctx.split('\n') if line.startswith('URL: http')]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            validity: dict[str, bool] = dict(zip(url_lines, executor.map(_is_valid, url_lines)))

        valid_count = 0
        removed_count = 0
        cleaned = []
        for line in price_ctx.split('\n'):
            if line.startswith('URL: http'):
                url = line[5:].strip()
                if validity.get(url, False):
                    cleaned.append(line)
                    valid_count += 1
                else:
                    removed_count += 1
            else:
                cleaned.append(line)

        return {
            'price_context': '\n'.join(cleaned),
            'verified_links': valid_count,
            'removed_links': removed_count,
        }

    def generate_final(state: AgentState03) -> dict:
        response = (generate_final_prompt | llm | str_parser).invoke({
            'draft': state.get('draft_answer', ''),
            'price_context': state.get('price_context', ''),
        })
        if '💡' in response:
            response = response[:response.index('💡')].rstrip()
        response = response.rstrip() + _KAUFTIPP
        return {'messages': [response]}

    def faq_answer(state: AgentState03) -> dict:
        """Beantwortet Wissensfragen direkt aus dem RAG-Kontext, ohne Dialog-Logik."""
        question = state['messages'][-1].content
        context = state.get('final_context', '')
        response = (faq_prompt | llm | str_parser).invoke(
            {'context': context, 'question': question}
        )
        return {'messages': [response], 'is_recommendation': False}

    def route_after_retrieve(
        state: AgentState03,
    ) -> Literal['faq_answer', 'generate_or_ask']:
        return 'faq_answer' if state.get('question_source') == 'faq' else 'generate_or_ask'

    def route_after_generate(
        state: AgentState03,
    ) -> Literal['price_enrich', '__end__']:
        return 'price_enrich' if state.get('is_recommendation') else '__end__'

    wf = StateGraph(AgentState03)
    wf.add_node('classify_question', classify_question)
    wf.add_node('retrieve',          retrieve)
    wf.add_node('web_search',        web_search)
    wf.add_node('hybrid_search',     hybrid_search)
    wf.add_node('faq_answer',        faq_answer)
    wf.add_node('generate_or_ask',   generate_or_ask)
    wf.add_node('price_enrich',      price_enrich)
    wf.add_node('verify_links',      verify_links)
    wf.add_node('generate_final',    generate_final)

    wf.set_entry_point('classify_question')
    wf.add_conditional_edges('classify_question', route_after_classify,
        {'retrieve': 'retrieve', 'web_search': 'web_search', 'hybrid_search': 'hybrid_search'})
    wf.add_conditional_edges('retrieve', route_after_retrieve,
        {'faq_answer': 'faq_answer', 'generate_or_ask': 'generate_or_ask'})
    wf.add_edge('faq_answer',    END)
    wf.add_edge('web_search',    'generate_or_ask')
    wf.add_edge('hybrid_search', 'generate_or_ask')
    wf.add_conditional_edges('generate_or_ask', route_after_generate,
        {'price_enrich': 'price_enrich', '__end__': END})
    wf.add_edge('price_enrich',  'verify_links')
    wf.add_edge('verify_links',  'generate_final')
    wf.add_edge('generate_final', END)

    return wf.compile(checkpointer=memory)
