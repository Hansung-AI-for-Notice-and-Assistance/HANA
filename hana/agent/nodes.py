"""
LangGraph 노드 정의

모든 LangGraph 노드들을 정의합니다.
각 노드는 특정 기능을 담당하며 상태를 업데이트합니다.
"""

from typing import Dict, Any, List
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from .categories import CATEGORY_CONFIG, get_category_info, detect_multiple_categories, detect_category
from .prompts import get_rag_prompts, get_classification_prompts
from ..config import (
    NodeName, Strategy, ClassificationMethod, SearchMethod, RAGMethod, 
    Confidence, Category, SearchConfig, get_enum_value
)

# 한성대학교 공지사항 URL 상수
HANSUNG_NOTICE_BASE_URL = "https://www.hansung.ac.kr/bbs/hansung/143"
HANSUNG_NOTICE_ACTION = "artclView.do"


def route_strategy_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """질문 복잡도에 따라 단일/다중 카테고리 전략을 선택합니다"""
    from .categories import calculate_query_complexity
    
    query = state.get("query", "")
    
    # 복잡도 점수 계산 (키워드 다양성, 카테고리 수 등)
    complexity_score = calculate_query_complexity(query)
    
    strategy = Strategy.MULTI if complexity_score >= 0.6 else Strategy.SINGLE
    
    return {
        "strategy": strategy.value,
        "complexity_score": complexity_score,
        "messages": [AIMessage(content=f"질문 복잡도: {complexity_score:.2f}, 전략: {strategy.value}")]
    }


def single_classify_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """단일 카테고리 분류를 수행합니다 (키워드 우선, LLM fallback)"""
    query = state.get("query", "")
    
    category = detect_category(query)
    
    if category != "기타":
        category_info = get_category_info(category)
        return {
            "category": category,
            "classification_method": ClassificationMethod.KEYWORD.value,
            "confidence": Confidence.HIGH.value,
            "messages": [AIMessage(content=f"키워드 기반으로 '{category_info['emoji']} {category}'로 분류했습니다.")]
        }
    
    # LLM 기반 분류 위임
    return {
        "needs_llm_classification": True,
        "messages": [AIMessage(content="키워드 분류가 애매합니다. LLM 분류를 진행합니다.")]
    }


def llm_classify_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """LLM을 사용한 카테고리 분류를 수행합니다"""
    query = state.get("query", "")
    
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # 카테고리 설명을 동적으로 생성
        categories_desc = []
        for category, config in CATEGORY_CONFIG.items():
            categories_desc.append(f"- {config['emoji']} {category}: {config['description']}")
        
        system_prompt, human_prompt = get_classification_prompts(query, chr(10).join(categories_desc))

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt}
        ]
        
        result = llm.invoke(messages)
        
        # LLM 결과에서 카테고리 추출
        llm_category = result.content.strip()
        if llm_category in CATEGORY_CONFIG:
            category_info = get_category_info(llm_category)
            return {
                "category": llm_category,
                "classification_method": ClassificationMethod.LANGGRAPH_LLM.value,
                "confidence": Confidence.HIGH.value,
                "messages": [AIMessage(content=f"LLM 기반으로 '{category_info['emoji']} {llm_category}'로 분류했습니다.")]
            }
        else:
            return {
                "category": Category.OTHER.value,
                "classification_method": ClassificationMethod.LLM_FALLBACK.value,
                "confidence": Confidence.MEDIUM.value,
                "messages": [AIMessage(content="LLM 분류 결과가 유효하지 않습니다. 전체 검색을 진행합니다.")]
            }
            
    except Exception as e:
        print(f"⚠️ LLM 분류 실패: {e}")
        return {
            "category": Category.OTHER.value,
            "classification_method": ClassificationMethod.LLM_ERROR.value,
            "confidence": Confidence.LOW.value,
            "messages": [AIMessage(content=f"LLM 분류 중 오류가 발생했습니다: {str(e)}")]
        }


def multi_classify_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """다중 카테고리 분류를 수행합니다"""
    query = state.get("query", "")
    
    # 복합 질문 분석
    relevant_categories = detect_multiple_categories(query, threshold=0.3)
    
    if relevant_categories and relevant_categories[0]['category'] != 'fallback':
        categories = [cat['category'] for cat in relevant_categories]
        return {
            "categories": categories,
            "classification_method": ClassificationMethod.MULTI.value,
            "confidence": Confidence.HIGH.value,
            "messages": [AIMessage(content=f"다중 카테고리로 분류했습니다: {', '.join(categories)}")]
        }
    else:
        return {
            "categories": [Category.FALLBACK.value],
            "classification_method": ClassificationMethod.MULTI_FALLBACK.value,
            "confidence": Confidence.LOW.value,
            "messages": [AIMessage(content="관련 카테고리를 찾지 못했습니다. 전체 검색을 진행합니다.")]
        }


def single_search_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """단일 카테고리에서 검색을 수행합니다"""
    query = state.get("query", "")
    category = state.get("category", Category.OTHER.value)
    vector_stores = state.get("vector_stores", {})
    
    if category in vector_stores:
        try:
            retriever = vector_stores[category]
            # 검색 결과 수 설정(k=5)
            docs = retriever.get_relevant_documents(query, k=5)
            
            if docs:
                # 중복 제거 및 관련성 점수 기반 정렬
                seen_post_ids = set()
                unique_docs = []
                for doc in docs:
                    post_id = doc.metadata.get('post_id', '')
                    if post_id not in seen_post_ids:
                        seen_post_ids.add(post_id)
                        unique_docs.append(doc)
                
                # 관련성 점수 기반 정렬 (score가 높은 순)
                unique_docs.sort(key=lambda x: x.metadata.get('score', 0), reverse=True)
                
                category_info = get_category_info(category)
                return {
                    "results": unique_docs,
                    "search_method": SearchMethod.SINGLE.value,
                    "messages": [AIMessage(content=f"{category_info['emoji']} {category}에서 {len(unique_docs)}개의 관련 문서를 찾았습니다.")]
                }
            else:
                return {
                    "results": [],
                    "search_method": SearchMethod.SINGLE_EMPTY.value,
                    "messages": [AIMessage(content=f"{category}에서 관련 정보를 찾지 못했습니다.")]
                }
        except Exception as e:
            return {
                "results": [],
                "search_method": SearchMethod.SINGLE_ERROR.value,
                "messages": [AIMessage(content=f"{category} 검색 중 오류가 발생했습니다: {str(e)}")]
            }
    else:
        return {
            "results": [],
            "search_method": SearchMethod.SINGLE_NO_STORE.value,
            "messages": [AIMessage(content=f"{category} 벡터 스토어가 로드되지 않았습니다.")]
        }


def multi_search_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """다중 카테고리에서 검색을 수행합니다"""
    query = state.get("query", "")
    categories = state.get("categories", [Category.FALLBACK.value])
    vector_stores = state.get("vector_stores", {})
    
    all_results = []
    
    for category in categories:
        if category == Category.FALLBACK.value:
            continue
            
        if category in vector_stores:
            try:
                retriever = vector_stores[category]
                # 각 카테고리에서 검색
                docs = retriever.get_relevant_documents(query, k=SearchConfig.MULTI_SEARCH_K)
                
                if docs:
                    # 중복 제거 및 관련성 점수 기반 정렬
                    seen_post_ids = set()
                    unique_docs = []
                    for doc in docs:
                        post_id = doc.metadata.get('post_id', '')
                        if post_id not in seen_post_ids:
                            seen_post_ids.add(post_id)
                            unique_docs.append(doc)
                    
                    # 관련성 점수 기반 정렬
                    unique_docs.sort(key=lambda x: x.metadata.get('score', 0), reverse=True)
                    
                    # 각 카테고리당 최대 문서 수 제한
                    all_results.extend(unique_docs[:SearchConfig.MULTI_CATEGORY_MAX_DOCS])
                    
            except Exception as e:
                print(f"❌ {category} 검색 실패: {e}")
    
    if all_results:
        return {
            "results": all_results,
            "search_method": SearchMethod.MULTI.value,
            "messages": [AIMessage(content=f"다중 카테고리에서 총 {len(all_results)}개의 관련 문서를 찾았습니다.")]
        }
    else:
        return {
            "results": [],
            "search_method": SearchMethod.MULTI_EMPTY.value,
            "messages": [AIMessage(content="다중 카테고리에서 관련 정보를 찾지 못했습니다.")]
        }


def fallback_search_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """전체 벡터DB에서 검색을 수행합니다 (fallback)"""
    query = state.get("query", "")
    vector_stores = state.get("vector_stores", {})
    
    if "all" in vector_stores:
        try:
            retriever = vector_stores["all"]
            # 전체 DB에서 검색 (fallback)
            docs = retriever.get_relevant_documents(query, k=SearchConfig.FALLBACK_SEARCH_K)
            
            if docs:
                # 중복 제거 및 관련성 점수 기반 정렬
                seen_post_ids = set()
                unique_docs = []
                for doc in docs:
                    post_id = doc.metadata.get('post_id', '')
                    if post_id not in seen_post_ids:
                        seen_post_ids.add(post_id)
                        unique_docs.append(doc)
                
                # 관련성 점수 기반 정렬
                unique_docs.sort(key=lambda x: x.metadata.get('score', 0), reverse=True)
                
                return {
                    "results": unique_docs,
                    "search_method": SearchMethod.FALLBACK.value,
                    "messages": [AIMessage(content=f"전체 벡터DB에서 {len(unique_docs)}개의 관련 문서를 찾았습니다.")]
                }
            else:
                return {
                    "results": [],
                    "search_method": SearchMethod.FALLBACK_EMPTY.value,
                    "messages": [AIMessage(content="전체 벡터DB에서 관련 정보를 찾지 못했습니다.")]
                }
        except Exception as e:
            return {
                "results": [],
                "search_method": SearchMethod.FALLBACK_ERROR.value,
                "messages": [AIMessage(content=f"전체 벡터DB 검색 중 오류가 발생했습니다: {str(e)}")]
            }
    else:
        return {
            "results": [],
            "search_method": SearchMethod.FALLBACK_NO_STORE.value,
            "messages": [AIMessage(content="전체 벡터DB가 로드되지 않았습니다.")]
        }


def rag_generate_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """검색된 문서를 바탕으로 LLM이 답변을 생성하는 RAG 노드"""
    query = state.get("query", "")
    results = state.get("results", [])
    search_method = state.get("search_method", SearchMethod.UNKNOWN.value)
    
    if not results:
        return {
            "messages": [AIMessage(content="관련 정보를 찾지 못했습니다.")],
            "rag_method": RAGMethod.NO_RESULTS.value
        }
    
    try:
        # LangGraph 내에서 LLM 호출
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
        
        # 컨텍스트 구성 (RAG 생성용 문서 수)
        context_parts = []
        sources = []
        for i, doc in enumerate(results[:SearchConfig.RAG_CONTEXT_DOCS], 1):
            title = doc.metadata.get('title', '제목 없음')
            content = doc.page_content
            post_id = doc.metadata.get('post_id', '')
            category = doc.metadata.get('category', '알 수 없음')
            
            context_parts.append(f"[문서 {i}] [{category}] {title}\n{content}")
            
            if post_id:
                notice_url = f"{HANSUNG_NOTICE_BASE_URL}/{post_id}/{HANSUNG_NOTICE_ACTION}"
                sources.append(f"🔗 {title}: {notice_url}")
        
        context = "\n\n".join(context_parts)
        source_links = "\n".join(sources)
        
        system_prompt, human_prompt = get_rag_prompts(query, context, source_links)

        # LangGraph 방식의 메시지 구성
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt}
        ]
        
        # LangGraph 내에서 LLM 호출 (LangChain 체이닝 제거)
        response = llm.invoke(messages)
        
        return {
            "messages": [AIMessage(content=response.content)],
            "rag_method": RAGMethod.LANGGRAPH_LLM.value,
            "search_method": search_method
        }
        
    except Exception as e:
        print(f"⚠️ RAG 생성 실패: {e}")
        # 폴백: 기본 포맷 사용
        result_text = "🔍 검색 결과:\n\n"
        for i, doc in enumerate(results[:SearchConfig.FALLBACK_FORMAT_DOCS], 1):
            category = doc.metadata.get('category', '알 수 없음')
            title = doc.metadata.get('title', '제목 없음')
            content = doc.page_content  # 전체 내용 표시
            post_id = doc.metadata.get('post_id', '')
            
            result_text += f"{i}. [{category}] {title}\n"
            result_text += f"   내용: {content}\n"
            if post_id:
                notice_url = f"{HANSUNG_NOTICE_BASE_URL}/{post_id}/{HANSUNG_NOTICE_ACTION}"
                result_text += f"   🔗 공지사항: {notice_url}\n"
            result_text += "\n"
        
        return {
            "messages": [AIMessage(content=result_text)],
            "rag_method": RAGMethod.FALLBACK_FORMAT.value,
            "search_method": search_method
        }
