"""
라우팅 로직

LangGraph의 조건부 라우팅을 담당합니다.
질문의 복잡도와 분류 결과에 따라 적절한 노드로 라우팅합니다.
"""

from typing import Dict, Any
from ..config import (
    NodeName, Strategy, Category, 
    get_strategy_from_state, get_category_from_state, get_categories_from_state,
    has_results, needs_llm_classification, is_fallback_search
)


def route_strategy(state: Dict[str, Any]) -> str:
    """전략 선택 후 다음 노드를 결정합니다"""
    strategy = get_strategy_from_state(state)
    
    if strategy == Strategy.SINGLE:
        return NodeName.SINGLE_CLASSIFY.value
    elif strategy == Strategy.MULTI:
        return NodeName.MULTI_CLASSIFY.value
    else:
        return NodeName.FALLBACK_SEARCH.value


def route_after_single_classify(state: Dict[str, Any]) -> str:
    """단일 분류 후 다음 노드를 결정합니다"""
    if needs_llm_classification(state):
        return NodeName.LLM_CLASSIFY.value
    else:
        return NodeName.SINGLE_SEARCH.value


def route_after_classification(state: Dict[str, Any]) -> str:
    """분류 완료 후 검색 노드를 결정합니다"""
    category = get_category_from_state(state)
    categories = get_categories_from_state(state)
    
    if categories and categories[0] != Category.FALLBACK.value:
        return NodeName.MULTI_SEARCH.value
    elif category == Category.OTHER.value:
        return NodeName.FALLBACK_SEARCH.value
    else:
        return NodeName.SINGLE_SEARCH.value


def route_after_search(state: Dict[str, Any]) -> str:
    """검색 완료 후 다음 노드를 결정합니다"""
    if has_results(state):
        return NodeName.RAG_GENERATE.value
    else:
        # 검색 결과가 없으면 fallback 시도
        search_method = state.get("search_method", "")
        if not is_fallback_search(search_method):
            return NodeName.FALLBACK_SEARCH.value
        else:
            return NodeName.RAG_GENERATE.value  # fallback도 실패했으면 빈 결과로 RAG 진행


def route_by_category(state: Dict[str, Any]) -> str:
    """카테고리에 따라 다음 노드를 동적으로 선택합니다 (OCP 준수)"""
    from ..config import get_node_name_from_category
    
    cat = get_category_from_state(state)
    return get_node_name_from_category(cat)
