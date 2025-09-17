"""
애플리케이션 설정

Pydantic을 사용하여 환경변수 기반 설정을 관리합니다.
"""

from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from enum import Enum
from typing import Dict, Any

class Settings(BaseSettings):
    """애플리케이션 설정"""
    model_config = ConfigDict(
        extra="ignore",
        env_file=".env",
        case_sensitive=True
    )

    # 공지사항 크롤링 파일 설정
    NOTICE_CRAWLING_FILE: str = "data/notice_db.txt"
    
    # 벡터DB 설정
    VECTOR_BACKEND: str = "chroma"  # "chroma" | "pinecone"
    CHROMA_DIR: str = "data/chroma"
    PINECONE_INDEX: str = "hana-index"
    PINECONE_NS: str = "default"
    
    # 임베딩 설정
    EMBEDDING_PROVIDER: str = "upstage"  # "openai" | "upstage"
    UPSTAGE_EMBEDDING_MODEL: str = "solar-embedding-1-large"
    
    # LLM 설정
    LLM_MODEL: str = "gpt-4o-mini"
    OPENAI_API_KEY: str = ""
    
    # 검색 설정
    TOP_K: int = 2


# ===== 검색 관련 설정 =====

class SearchConfig:
    """검색 관련 상수들을 중앙 관리"""
    # 벡터 검색 결과 수
    SINGLE_SEARCH_K = 5      # 단일 카테고리 검색
    MULTI_SEARCH_K = 5       # 다중 카테고리 검색 (각 카테고리당)
    FALLBACK_SEARCH_K = 5    # 전체 DB 검색 (fallback)
    
    # RAG 생성시 사용할 문서 수
    RAG_CONTEXT_DOCS = 5     # RAG 컨텍스트 구성시 사용할 문서 수
    FALLBACK_FORMAT_DOCS = 5 # 폴백 포맷시 사용할 문서 수
    
    # 다중 카테고리 검색시 각 카테고리당 최대 문서 수
    MULTI_CATEGORY_MAX_DOCS = 4


# ===== LangGraph 관련 Enum 정의 =====

class NodeName(Enum):
    """LangGraph 노드명을 정의합니다"""
    ROUTE_STRATEGY = "route_strategy"
    SINGLE_CLASSIFY = "single_classify"
    LLM_CLASSIFY = "llm_classify"
    MULTI_CLASSIFY = "multi_classify"
    SINGLE_SEARCH = "single_search"
    MULTI_SEARCH = "multi_search"
    FALLBACK_SEARCH = "fallback_search"
    RAG_GENERATE = "rag_generate"
    
    # 기존 호환성을 위한 카테고리별 노드명
    HANSUNG_NOTICE = "hansung_notice"
    SCHOLARSHIP = "scholarship"
    CAREER = "career"
    ACADEMIC = "academic"
    INTERNATIONAL = "international"
    EXTRACURRICULAR = "extracurricular"


class Strategy(Enum):
    """검색 전략을 정의합니다"""
    SINGLE = "single"
    MULTI = "multi"
    FALLBACK = "fallback"


class ClassificationMethod(Enum):
    """분류 방법을 정의합니다"""
    KEYWORD = "keyword"
    LANGGRAPH_LLM = "langgraph_llm"
    LLM_FALLBACK = "llm_fallback"
    LLM_ERROR = "llm_error"
    MULTI = "multi"
    MULTI_FALLBACK = "multi_fallback"
    FALLBACK = "fallback"


class SearchMethod(Enum):
    """검색 방법을 정의합니다"""
    SINGLE = "single"
    SINGLE_EMPTY = "single_empty"
    SINGLE_ERROR = "single_error"
    SINGLE_NO_STORE = "single_no_store"
    MULTI = "multi"
    MULTI_EMPTY = "multi_empty"
    FALLBACK = "fallback"
    FALLBACK_EMPTY = "fallback_empty"
    FALLBACK_ERROR = "fallback_error"
    FALLBACK_NO_STORE = "fallback_no_store"
    UNKNOWN = "unknown"


class RAGMethod(Enum):
    """RAG 생성 방법을 정의합니다"""
    LANGGRAPH_LLM = "langgraph_llm"
    FALLBACK_FORMAT = "fallback_format"
    NO_RESULTS = "no_results"


class Confidence(Enum):
    """신뢰도 수준을 정의합니다"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Category(Enum):
    """카테고리명을 정의합니다"""
    HANSUNG_NOTICE = "한성공지"
    SCHOLARSHIP = "장학"
    CAREER = "취업"
    ACADEMIC = "학사"
    INTERNATIONAL = "국제"
    EXTRACURRICULAR = "비교과"
    OTHER = "기타"
    FALLBACK = "fallback"


# ===== 유틸리티 함수들 =====

# 카테고리명을 노드명으로 변환하는 매핑
CATEGORY_TO_NODE_MAPPING: Dict[Category, NodeName] = {
    Category.HANSUNG_NOTICE: NodeName.HANSUNG_NOTICE,
    Category.SCHOLARSHIP: NodeName.SCHOLARSHIP,
    Category.CAREER: NodeName.CAREER,
    Category.ACADEMIC: NodeName.ACADEMIC,
    Category.INTERNATIONAL: NodeName.INTERNATIONAL,
    Category.EXTRACURRICULAR: NodeName.EXTRACURRICULAR,
    Category.OTHER: NodeName.FALLBACK_SEARCH,
    Category.FALLBACK: NodeName.FALLBACK_SEARCH
}


def get_node_name_from_category(category: str) -> str:
    """카테고리명으로부터 노드명을 반환합니다"""
    try:
        category_enum = Category(category)
        return CATEGORY_TO_NODE_MAPPING.get(category_enum, NodeName.FALLBACK_SEARCH).value
    except ValueError:
        return NodeName.FALLBACK_SEARCH.value


def get_enum_value(enum_class, value: str, default=None):
    """문자열 값을 enum으로 변환합니다"""
    try:
        return enum_class(value)
    except ValueError:
        return default


def is_fallback_search(search_method: str) -> bool:
    """검색 방법이 fallback인지 확인합니다"""
    return "fallback" in search_method.lower()


def has_results(state: Dict[str, Any]) -> bool:
    """상태에 검색 결과가 있는지 확인합니다"""
    results = state.get("results", [])
    return len(results) > 0


def needs_llm_classification(state: Dict[str, Any]) -> bool:
    """LLM 분류가 필요한지 확인합니다"""
    return state.get("needs_llm_classification", False)


def get_strategy_from_state(state: Dict[str, Any]) -> Strategy:
    """상태에서 전략을 추출합니다"""
    strategy_str = state.get("strategy", Strategy.SINGLE.value)
    return get_enum_value(Strategy, strategy_str, Strategy.SINGLE)


def get_category_from_state(state: Dict[str, Any]) -> str:
    """상태에서 카테고리를 추출합니다"""
    return state.get("category", Category.OTHER.value)


def get_categories_from_state(state: Dict[str, Any]) -> list:
    """상태에서 카테고리 목록을 추출합니다"""
    return state.get("categories", [Category.FALLBACK.value])
