from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
import langsmith_config
from langchain_teddynote.messages import stream_response

from .prompts import get_rag_prompts, get_classification_prompts
from .routing import (
    route_strategy, route_after_single_classify, route_after_classification, 
    route_after_search, route_by_category
)
from .nodes import (
    route_strategy_node, single_classify_node, llm_classify_node, 
    multi_classify_node, single_search_node, multi_search_node, 
    fallback_search_node, rag_generate_node
)
from .utils import initialize_vector_stores
from ..vectorstore import HanaVectorStore
from ..config import Settings, NodeName, Strategy, Category
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class State(TypedDict, total=False):
    """LangGraph 상태 정의"""
    messages: Annotated[list, add_messages]
    category: str
    categories: list
    results: list
    query: str
    vector_stores: dict
    strategy: str
    complexity_score: float
    classification_method: str
    confidence: str
    search_method: str
    rag_method: str
    needs_llm_classification: bool


def create_unified_hana_graph():
    """통합된 HANA LangGraph 생성 (단일/다중 카테고리 자동 판단)"""
    graph_builder = StateGraph(State)

    # 라우팅 및 분류 노드
    graph_builder.add_node(NodeName.ROUTE_STRATEGY.value, route_strategy_node)
    graph_builder.add_node(NodeName.SINGLE_CLASSIFY.value, single_classify_node)
    graph_builder.add_node(NodeName.LLM_CLASSIFY.value, llm_classify_node)
    graph_builder.add_node(NodeName.MULTI_CLASSIFY.value, multi_classify_node)
    
    # 검색 노드
    graph_builder.add_node(NodeName.SINGLE_SEARCH.value, single_search_node)
    graph_builder.add_node(NodeName.MULTI_SEARCH.value, multi_search_node)
    graph_builder.add_node(NodeName.FALLBACK_SEARCH.value, fallback_search_node)
    
    # RAG 생성 노드
    graph_builder.add_node(NodeName.RAG_GENERATE.value, rag_generate_node)

    # START -> 전략 선택
    graph_builder.add_edge(START, NodeName.ROUTE_STRATEGY.value)
    
    # 전략 선택 -> 분류 노드
    graph_builder.add_conditional_edges(
        NodeName.ROUTE_STRATEGY.value,
        route_strategy,
        {
            NodeName.SINGLE_CLASSIFY.value: NodeName.SINGLE_CLASSIFY.value,
            NodeName.MULTI_CLASSIFY.value: NodeName.MULTI_CLASSIFY.value,
            NodeName.FALLBACK_SEARCH.value: NodeName.FALLBACK_SEARCH.value
        }
    )
    
    # 단일 분류 -> LLM 분류 또는 단일 검색
    graph_builder.add_conditional_edges(
        NodeName.SINGLE_CLASSIFY.value,
        route_after_single_classify,
        {
            NodeName.LLM_CLASSIFY.value: NodeName.LLM_CLASSIFY.value,
            NodeName.SINGLE_SEARCH.value: NodeName.SINGLE_SEARCH.value
        }
    )
    
    # LLM 분류 -> 검색 노드
    graph_builder.add_conditional_edges(
        NodeName.LLM_CLASSIFY.value,
        route_after_classification,
        {
            NodeName.SINGLE_SEARCH.value: NodeName.SINGLE_SEARCH.value,
            NodeName.MULTI_SEARCH.value: NodeName.MULTI_SEARCH.value,
            NodeName.FALLBACK_SEARCH.value: NodeName.FALLBACK_SEARCH.value
        }
    )
    
    # 다중 분류 -> 검색 노드
    graph_builder.add_conditional_edges(
        NodeName.MULTI_CLASSIFY.value,
        route_after_classification,
        {
            NodeName.SINGLE_SEARCH.value: NodeName.SINGLE_SEARCH.value,
            NodeName.MULTI_SEARCH.value: NodeName.MULTI_SEARCH.value,
            NodeName.FALLBACK_SEARCH.value: NodeName.FALLBACK_SEARCH.value
        }
    )
    
    # 검색 노드 -> RAG 생성 또는 fallback
    graph_builder.add_conditional_edges(
        NodeName.SINGLE_SEARCH.value,
        route_after_search,
        {
            NodeName.RAG_GENERATE.value: NodeName.RAG_GENERATE.value,
            NodeName.FALLBACK_SEARCH.value: NodeName.FALLBACK_SEARCH.value
        }
    )
    
    graph_builder.add_conditional_edges(
        NodeName.MULTI_SEARCH.value,
        route_after_search,
        {
            NodeName.RAG_GENERATE.value: NodeName.RAG_GENERATE.value,
            NodeName.FALLBACK_SEARCH.value: NodeName.FALLBACK_SEARCH.value
        }
    )
    
    graph_builder.add_conditional_edges(
        NodeName.FALLBACK_SEARCH.value,
        route_after_search,
        {
            NodeName.RAG_GENERATE.value: NodeName.RAG_GENERATE.value
        }
    )
    
    # RAG 생성 -> END
    graph_builder.add_edge(NodeName.RAG_GENERATE.value, END)

    return graph_builder.compile()


class HanaAgent:
    """한성대학교 학사 공지사항 AI 어시스턴트"""
    
    def __init__(
        self, 
        project_name: str = "HANA-Agentic",
        llm_model: str = None, 
        vector_store: HanaVectorStore = None
    ):
        """
        Args:
            project_name: LangSmith 프로젝트 이름
            llm_model: 사용할 LLM 모델 (None이면 설정에서 가져옴)
            vector_store: 벡터 스토어 인스턴스
        """
        # 설정 로드
        settings = Settings()
        
        # llm_model이 None이면 설정에서 가져옴
        if llm_model is None:
            llm_model = settings.LLM_MODEL
            
        langsmith_config.langsmith(project_name)
        self.llm = ChatOpenAI(model=llm_model, temperature=0)
        self.vector_store = vector_store
        
        # LangGraph 초기화
        self.vector_stores = initialize_vector_stores()
        self.graph = create_unified_hana_graph()
        print("✅ LangGraph 에이전트 초기화 완료")


    def run_with_observation(self, query: str):
        """실행 과정을 관찰할 수 있는 메서드"""
        print("⚠️ run_with_observation은 LangGraph 디버그 모드로 대체되었습니다.")
        return self._run_with_debug(query)

    def run(self, query: str) -> str:
        """사용자 질의를 처리합니다"""
        return self._run_langgraph(query)
    
    def _run_langgraph(self, query: str) -> str:
        """LangGraph 기반 질의 처리"""
        # 초기 상태 설정
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "vector_stores": self.vector_stores,
            "query": query
        }
        
        try:
            # 통합된 그래프 실행
            result = self.graph.invoke(initial_state)
            
            # 마지막 AI 메시지 반환
            for message in reversed(result["messages"]):
                if isinstance(message, AIMessage):
                    return message.content
            
            return "죄송합니다. 처리 중 오류가 발생했습니다."
            
        except Exception as e:
            print(f"❌ LangGraph 에이전트 실행 오류: {e}")
            return f"죄송합니다. 처리 중 오류가 발생했습니다: {str(e)}"
    
    
    def _run_with_debug(self, query: str) -> str:
        """디버그 정보와 함께 사용자 질의를 처리합니다 (LangGraph 방식)"""
        
        print(f"🔍 질의 처리 시작: {query}")
        print("=" * 60)
        
        # 초기 상태 설정 (디버그 정보 수집용)
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "vector_stores": self.vector_stores,
            "query": query
        }
        
        try:
            # 통합된 그래프 실행
            result = self.graph.invoke(initial_state)
            
            # 디버그 정보 출력
            print(f"📋 처리 결과:")
            print(f"  - 전략: {result.get('strategy', 'unknown')}")
            print(f"  - 복잡도: {result.get('complexity_score', 0):.2f}")
            print(f"  - 분류 방법: {result.get('classification_method', 'unknown')}")
            print(f"  - 검색 방법: {result.get('search_method', 'unknown')}")
            print(f"  - RAG 방법: {result.get('rag_method', 'unknown')}")
            print(f"  - 검색 결과 수: {len(result.get('results', []))}")
            
            # 실제 처리는 run() 메서드 사용
            return self.run(query)
            
        except Exception as e:
            print(f"❌ 디버그 모드 실행 오류: {e}")
            # 디버그가 실패해도 일반 실행은 시도
            return self.run(query)
