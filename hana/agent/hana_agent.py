from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.tools.retriever import create_retriever_tool
import langsmith_config

from .prompts import SYSTEM_PROMPT
from ..vectorstore import HanaVectorStore
from ..config import Settings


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

    def _tools(self):
        """에이전트가 사용할 도구들을 생성합니다"""
        if self.vector_store is None:
            raise ValueError("vector_store가 설정되지 않았습니다. HanaVectorStore 인스턴스를 전달해주세요.")
        
        if self.vector_store.retriever is None:
            raise RuntimeError("벡터 스토어가 로드되지 않았습니다. 먼저 벡터 스토어를 생성하거나 로드해주세요.")
        
        # 벡터 스토어 검색 도구 생성
        retriever_tool = create_retriever_tool(
            self.vector_store.retriever,
            name="vector_store_search",
            description="Use this tool to search the vector store for information"
        )
        
        web_search_tool = TavilySearchResults(k=5)
        
        return [retriever_tool, web_search_tool]

    def run_with_observation(self, query: str):
        """실행 과정을 관찰할 수 있는 메서드 (LangChain 공식 verbose 옵션 사용)"""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )
        tools = self._tools()
        agent = create_tool_calling_agent(self.llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

        # 질의에 대한 답변을 실행 (verbose=True로 과정 출력)
        result = agent_executor.invoke({"input": query})
        return result["output"]

    def run(self, query: str) -> str:
        """스트리밍 없이 최종 결과만 반환하는 메서드"""
        try:
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    ("placeholder", "{chat_history}"),
                    ("human", "{input}"),
                    ("placeholder", "{agent_scratchpad}"),
                ]
            )
            tools = self._tools()
            agent = create_tool_calling_agent(self.llm, tools, prompt)
            agent_executor = AgentExecutor(agent=agent, tools=tools)

            result = agent_executor.invoke({"input": query})
            return result["output"]
        except Exception as e:
            print(f"❌ 에러 발생: {e}")
            return f"죄송합니다. 처리 중 오류가 발생했습니다: {str(e)}"
