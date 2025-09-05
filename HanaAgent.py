from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent
from langchain.agents import AgentExecutor
from langchain_teddynote.messages import AgentStreamParser
from langchain_teddynote import logging
from HanaVectorStore import HanaVectorStore
from constants import Prompt, DefaultValues, Messages

class HanaAgent:
    def __init__(self,
        project_name: str = DefaultValues.PROJECT_NAME.value,
        llm_model: str = DefaultValues.LLM_MODEL.value,
        vector_store: HanaVectorStore = None
    ):
        logging.langsmith(project_name)
        self.llm = ChatOpenAI(model=llm_model, temperature=DefaultValues.TEMPERATURE.value)
        self.vector_store = vector_store

    def run_with_observation(self, query: str):
        if self.vector_store is None:
            raise ValueError(Messages.VECTOR_STORE_NOT_SET.value)
        
        prompt = ChatPromptTemplate.from_messages(
            [
                Prompt.SYSTEM_PROMPT.value,
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )
        tools = self.vector_store.create_retriever_tool()
        agent = create_tool_calling_agent(self.llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

        # 각 단계별 출력을 위한 파서 생성
        agent_stream_parser = AgentStreamParser()

        # 질의에 대한 답변을 스트리밍으로 출력 요청
        result = agent_executor.stream(
            {"input": query}
        )

        for step in result:
            # 중간 단계를 parser 를 사용하여 단계별로 출력
            agent_stream_parser.process_agent_steps(step)
    
    def run(self, query: str):
        """스트리밍 없이 최종 결과만 반환"""
        if self.vector_store is None:
            raise ValueError(Messages.VECTOR_STORE_NOT_SET.value)
        
        prompt = ChatPromptTemplate.from_messages(
            [
                Prompt.SYSTEM_PROMPT.value,
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )
        tools = self.vector_store.create_retriever_tool()
        agent = create_tool_calling_agent(self.llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

        # 질의에 대한 답변을 invoke로 실행
        result = agent_executor.invoke({"input": query})
        return result['output']

