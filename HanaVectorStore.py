from constants import RetrieverToolName, DefaultValues

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.tools.retriever import create_retriever_tool

class HanaVectorStore:
    def __init__(self, load_text_file: str, chunk_size: int = DefaultValues.CHUNK_SIZE.value, chunk_overlap: int = DefaultValues.CHUNK_OVERLAP.value):
        self.load_text_file = load_text_file
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever = self.create_vector_store(load_text_file, chunk_size, chunk_overlap)

    def create_vector_store(
            self,
            load_text_file: str, 
            chunk_size: int, 
            chunk_overlap: int
        ):
        # 텍스트 로더 생성
        loader = TextLoader(load_text_file)

        # 텍스트 분할기를 사용하여 문서를 분할
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # 문서를 로드하고 분할
        split_docs = loader.load_and_split(text_splitter)

        # VectorStore를 생성
        vector = FAISS.from_documents(split_docs, OpenAIEmbeddings())

        # Retriever를 생성
        retriever = vector.as_retriever()

        return retriever

    def create_retriever_tool(self, max_results: int = DefaultValues.MAX_SEARCH_RESULTS.value):
        web_search_tool = TavilySearchResults(k=max_results)
        retriever_tool = create_retriever_tool(
            self.retriever,
            name=RetrieverToolName.VECTOR_STORE_SEARCH.value,
            description="Use this tool to search the vector store for information"
        )
        tools = [retriever_tool, web_search_tool]
        return tools