"""
HanaVectorStore - 벡터 스토어 클래스
"""

import os
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.tools.retriever import create_retriever_tool


class HanaVectorStore:
    """한성대학교 벡터 스토어"""
    
    def __init__(self, load_text_file: str, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.load_text_file = load_text_file
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_store = None
        self.retriever = None
        
    def create_vector_store(self):
        """벡터 스토어를 생성합니다"""
        # 텍스트 로더 생성
        loader = TextLoader(self.load_text_file)

        # 텍스트 분할기를 사용하여 문서를 분할
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, 
            chunk_overlap=self.chunk_overlap
        )

        # 문서를 로드하고 분할
        split_docs = loader.load_and_split(text_splitter)

        # VectorStore를 생성
        self.vector_store = FAISS.from_documents(split_docs, OpenAIEmbeddings())
        
        # Retriever를 생성
        self.retriever = self.vector_store.as_retriever()
        
        return self.retriever

    def load_vector_store(self, index_dir: str):
        """기존 벡터 스토어를 로드합니다"""
        if not os.path.isdir(index_dir):
            raise FileNotFoundError(f"Vector store index not found: {index_dir}")
            
        self.vector_store = FAISS.load_local(
            folder_path=index_dir,
            embeddings=OpenAIEmbeddings(),
            allow_dangerous_deserialization=True
        )
        self.retriever = self.vector_store.as_retriever()
        return self.retriever

    def save_vector_store(self, index_dir: str):
        """벡터 스토어를 저장합니다"""
        if self.vector_store is None:
            raise RuntimeError("No vector store to save. Create first.")
            
        os.makedirs(index_dir, exist_ok=True)
        self.vector_store.save_local(index_dir)

