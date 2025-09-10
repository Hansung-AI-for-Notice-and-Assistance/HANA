"""
애플리케이션 설정

Pydantic을 사용하여 환경변수 기반 설정을 관리합니다.
"""

from pydantic_settings import BaseSettings
from pydantic import ConfigDict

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
    VECTOR_BACKEND: str = "faiss"  # "faiss" | "pinecone"
    FAISS_DIR: str = "data/faiss/hana_index"
    PINECONE_INDEX: str = "hana-index"
    PINECONE_NS: str = "default"
    
    # 임베딩 설정
    EMBEDDING_PROVIDER: str = "openai"  # "openai" | "upstage"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # LLM 설정
    LLM_MODEL: str = "gpt-4o-mini"
    
    # 검색 설정
    TOP_K: int = 2
