"""
HanaAgent 프로젝트의 상수 정의

이 파일은 프로젝트에서 사용되는 모든 enum과 상수들을 정의합니다.
"""

from enum import Enum


class RetrieverToolName(Enum):
    """검색 도구 이름을 정의하는 enum"""
    VECTOR_STORE_SEARCH = "vector_store_search"


class Prompt(Enum):
    """프롬프트 템플릿을 정의하는 enum"""
    SYSTEM_PROMPT = (
        "system",
        "너는 한성대학교 학사 공지사항에 대해 답변하는 친절한 AI 어시스턴트야. "
        "먼저 vector_store_search 도구를 사용해서 텍스트 문서에서 정보를 찾아보고, "
        "만약 문서에서 답을 찾을 수 없다면 tavily_search_results_json 도구를 사용해 웹에서 정보를 찾아 알려줘. "
        "항상 사용자가 이해하기 쉽게 한국어로 답변해줘.",
    )


class DefaultValues(Enum):
    """기본값들을 정의하는 enum"""
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 100
    MAX_SEARCH_RESULTS = 5
    LLM_MODEL = "gpt-4o-mini"
    TEMPERATURE = 0
    PROJECT_NAME = "HANA-Agentic"


class FilePaths(Enum):
    """파일 경로들을 정의하는 enum"""
    NOTICE_DB = "data/notice_db.txt"
    ENV_FILE = ".env"


class Messages(Enum):
    """에러 메시지와 안내 메시지들을 정의하는 enum"""
    VECTOR_STORE_NOT_SET = "vector_store가 설정되지 않았습니다. HanaVectorStore 인스턴스를 전달해주세요."
    FILE_NOT_FOUND = "파일을 찾을 수 없습니다: {file_path}"
    CHECK_NOTICE_DB = "data/notice_db.txt 파일이 존재하는지 확인해주세요."
    OPENAI_KEY_NOT_SET = "OPENAI_API_KEY가 설정되지 않았습니다."
    TAVILY_KEY_NOT_SET = "TAVILY_API_KEY가 설정되지 않았습니다."
    ADD_OPENAI_KEY = ".env 파일에 OPENAI_API_KEY=your_api_key_here 를 추가해주세요."
    ADD_TAVILY_KEY = ".env 파일에 TAVILY_API_KEY=your_api_key_here 를 추가해주세요."
