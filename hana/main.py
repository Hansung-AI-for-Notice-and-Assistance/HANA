import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# 현재 파일의 부모 디렉토리를 Python 경로에 추가
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from hana.config import Settings
from hana.vectorstore import HanaVectorStore
from hana.agent.hana_agent import HanaAgent
from hana.create_category_index import create_category_indexes


def build_agent(cfg: Settings = None):
    """에이전트를 생성합니다"""
    load_dotenv()
    if cfg is None:
        cfg = Settings()
    
    # 벡터 스토어 생성
    vector_store = HanaVectorStore(cfg.NOTICE_CRAWLING_FILE)
    
    # 카테고리별 벡터 스토어가 있는지 확인
    # 상대 경로를 절대 경로로 변환
    chroma_abs_path = os.path.abspath(cfg.CHROMA_DIR)
    category_dir = f"{chroma_abs_path}/한성공지"  # 대표 카테고리로 확인
    if not os.path.isdir(category_dir):
        print(f"📚 카테고리별 벡터 인덱스가 없습니다. 새로 생성합니다...")
        print(f"📁 대상 파일: {cfg.NOTICE_CRAWLING_FILE}")
        
        # 카테고리별 벡터 인덱스 생성 (전체 배치 처리)
        category_stores = create_category_indexes()
        
        print(f"✅ 카테고리별 벡터 인덱스 생성 완료! ({len(category_stores)}개 카테고리)")
        
        # 생성된 벡터 스토어를 로드
        vector_store.load_vector_store(category_dir)
    else:
        print(f"📚 기존 카테고리별 벡터 인덱스를 사용합니다: {chroma_abs_path}")
        # 기존 벡터 스토어 로드 (대표 카테고리)
        vector_store.load_vector_store(category_dir)
    
    # 에이전트 생성 (LangGraph 기반)
    return HanaAgent(
        llm_model=cfg.LLM_MODEL, 
        vector_store=vector_store
    )


if __name__ == "__main__":
    """로컬 실행용"""
    try:
        agent = build_agent()
        print("🤖 HanaAgent가 성공적으로 생성되었습니다!")
        print("=" * 50)
        
        # 테스트 질문
        query = "2학기 수강신청 일정 알려줘"
        print(f"❓ 질문: {query}")
        print("=" * 50)
        
        # LangGraph 방식으로 실행 (디버그 모드)
        response = agent._run_with_debug(query)
        print(f"🤖 응답: {response}")
        
        print("\n" + "=" * 50)
        print("✅ 실행 완료!")
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {e}")
        print("환경변수 설정을 확인해주세요.")