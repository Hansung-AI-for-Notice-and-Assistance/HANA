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


def build_agent(cfg: Settings = None):
    """에이전트를 생성합니다"""
    load_dotenv()
    if cfg is None:
        cfg = Settings()
    
    # 벡터 스토어 생성
    vector_store = HanaVectorStore(cfg.NOTICE_CRAWLING_FILE)
    
    # Chroma 인덱스가 있는지 확인
    if not os.path.isdir(cfg.CHROMA_DIR):
        print(f"📚 Chroma 인덱스가 없습니다. 새로 생성합니다: {cfg.CHROMA_DIR}")
        vector_store.create_vector_store()
        vector_store.save_vector_store(cfg.CHROMA_DIR)
        print("✅ Chroma 인덱스 생성 완료!")
    else:
        print(f"📚 기존 Chroma 인덱스를 로드합니다: {cfg.CHROMA_DIR}")
        vector_store.load_vector_store(cfg.CHROMA_DIR)
    
    # 에이전트 생성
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
        
        # 스트리밍 방식으로 실행
        agent.run_with_observation(query)
        
        print("\n" + "=" * 50)
        print("✅ 실행 완료!")
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {e}")
        print("환경변수 설정을 확인해주세요.")