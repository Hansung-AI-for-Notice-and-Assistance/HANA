"""
카테고리별 벡터 인덱스 생성 스크립트

텍스트 파일 기반으로 카테고리별 벡터 스토어를 생성합니다.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# 현재 파일의 부모 디렉토리를 Python 경로에 추가
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from hana.vectorstore import HanaVectorStore
from hana.config import Settings

def main():
    """카테고리별 벡터 인덱스 생성 메인 함수"""
    load_dotenv()
    
    # 설정 로드
    cfg = Settings()
    
    print("🚀 카테고리별 벡터 인덱스 생성 시작!")
    print(f"📁 텍스트 파일: {cfg.NOTICE_CRAWLING_FILE}")
    print(f"📁 Chroma 디렉토리: {cfg.CHROMA_DIR}")
    
    # 벡터 스토어 생성
    vector_store = HanaVectorStore(cfg.NOTICE_CRAWLING_FILE)
    
    # 카테고리별 벡터 인덱스 생성
    category_stores = vector_store.create_category_batch_index()
    
    print(f"\n📊 생성 완료 요약:")
    print(f"  - 총 {len(category_stores)}개 카테고리")
    for category in category_stores.keys():
        print(f"  - {category}")
    
    print(f"\n📁 생성된 폴더 구조:")
    print("chroma_db/")
    for category in category_stores.keys():
        print(f"├── {category}/     # {category} 전용 벡터 스토어")
    
    print(f"\n✅ 카테고리별 벡터 인덱스 생성 완료!")
    print(f"💡 이제 메인 애플리케이션에서 카테고리별 검색을 사용할 수 있습니다.")

if __name__ == "__main__":
    main()
