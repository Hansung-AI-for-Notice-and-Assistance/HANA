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

def create_category_indexes():
    """카테고리별 벡터 인덱스 생성 함수 (다른 모듈에서 호출용)"""
    load_dotenv()
    
    # 설정 로드
    cfg = Settings()
    
    print("🚀 카테고리별 벡터 인덱스 생성 시작!")
    print(f"📁 텍스트 파일: {cfg.NOTICE_CRAWLING_FILE}")
    print(f"📁 Chroma 디렉토리: {cfg.CHROMA_DIR}")
    
    # 벡터 스토어 생성
    vector_store = HanaVectorStore(cfg.NOTICE_CRAWLING_FILE)
    
    # 카테고리별 벡터 인덱스 생성
    category_stores, categorized_docs = vector_store.create_category_batch_index()
    
    # 전체 벡터 스토어 생성
    print(f"\n🌐 전체 벡터 스토어 생성 중...")
    all_docs = []
    for category, docs in categorized_docs.items():
        all_docs.extend(docs)
    
    print(f"📚 전체 벡터 스토어 생성 중... ({len(all_docs)}개 문서)")
    
    # 전체 벡터 스토어 생성
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=vector_store.chunk_size,
        chunk_overlap=vector_store.chunk_overlap
    )
    split_docs = text_splitter.split_documents(all_docs)
    
    # 전체 벡터 스토어 생성
    all_dir = f"data/chroma/all"
    all_vector_store = Chroma.from_documents(
        documents=split_docs,
        embedding=vector_store._get_embeddings(),
        persist_directory=all_dir
    )
    
    print(f"✅ 전체 벡터 스토어 생성 완료! (경로: {all_dir})")
    
    print(f"\n📊 생성 완료 요약:")
    print(f"  - 총 {len(category_stores)}개 카테고리")
    for category in category_stores.keys():
        print(f"  - {category}")
    print(f"  - 전체 통합 벡터 스토어")
    
    print(f"\n📁 생성된 폴더 구조:")
    print("data/chroma/")
    print("├── all/     # 전체 통합 벡터 스토어")
    for category in category_stores.keys():
        print(f"├── {category}/     # {category} 전용 벡터 스토어")
    
    print(f"\n✅ 카테고리별 벡터 인덱스 생성 완료!")
    print(f"💡 이제 메인 애플리케이션에서 카테고리별 검색과 전체 검색을 사용할 수 있습니다.")
    
    return category_stores

def main():
    """직접 실행용 메인 함수"""
    create_category_indexes()

if __name__ == "__main__":
    main()
