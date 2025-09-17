"""
유틸리티 함수들

벡터 스토어 관리, 테스트, 디버깅 등의 유틸리티 함수들을 제공합니다.
"""

import os
from typing import Dict, List, Any
from dotenv import load_dotenv
from .categories import get_available_categories, get_category_info


def initialize_vector_stores() -> Dict[str, Any]:
    """카테고리별 벡터 스토어와 전체 벡터 스토어를 초기화합니다 (조건부 import 방식, 협업을 위한 로직)"""
    
    # 환경변수 재로드
    load_dotenv()
    
    # HanaVectorStore 사용 가능한지 확인
    use_hana_vectorstore = False
    try:
        from ..vectorstore import HanaVectorStore
        from ..config import Settings
        settings = Settings()
        use_hana_vectorstore = True
        print("✅ HanaVectorStore 사용 가능")
    except ImportError as e:
        print(f"⚠️ HanaVectorStore 사용 불가 - 직접 Chroma 사용: {e}")
        # 기본 설정값 사용
        class DefaultSettings:
            CHROMA_PERSIST_DIRECTORY = "data/chroma/hana_index"
            EMBEDDING_PROVIDER = "upstage"
            UPSTAGE_EMBEDDING_MODEL = "solar-embedding-1-large"
        settings = DefaultSettings()
    except Exception as e:
        print(f"⚠️ Settings 로드 실패, 기본값 사용: {e}")
        class DefaultSettings:
            CHROMA_PERSIST_DIRECTORY = "data/chroma/hana_index"
            EMBEDDING_PROVIDER = "upstage"
            UPSTAGE_EMBEDDING_MODEL = "solar-embedding-1-large"
        settings = DefaultSettings()
    
    vector_stores = {}
    categories = get_available_categories()
    
    print(f"🎯 총 {len(categories)}개 카테고리 + 전체 벡터DB 초기화 중...")
    for category in categories:
        category_info = get_category_info(category)
        print(f"  - {category_info['emoji']} {category}: {category_info['description']}")
    print(f"  - 🔍 all: 전체 통합 벡터DB")
    
    # 프로젝트 루트 디렉토리 설정
    project_root = os.getcwd()  # 현재 디렉토리가 프로젝트 루트
    
    # 카테고리별 벡터 스토어 로드
    def load_category_vector_store(category):
        """개별 카테고리 벡터 스토어 로드 (에러 처리 포함)"""
        try:
            category_dir = os.path.join(project_root, "data", "chroma", category)
            if not os.path.exists(category_dir):
                print(f"⚠️ {category} 카테고리 벡터 스토어가 없습니다: {category_dir}")
                return None
                
            if use_hana_vectorstore:
                # HanaVectorStore 사용
                vector_store = HanaVectorStore("")  # 빈 파일 경로로 초기화
                retriever = vector_store.load_vector_store(category_dir)
                print(f"✅ {category} 카테고리 벡터 스토어 로드 완료 (HanaVectorStore)")
            else:
                # 현재 방식: 직접 Chroma 사용
                from langchain_community.vectorstores import Chroma
                from langchain_upstage import UpstageEmbeddings
                
                # 임베딩 모델 초기화
                embeddings = UpstageEmbeddings(
                    model=getattr(settings, 'UPSTAGE_EMBEDDING_MODEL', 'solar-embedding-1-large'),
                    upstage_api_key=os.getenv("UPSTAGE_API_KEY")
                )
                
                # 벡터 스토어 로드
                vector_store = Chroma(
                    persist_directory=category_dir,
                    embedding_function=embeddings
                )
                retriever = vector_store.as_retriever()
                print(f"✅ {category} 카테고리 벡터 스토어 로드 완료 (직접 Chroma)")
            
            return retriever
        except Exception as e:
            print(f"❌ {category} 카테고리 벡터 스토어 로드 실패: {e}")
            return None
    
    for category in categories:
        retriever = load_category_vector_store(category)
        if retriever:
            vector_stores[category] = retriever
    
    # 전체 벡터 스토어 로드 (fallback용)
    try:
        all_dir = os.path.join(project_root, "data", "chroma", "all")
        if os.path.exists(all_dir):
            if use_hana_vectorstore:
                # HanaVectorStore 사용
                vector_store = HanaVectorStore("")  # 빈 파일 경로로 초기화
                retriever = vector_store.load_vector_store(all_dir)
                print(f"✅ 전체 벡터 스토어 로드 완료 (HanaVectorStore)")
            else:
                # 직접 Chroma 사용
                from langchain_community.vectorstores import Chroma
                from langchain_upstage import UpstageEmbeddings
                
                # 임베딩 모델 초기화
                embeddings = UpstageEmbeddings(
                    model=getattr(settings, 'UPSTAGE_EMBEDDING_MODEL', 'solar-embedding-1-large'),
                    upstage_api_key=os.getenv("UPSTAGE_API_KEY")
                )
                
                # 벡터 스토어 로드
                vector_store = Chroma(
                    persist_directory=all_dir,
                    embedding_function=embeddings
                )
                retriever = vector_store.as_retriever()
                print(f"✅ 전체 벡터 스토어 로드 완료 (직접 Chroma)")
            
            vector_stores["all"] = retriever
        else:
            print(f"⚠️ 전체 벡터 스토어가 없습니다: {all_dir}")
    except Exception as e:
        print(f"❌ 전체 벡터 스토어 로드 실패: {e}")
    
    return vector_stores


def check_vector_stores():
    """로드된 벡터 스토어 상태를 확인합니다 (카테고리별 + 전체 벡터DB 지원)"""
    print("📊 벡터 스토어 상태 확인:")
    print("=" * 50)
    
    project_root = os.getcwd()  # 현재 디렉토리가 프로젝트 루트
    
    categories = get_available_categories()
    
    total_docs = 0
    
    # 카테고리별 벡터 스토어 확인
    for category in categories:
        category_info = get_category_info(category)
        # 프로젝트 루트 기준 절대 경로 사용
        category_dir = os.path.join(project_root, "data", "chroma", category)
        
        if os.path.exists(category_dir):
            files = os.listdir(category_dir)
            file_count = len(files)
            total_docs += file_count
            
            print(f"✅ {category_info['emoji']} {category}: {category_dir}")
            print(f"   └── 파일 개수: {file_count}개")
            print(f"   └── 설명: {category_info['description']}")
        else:
            print(f"❌ {category_info['emoji']} {category}: {category_dir} (없음)")
            print(f"   └── 설명: {category_info['description']}")
    
    # 전체 벡터 스토어 확인
    all_dir = os.path.join(project_root, "data", "chroma", "all")
    if os.path.exists(all_dir):
        files = os.listdir(all_dir)
        file_count = len(files)
        total_docs += file_count
        
        print(f"✅ 🔍 all: {all_dir}")
        print(f"   └── 파일 개수: {file_count}개")
        print(f"   └── 설명: 전체 통합 벡터DB (fallback용)")
    else:
        print(f"❌ 🔍 all: {all_dir} (없음)")
        print(f"   └── 설명: 전체 통합 벡터DB (fallback용)")
    
    print(f"\n📈 총 문서 수: {total_docs}개")
    print("\n💡 벡터 스토어가 없다면 다음 명령어를 실행하세요:")
    print("   python hana/create_category_index.py")


