"""
HanaVectorStore - 벡터 스토어 클래스
"""

import os
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_upstage import UpstageEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.tools.retriever import create_retriever_tool
from langchain_core.documents import Document
from .config import Settings


class HanaVectorStore:
    """한성대학교 벡터 스토어"""
    
    def __init__(self, load_text_file: str, chunk_size: int = 1500, chunk_overlap: int = 100):
        load_dotenv()
        self.settings = Settings()
        self.load_text_file = load_text_file
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_store = None
        self.retriever = None
    
    def _get_embeddings(self):
        """임베딩 모델 초기화"""
        if self.settings.EMBEDDING_PROVIDER == "upstage":
            # Upstage API 키 확인
            if not os.getenv("UPSTAGE_API_KEY"):
                raise ValueError("UPSTAGE_API_KEY가 설정되지 않았습니다. .env 파일에 UPSTAGE_API_KEY를 추가해주세요.")
            
            return UpstageEmbeddings(
                model=self.settings.UPSTAGE_EMBEDDING_MODEL,
                upstage_api_key=os.getenv("UPSTAGE_API_KEY")
            )
        else:
            # OpenAI 임베딩 (폴백)
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings()
        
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
        self.vector_store = Chroma.from_documents(
            documents=split_docs, 
            embedding=self._get_embeddings(),
            persist_directory="data/chroma"
        )
        
        # Retriever를 생성
        self.retriever = self.vector_store.as_retriever()
        
        return self.retriever

    def load_vector_store(self, index_dir: str):
        """기존 벡터 스토어를 로드합니다"""
        if not os.path.isdir(index_dir):
            raise FileNotFoundError(f"Vector store index not found: {index_dir}")
            
        self.vector_store = Chroma(
            persist_directory=index_dir,
            embedding_function=self._get_embeddings()
        )
        self.retriever = self.vector_store.as_retriever()
        return self.retriever

    def save_vector_store(self, index_dir: str):
        """벡터 스토어를 저장합니다"""
        if self.vector_store is None:
            raise RuntimeError("No vector store to save. Create first.")
            
        os.makedirs(index_dir, exist_ok=True)
        # Chroma는 persist_directory로 자동 저장되므로 별도 저장 불필요
        print(f"✅ 벡터 스토어가 {index_dir}에 저장되었습니다.")
    
    def parse_notice_file(self, file_path: str):
        """텍스트 파일에서 공지사항들을 파싱하여 카테고리별로 분류"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # "===== Notice DB Start =====" 이후의 내용을 가져오고, "--------------------------------------------------"로 공지사항들을 분리
        if "===== Notice DB Start =====" in content:
            content_after_start = content.split("===== Notice DB Start =====")[1]
        else:
            content_after_start = content
        
        notices = content_after_start.split("--------------------------------------------------")
        print(f"📋 총 {len(notices)}개의 공지사항 블록 발견")
        
        categorized_docs = {}
        processed_count = 0
        skipped_count = 0
        
        for i, notice in enumerate(notices):
            if not notice.strip():
                skipped_count += 1
                continue
                
            # 카테고리 추출
            category = self._extract_category(notice)
            if not category:
                print(f"⚠️ {i+1}번째 공지사항: 카테고리를 찾을 수 없음")
                skipped_count += 1
                continue
                
            # Document 생성
            doc = self._create_document_from_notice(notice, category)
            if not doc:
                print(f"⚠️ {i+1}번째 공지사항: Document 생성 실패")
                skipped_count += 1
                continue
            
            if category not in categorized_docs:
                categorized_docs[category] = []
            categorized_docs[category].append(doc)
            processed_count += 1
            
            if processed_count <= 5:  # 처음 5개만 상세 로그
                print(f"✅ {i+1}번째 공지사항: {category} 카테고리 - {doc.metadata.get('title', '제목없음')}")
        
        print(f"📊 처리 결과: {processed_count}개 성공, {skipped_count}개 건너뜀")
        return categorized_docs
    
    def _extract_category(self, notice_text: str):
        """공지사항 텍스트에서 카테고리 추출"""
        lines = notice_text.strip().split('\n')
        for line in lines:
            if line.startswith('카테고리:'):
                return line.replace('카테고리:', '').strip()
        return None
    
    def _create_document_from_notice(self, notice_text: str, category: str):
        """공지사항 텍스트를 Document 객체로 변환"""
        lines = notice_text.strip().split('\n')
        
        # 제목, 내용, ID, 날짜 추출
        title = ""
        content = ""
        post_id = ""
        created_date = ""
        updated_date = ""
        
        for line in lines:
            if line.startswith('ID:'):
                post_id = line.replace('ID:', '').strip()
            elif line.startswith('제목:'):
                title = line.replace('제목:', '').strip()
            elif line.startswith('내용:'):
                content_start = notice_text.find('내용:')
                content = notice_text[content_start + 3:].strip()
                break
            elif line.startswith('생성일:'):
                created_date = line.replace('생성일:', '').strip()
            elif line.startswith('수정일:'):
                updated_date = line.replace('수정일:', '').strip()
        
        # 필수 필드 검증
        if not title or not post_id:
            print(f"⚠️ Document 생성 실패 - 제목: '{title}', ID: '{post_id}'")
            return None
        
        # 날짜 정보 처리 (없으면 현재 시간 사용)
        from datetime import datetime
        current_time = datetime.now()
        if not created_date:
            created_date = current_time.isoformat()
            created_timestamp = int(current_time.timestamp())
        else:
            # ISO 형식을 timestamp로 변환
            try:
                created_timestamp = int(datetime.fromisoformat(created_date.replace('Z', '+00:00')).timestamp())
            except:
                created_timestamp = int(current_time.timestamp())
        
        if not updated_date:
            updated_date = current_time.isoformat()
            updated_timestamp = int(current_time.timestamp())
        else:
            try:
                updated_timestamp = int(datetime.fromisoformat(updated_date.replace('Z', '+00:00')).timestamp())
            except:
                updated_timestamp = int(current_time.timestamp())
        
        # Document 생성
        page_content = f"제목: {title}\n\n내용: {content}"
        metadata = {
            'post_id': post_id,
            'title': title,
            'category': category,
            'created_date': created_date,
            'updated_date': updated_date,
            'created_timestamp': created_timestamp,
            'updated_timestamp': updated_timestamp
        }
        
        return Document(page_content=page_content, metadata=metadata)
    
    def create_category_vector_stores(self, categorized_docs: dict):
        """카테고리별 벡터 스토어 생성 (중복 방지 포함)"""
        category_stores = {}
        
        for category, docs in categorized_docs.items():
            print(f"📚 {category} 카테고리 벡터 스토어 생성 중... ({len(docs)}개 문서)")
            
            # 중복 확인 및 필터링
            unique_docs = self.check_duplicates(docs, category)
            
            if not unique_docs:
                print(f"  ⏭️ {category} 카테고리: 새 문서가 없어 건너뜁니다.")
                continue
            
            # 텍스트 분할
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            split_docs = text_splitter.split_documents(unique_docs)
            
            # 카테고리별 벡터 스토어 생성 또는 업데이트
            category_dir = f"data/chroma/{category}"
            
            if os.path.exists(category_dir):
                # 기존 벡터 스토어에 새 문서 추가
                print(f"  🔄 기존 벡터 스토어에 새 문서 추가 중...")
                vector_store = Chroma(
                    persist_directory=category_dir,
                    embedding_function=self._get_embeddings()
                )
                vector_store.add_documents(split_docs)
            else:
                # 새로운 벡터 스토어 생성
                print(f"  🆕 새로운 벡터 스토어 생성 중...")
                vector_store = Chroma.from_documents(
                    documents=split_docs,
                    embedding=self._get_embeddings(),
                    persist_directory=category_dir
                )
            
            category_stores[category] = vector_store.as_retriever()
            print(f"✅ {category} 카테고리 벡터 스토어 생성 완료! (경로: {category_dir})")
        
        return category_stores
    
    def cleanup_old_documents(self, days_threshold: int = 365):
        """오래된 문서들을 벡터 스토어에서 삭제"""
        from datetime import datetime, timedelta
        from langchain_chroma import Chroma
        
        print(f"🧹 {days_threshold}일 이상 된 문서 정리 시작...")
        
        # 기준 날짜 계산 (Unix timestamp로 변환)
        cutoff_date = datetime.now() - timedelta(days=days_threshold)
        cutoff_timestamp = int(cutoff_date.timestamp())
        
        total_deleted = 0
        
        # 각 카테고리별 벡터 스토어 정리
        chroma_dir = "data/chroma"
        if not os.path.exists(chroma_dir):
            print("벡터 스토어 디렉토리가 존재하지 않습니다.")
            return 0
            
        for category_dir in os.listdir(chroma_dir):
            category_path = os.path.join(chroma_dir, category_dir)
            if not os.path.isdir(category_path):
                continue
                
            print(f"  📁 {category_dir} 카테고리 정리 중...")
            
            try:
                # 기존 벡터 스토어 로드
                vector_store = Chroma(
                    persist_directory=category_path,
                    embedding_function=self._get_embeddings()
                )
                
                # 오래된 문서들 찾기
                old_docs = vector_store.get(
                    where={"created_timestamp": {"$lt": cutoff_timestamp}}
                )
                
                if old_docs['ids']:
                    print(f"    🗑️ {len(old_docs['ids'])}개 오래된 문서 삭제")
                    vector_store.delete(ids=old_docs['ids'])
                    total_deleted += len(old_docs['ids'])
                else:
                    print(f"    ✅ 삭제할 오래된 문서 없음")
                    
            except Exception as e:
                print(f"    ❌ {category_dir} 카테고리 정리 실패: {e}")
        
        print(f"🎉 총 {total_deleted}개 오래된 문서 삭제 완료!")
        return total_deleted
    
    def check_duplicates(self, new_docs: list, category: str):
        """중복 문서 확인 및 필터링"""
        from langchain_chroma import Chroma
        
        print(f"🔍 {category} 카테고리 중복 확인 중...")
        
        # 기존 벡터 스토어 경로
        category_dir = f"data/chroma/{category}"
        
        if not os.path.exists(category_dir):
            print(f"  📁 {category} 카테고리 벡터 스토어가 없습니다. 모든 문서를 새로 추가합니다.")
            return new_docs
        
        try:
            # 기존 벡터 스토어 로드
            existing_store = Chroma(
                persist_directory=category_dir,
                embedding_function=self._get_embeddings()
            )
            
            # 기존 문서들의 post_id 가져오기
            existing_docs = existing_store.get()
            existing_ids = set(existing_docs['metadatas'][i]['post_id'] for i in range(len(existing_docs['metadatas'])))
            
            # 중복되지 않은 새 문서들만 필터링
            unique_docs = []
            duplicate_count = 0
            
            for doc in new_docs:
                if doc.metadata['post_id'] in existing_ids:
                    duplicate_count += 1
                else:
                    unique_docs.append(doc)
            
            print(f"  📊 총 {len(new_docs)}개 문서 중 {duplicate_count}개 중복, {len(unique_docs)}개 새 문서")
            
            return unique_docs
            
        except Exception as e:
            print(f"  ❌ 중복 확인 실패: {e}")
            return new_docs
    
    def create_category_batch_index(self):
        """배치 처리용 카테고리별 벡터 인덱스 생성 (중복 방지 및 정리 포함)"""
        print("🔄 텍스트 파일에서 공지사항 파싱 중...")
        categorized_docs = self.parse_notice_file(self.load_text_file)
        
        print(f"📊 파싱 완료: {len(categorized_docs)}개 카테고리 발견")
        for category, docs in categorized_docs.items():
            print(f"  - {category}: {len(docs)}개 문서")
        
        # 오래된 문서 정리 (1년 이상 된 문서 삭제)
        print("\n🧹 오래된 문서 정리 중...")
        deleted_count = self.cleanup_old_documents(days_threshold=365)
        
        print("\n🏗️ 카테고리별 벡터 스토어 생성 중...")
        category_stores = self.create_category_vector_stores(categorized_docs)
        
        print("\n🎉 모든 카테고리별 벡터 스토어 생성 완료!")
        return category_stores, categorized_docs

