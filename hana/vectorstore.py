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
from config import Settings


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
        
        # 제목과 내용 추출
        title = ""
        content = ""
        post_id = ""
        
        for line in lines:
            if line.startswith('ID:'):
                post_id = line.replace('ID:', '').strip()
            elif line.startswith('제목:'):
                title = line.replace('제목:', '').strip()
            elif line.startswith('내용:'):
                content_start = notice_text.find('내용:')
                content = notice_text[content_start + 3:].strip()
                break
        
        # 필수 필드 검증
        if not title or not post_id:
            print(f"⚠️ Document 생성 실패 - 제목: '{title}', ID: '{post_id}'")
            return None
        
        # Document 생성
        page_content = f"제목: {title}\n\n내용: {content}"
        metadata = {
            'post_id': post_id,
            'title': title,
            'category': category
        }
        
        return Document(page_content=page_content, metadata=metadata)
    
    def create_category_vector_stores(self, categorized_docs: dict):
        """카테고리별 벡터 스토어 생성"""
        category_stores = {}
        
        for category, docs in categorized_docs.items():
            print(f"📚 {category} 카테고리 벡터 스토어 생성 중... ({len(docs)}개 문서)")
            
            # 텍스트 분할
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            split_docs = text_splitter.split_documents(docs)
            
            # 카테고리별 벡터 스토어 생성
            category_dir = f"data/chroma/{category}"
            vector_store = Chroma.from_documents(
                documents=split_docs,
                embedding=self._get_embeddings(),
                persist_directory=category_dir
            )
            
            category_stores[category] = vector_store.as_retriever()
            print(f"✅ {category} 카테고리 벡터 스토어 생성 완료! (경로: {category_dir})")
        
        return category_stores
    
    def create_category_batch_index(self):
        """배치 처리용 카테고리별 벡터 인덱스 생성"""
        print("🔄 텍스트 파일에서 공지사항 파싱 중...")
        categorized_docs = self.parse_notice_file(self.load_text_file)
        
        print(f"📊 파싱 완료: {len(categorized_docs)}개 카테고리 발견")
        for category, docs in categorized_docs.items():
            print(f"  - {category}: {len(docs)}개 문서")
        
        print("\n🏗️ 카테고리별 벡터 스토어 생성 중...")
        category_stores = self.create_category_vector_stores(categorized_docs)
        
        print("\n🎉 모든 카테고리별 벡터 스토어 생성 완료!")
        return category_stores, categorized_docs

