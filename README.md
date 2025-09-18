# HANA - 한성대학교 AI 어시스턴트

한성대학교 학사 공지사항에 대해 답변하는 RAG 기반 AI 어시스턴트입니다.

## 🎯 실행 방법

```bash
python run_agent.py
```

## 📁 파일 구조

```
HANA/
├── hana/                    # 메인 패키지
│   ├── __init__.py
│   ├── agent/               # LangGraph 기반 에이전트 모듈
│   │   ├── __init__.py
│   │   ├── hana_agent.py    # 메인 에이전트 클래스 (LangGraph)
│   │   ├── categories.py    # 카테고리 설정 및 분류 로직
│   │   ├── nodes.py         # LangGraph 노드 정의
│   │   ├── routing.py       # LangGraph 라우팅 로직
│   │   ├── prompts.py       # 프롬프트 템플릿 관리
│   │   └── utils.py         # 유틸리티 함수들
│   ├── config.py            # 설정 관리 (Pydantic + Enums)
│   ├── vectorstore.py       # 벡터스토어 관리 (Chroma)
│   ├── main.py              # 메인 실행 파일
│   ├── create_category_index.py # 카테고리별 벡터 인덱스 생성
│   ├── database_manager.py  # 데이터베이스 관리
│   └── daily_batch.py       # 일일 배치 처리
├── data/                    # 데이터 파일
├── run_agent.py             # 에이전트 실행 스크립트
├── requirements.txt         # 필요한 패키지 목록
├── .env                     # 환경변수 (직접 생성 필요)
└── README.md
```

## 🔧 주요 기능

### 1. 자연어 질의 처리

- "천원밥 운영시간 알려줘" → 자동으로 관련 정보 검색 및 답변
- "IPP 신청 기간이 언제야?" → 정확한 신청 기간 안내
- 학생들이 자연어로 질문하면 학사 정보를 자동으로 찾아 답변

### 2. 이중 검색 시스템

- **로컬 검색**: 공지사항 데이터베이스에서 관련 정보 찾기
- **웹 검색**: 최신 정보가 필요한 경우 실시간 웹 검색

### 3. RAG 기술 활용

- **LangGraph**: 차세대 AI 에이전트 프레임워크 (상태 기반 워크플로우)
- **OpenAI GPT-4o-mini**: 언어 모델
- **Chroma**: 카테고리별 벡터 검색 (로컬 문서 검색)
- **UpstageEmbeddings**: 고성능 임베딩 모델

## 🏗️ 프로젝트 구조 설명

### 핵심 모듈들

#### LangGraph 에이전트 시스템
- **`hana/agent/hana_agent.py`**: LangGraph 기반 메인 에이전트 클래스
- **`hana/agent/categories.py`**: 카테고리 분류 로직 및 설정 (우선순위 기반 동점 처리)
- **`hana/agent/nodes.py`**: LangGraph 노드 정의 (분류, 검색, RAG 생성)
- **`hana/agent/routing.py`**: 조건부 라우팅 로직 (복잡도 기반 전략 선택)
- **`hana/agent/prompts.py`**: 영어 프롬프트 템플릿 관리
- **`hana/agent/utils.py`**: 벡터 스토어 초기화 및 유틸리티

#### 데이터 및 설정 관리
- **`hana/vectorstore.py`**: 카테고리별 Chroma 벡터스토어 관리
- **`hana/config.py`**: Pydantic 기반 설정 + Enum 관리
- **`hana/create_category_index.py`**: 카테고리별 벡터 인덱스 생성
- **`run_agent.py`**: 스트리밍/디버그 모드 지원 실행 스크립트

#### 카테고리별 벡터 데이터베이스
- **한성공지**: 일반 공지사항
- **장학**: 장학금 관련 공지사항
- **취업**: 취업 및 채용 관련 공지사항  
- **학사**: 학사 관련 공지사항
- **국제**: 국제 교류 관련 공지사항
- **비교과**: 비교과 프로그램 관련 공지사항
- **all**: 전체 통합 벡터DB (fallback 시스템)
