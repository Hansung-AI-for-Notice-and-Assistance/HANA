# HANA - 한성대학교 AI 어시스턴트

한성대학교 학사 공지사항에 대해 답변하는 RAG 기반 AI 어시스턴트입니다.

## 🎯 실행 방법

```bash
python run_agent.py
```

## 📁 파일 구조

```
HANA/
├── hana/                 # 메인 패키지
│   ├── __init__.py
│   ├── agent/            # 에이전트 관련 모듈
│   │   ├── __init__.py
│   │   ├── hana_agent.py # 메인 에이전트 클래스
│   │   └── prompts.py    # 프롬프트 템플릿
│   ├── config.py         # 설정 관리 (Pydantic)
│   ├── vectorstore.py    # 벡터스토어 관리
│   └── main.py          # 메인 실행 파일
├── data/                 # 데이터 파일
│   ├── faiss/           # FAISS 벡터 인덱스
│   └── notice_db.txt    # 학사 공지사항 데이터
├── run_agent.py         # 에이전트 실행 스크립트
├── requirements.txt     # 필요한 패키지 목록
├── .env                 # 환경변수 (직접 생성 필요)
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
- **LangChain**: AI 에이전트 프레임워크
- **OpenAI GPT-4o-mini**: 언어 모델
- **FAISS**: 벡터 검색 (로컬 문서 검색)
- **Tavily**: 웹 검색 API (실시간 정보)

## 🏗️ 프로젝트 구조 설명

### 핵심 모듈들
- **`hana/agent/hana_agent.py`**: 메인 에이전트 클래스 (이중 검색 시스템)
- **`hana/agent/prompts.py`**: 한성대학교 특화 프롬프트 템플릿
- **`hana/vectorstore.py`**: 벡터스토어 생성 및 관리 (FAISS)
- **`hana/config.py`**: Pydantic 기반 설정 관리
- **`run_agent.py`**: 사용자 친화적 실행 스크립트