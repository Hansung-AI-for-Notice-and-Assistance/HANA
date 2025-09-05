# HanaAgent - 한성대학교 AI 어시스턴트

한성대학교 학사 공지사항에 대해 답변하는 AI 어시스턴트입니다.

## 🚀 실행하기 전 준비사항

### 1. 필요한 패키지 설치
```bash
pip install -r requirements.txt
```

### 2. 환경변수 설정
프로젝트 루트에 `.env` 파일을 생성하고 다음 내용을 추가하세요:

```env
# OpenAI API 키
OPENAI_API_KEY=your_openai_api_key_here

# Tavily Search API 키 (웹 검색용)
TAVILY_API_KEY=your_tavily_api_key_here

# LangSmith API 키 (선택사항 - 로깅용)
# LANGCHAIN_API_KEY=your_langsmith_api_key_here
```

### 3. API 키 발급 방법

#### OpenAI API 키
1. [OpenAI 웹사이트](https://platform.openai.com/)에 접속
2. 계정 생성 또는 로그인
3. API Keys 메뉴에서 새 키 생성

#### Tavily API 키
1. [Tavily 웹사이트](https://tavily.com/)에 접속
2. 계정 생성 또는 로그인
3. API 키 발급

## 🎯 실행 방법

### 방법 1: 메인 파일 실행
```bash
python main.py
```

### 방법 2: 코드에서 사용
```python
from HanaAgent import HanaAgent
from HanaVectorStore import HanaVectorStore
from constants import FilePaths

# 벡터 스토어 생성
vector_store = HanaVectorStore(FilePaths.NOTICE_DB.value)

# 에이전트 생성
agent = HanaAgent(vector_store=vector_store)

# 질문 실행 (스트리밍 없이 최종 결과만)
answer = agent.run("천원밥 운영 시간 알려줘.")
print(answer)

# 또는 스트리밍 방식으로 실행 (과정 관찰)
agent.run_with_observation("천원밥 운영 시간 알려줘.")
```

## 📁 파일 구조

```
HANA/
├── constants.py          # 상수 및 enum 정의
├── HanaVectorStore.py    # 벡터 스토어 클래스
├── HanaAgent.py          # 메인 에이전트 클래스
├── main.py              # 실행 메인 파일
├── requirements.txt      # 필요한 패키지 목록
├── .env                  # 환경변수 (직접 생성 필요)
├── data/
│   └── notice_db.txt     # 학사 공지사항 데이터
└── README.md            # 이 파일
```

## 🔧 주요 기능

- **벡터 검색**: 로컬 문서에서 관련 정보 검색
- **웹 검색**: 문서에 없는 정보는 웹에서 검색
- **스트리밍 출력**: 실시간으로 답변 과정 확인
- **에러 처리**: 친절한 에러 메시지 제공
- **모듈화 설계**: 상수와 설정을 중앙 집중식으로 관리
- **유연한 실행**: 스트리밍 또는 단순 실행 방식 선택 가능

## 🏗️ 프로젝트 구조 설명

### 핵심 파일들
- **`constants.py`**: 모든 상수, enum, 메시지를 중앙 집중식으로 관리
- **`HanaVectorStore.py`**: 벡터 스토어 생성 및 검색 도구 관리
- **`HanaAgent.py`**: AI 에이전트 클래스 (스트리밍/단순 실행 지원)
- **`main.py`**: 실행 메인 파일 (사용자 인터페이스)

### 상수 관리 (`constants.py`)
```python
# 사용 예시
from constants import FilePaths, DefaultValues, Messages

# 파일 경로
vector_store = HanaVectorStore(FilePaths.NOTICE_DB.value)

# 기본값
agent = HanaAgent(llm_model=DefaultValues.LLM_MODEL.value)

# 에러 메시지
print(Messages.VECTOR_STORE_NOT_SET.value)
```

## ❓ 문제 해결

### API 키 관련 오류
- `.env` 파일이 올바른 위치에 있는지 확인
- API 키가 올바르게 설정되었는지 확인
- API 키에 충분한 크레딧이 있는지 확인

### 파일 관련 오류
- `data/notice_db.txt` 파일이 존재하는지 확인
- 파일 경로가 올바른지 확인

### 패키지 관련 오류
```bash
pip install --upgrade -r requirements.txt
```

## 📞 지원

문제가 발생하면 다음을 확인해주세요:
1. 모든 API 키가 올바르게 설정되었는지
2. 필요한 패키지가 모두 설치되었는지
3. 데이터 파일이 올바른 위치에 있는지
