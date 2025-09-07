#!/usr/bin/env python3
"""
HanaAgent 실행 예제
"""

from HanaAgent import HanaAgent
from HanaVectorStore import HanaVectorStore
from constants import FilePaths, Messages

def main(question: str = None):
    """메인 실행 함수(스트리밍 없이 최종 결과만 반환)"""
    # 1. 벡터 스토어 생성
    print("📚 벡터 스토어를 생성하는 중...")
    vector_store = HanaVectorStore(FilePaths.NOTICE_DB.value)
    
    # 2. 에이전트 생성
    print("🤖 에이전트를 생성하는 중...")
    agent = HanaAgent(vector_store=vector_store)
    
    # 3. 질문들
    if question is None:
        questions = [
            "천원밥 운영 시간 알려줘.",
            "2025년 학사일정에 대해 알려줘.",
            "IPP 지원하려면 어떻게 해야하는지 알려줘."
        ]
    else:
        questions = [question]
    
    # 4. 각 질문에 대해 실행
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"❓ 질문 {i}: {question}")
        print('='*60)
        
        answer = agent.run(question)
        
        print("💬 답변:")
        print(answer)
    
    print(f"\n{'='*60}")
    print("🎉 모든 질문이 완료되었습니다!")
        

def run_with_observation():
    """스트리밍 방식으로 실행"""
    # 벡터 스토어와 에이전트 생성
    vector_store = HanaVectorStore(FilePaths.NOTICE_DB.value)
    agent = HanaAgent(vector_store=vector_store)
    
    question = "천원밥 운영 시간 알려줘."
    print(f"❓ 질문: {question}")
    
    agent.run_with_observation(question)
    
    print(f"\n✅ 질문 {question} 완료!")

if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    try:
        load_dotenv()

        # API 키 확인
        if not os.getenv("OPENAI_API_KEY"):
            print(Messages.OPENAI_KEY_NOT_SET.value)
            print(Messages.ADD_OPENAI_KEY.value)
            exit(1)
        
        if not os.getenv("TAVILY_API_KEY"):
            print(Messages.TAVILY_KEY_NOT_SET.value)
            print(Messages.ADD_TAVILY_KEY.value)
            exit(1)

        print("HanaAgent 실행 예제")
        print("1. 에이전트에게 직접 질문하기")
        print("2. 여러 기본 질문 실행")
        print("3. 응답 관찰(스트리밍) 함수 실행")
        
        choice = input("\n선택하세요 (1, 2 또는 3): ").strip()
        
        if choice == "1":
            question = input("에이전트에게 할 질문을 입력하세요: ").strip()
            if question:
                main(question)
            else:
                print("질문이 입력되지 않았습니다.")
        elif choice == "2":
            main()
        elif choice == "3":
            run_with_observation()
        else:
            print("잘못된 선택입니다. 1, 2 또는 3을 입력해주세요.")
    
    except FileNotFoundError as e:
        print(Messages.FILE_NOT_FOUND.value.format(file_path=e))
        print(Messages.CHECK_NOTICE_DB.value)
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
