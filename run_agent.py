"""
HanaAgent 대화형 실행 스크립트
"""

import sys
from hana.main import build_agent


def main():
    """메인 실행 함수"""
    try:
        print("🤖 HanaAgent를 초기화하는 중...")
        agent = build_agent()
        print("✅ HanaAgent가 성공적으로 생성되었습니다!")
        print("=" * 50)
        
        print("💡 질문을 입력하면 AI가 답변해드립니다!")
        print("=" * 50)
        
        while True:
            try:
                query = input("\n❓ 질문을 입력하세요 (종료: 'quit'): ").strip()
                
                if query.lower() in ['quit', 'exit', '종료']:
                    print("👋 안녕히 가세요!")
                    break
                
                if not query:
                    print("❓ 질문을 입력해주세요.")
                    continue
                
                print("=" * 50)
                print(f"❓ 질문: {query}")
                print("=" * 50)
                
                # 에이전트 실행
                response = agent.run(query)
                print(f"🤖 응답: {response}")
                
                print("\n" + "=" * 50)
                
            except KeyboardInterrupt:
                print("\n\n👋 안녕히 가세요!")
                break
            except Exception as e:
                print(f"❌ 오류가 발생했습니다: {e}")
                print("다시 시도해주세요.")
                
    except Exception as e:
        print(f"❌ HanaAgent 초기화 중 오류가 발생했습니다: {e}")
        print("환경변수 설정을 확인해주세요.")
        sys.exit(1)


if __name__ == "__main__":
    main()
