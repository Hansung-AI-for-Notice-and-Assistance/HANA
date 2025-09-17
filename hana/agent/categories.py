"""
카테고리 설정 및 분류 로직

한성대학교 공지사항 카테고리 관리를 담당합니다.
"""

from typing import List, Dict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage


# 카테고리 설정
CATEGORY_CONFIG = {
    "한성공지": {
        "keywords": ["공지", "안내", "행사", "모집", "설문", "캠퍼스", "동아리", "분실물", "일반"],
        "core_keywords": [],  # 한성공지는 핵심 키워드 없음
        "description": "한성대학교 일반 공지사항",
        "emoji": "📢", # 한성공지 카테고리 이모지(디버깅시 가독성 위함)
        "priority": 1  # 가장 많은 문서 (32개)
    },
    "장학": {
        "keywords": ["장학", "등록금", "감면", "국가장학", "교내장학", "교외장학", "장학금"],
        "core_keywords": ["장학금", "장학", "지원금", "등록금"],  # 핵심 키워드 추가
        "description": "장학금 관련 공지사항",
        "emoji": "💰",
        "priority": 2
    },
    "취업": {
        "keywords": ["채용", "공고", "인턴", "취업", "커리어", "설명회", "현장실습", "구인"],
        "core_keywords": ["취업", "인턴", "채용", "구직", "면접"],  # 핵심 키워드 추가
        "description": "취업 및 채용 관련 공지사항",
        "emoji": "💼",
        "priority": 3
    },
    "학사": {
        "keywords": ["수강", "폐강", "휴학", "복학", "학적", "학사", "강의", "시험", "성적"],
        "core_keywords": ["졸업", "졸업요건", "졸업논문", "졸업학점", "학점", "이수학점", "전공학점", "교양학점", "수강", "수강신청", "강의", "과목"],  # 핵심 키워드 추가
        "description": "학사 관련 공지사항",
        "emoji": "📚",
        "priority": 4
    },
    "국제": {
        "keywords": ["국제", "교환", "유학", "해외", "글로벌", "어학", "외국인"],
        "core_keywords": ["해외", "교환", "어학", "유학", "파견"],  # 핵심 키워드 추가
        "description": "국제 교류 관련 공지사항",
        "emoji": "🌍",
        "priority": 5
    },
    "비교과": {
        "keywords": ["비교과", "특강", "워크샵", "세미나", "교육", "프로그램"],
        "core_keywords": ["비교과", "특강", "프로그램", "활동"],  # 핵심 키워드 추가
        "description": "비교과 프로그램 관련 공지사항",
        "emoji": "🎓",
        "priority": 6
    }
}


def get_available_categories() -> List[str]:
    """사용 가능한 카테고리 목록을 반환합니다"""
    return list(CATEGORY_CONFIG.keys())


def get_category_info(category: str) -> Dict:
    """특정 카테고리의 정보를 반환합니다 (UI/UX 및 로깅 목적)"""
    return CATEGORY_CONFIG.get(category, {
        "keywords": [],
        "description": "알 수 없는 카테고리",
        "emoji": "❓",
        "priority": 999
    })


def calculate_query_complexity(query: str) -> float:
    """질문의 복잡도를 0-1 범위로 계산합니다"""
    t = query.lower()
    
    # 키워드 다양성 점수
    matched_categories = 0
    total_keywords = 0
    
    for category, config in CATEGORY_CONFIG.items():
        keywords = config["keywords"]
        matches = sum(1 for kw in keywords if kw.lower() in t)
        if matches > 0:
            matched_categories += 1
            total_keywords += matches
    
    # 질문 길이 점수
    length_score = min(len(query) / 100, 1.0)  # 100자 이상이면 1.0
    
    # 복합 질문 키워드 점수
    complex_keywords = ["그리고", "또한", "또는", "그런데", "하지만", "뿐만 아니라", "동시에"]
    complex_score = sum(1 for kw in complex_keywords if kw in t) * 0.2
    
    # 최종 복잡도 점수 (0-1)
    diversity_score = min(matched_categories / 3, 1.0)  # 3개 이상 카테고리면 1.0
    keyword_density = min(total_keywords / 7, 1.0)  # 7개 이상 키워드면 1.0
    
    # 네, 가중치를 리스트로 분리해서 zip을 활용하면 가독성도 좋아지고, 가중치 조정도 더 유연해집니다.
    weights = [0.4, 0.3, 0.2, 0.1]
    factors = [diversity_score, keyword_density, length_score, complex_score]
    complexity = sum(w * f for w, f in zip(weights, factors))
    
    return min(complexity, 1.0)


def detect_category(text: str) -> str:
    """LLM 기반 카테고리 분류"""
    
    # 키워드 기반 빠른 분류
    t = text.lower()
    category_scores = {}
    
    for category, config in CATEGORY_CONFIG.items():
        keywords = config["keywords"]
        core_keywords = config["core_keywords"]
        priority = config["priority"]
        
        # 기본 키워드 매칭
        matches = sum(1 for kw in keywords if kw.lower() in t)
        
        # 핵심 키워드 가중치 적용
        core_weight = 0
        if core_keywords:  # 핵심 키워드가 있는 경우만
            core_matches = sum(1 for kw in core_keywords if kw.lower() in t)
            core_weight = core_matches * 2  # 핵심 키워드는 2배 가중치
        
        if matches > 0 or core_weight > 0:
            # 정규화된 점수 계산 (핵심 키워드 가중치 포함)
            # 현재 아래의 raw_score 계산은 휴리스틱 기반 임의 계산이기에 개선 필요
            raw_score = (matches + core_weight) * (10 - priority)
            category_scores[category] = raw_score
    
    # 키워드로 명확한 분류가 가능한 경우
    if category_scores:
        # 동점인 경우 우선순위(priority)가 높은(숫자가 작은) 카테고리 선택
        best_category = max(category_scores.items(), key=lambda x: (x[1], -CATEGORY_CONFIG[x[0]]["priority"]))[0]
        if category_scores[best_category] >= 3:
            return best_category
    
    # LLM 기반 분류
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # 카테고리 설명을 동적으로 생성
        categories_desc = []
        for category, config in CATEGORY_CONFIG.items():
            categories_desc.append(f"- {config['emoji']} {category}: {config['description']}")
        
        from .prompts import get_detect_category_prompts
        system_prompt, human_prompt = get_detect_category_prompts(text, chr(10).join(categories_desc))

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt}
        ]
        
        result = llm.invoke(messages)
        
        # LLM 결과에서 카테고리 추출
        llm_category = result.content.strip()
        if llm_category in CATEGORY_CONFIG:
            return llm_category
            
    except Exception as e:
        print(f"⚠️ LLM 분류 실패, 키워드 방식 사용: {e}")
    
    # 폴백 (키워드 결과가 있으면 사용, 없으면 기타)
    if category_scores:
        return max(category_scores.items(), key=lambda x: x[1])[0]
    
    return "기타"


def detect_multiple_categories(query: str, threshold: float = 0.3) -> List[Dict]:
    """복합 질문을 여러 카테고리로 분류합니다"""
    print(f"🔍 복합 질문 분석: {query}")
    print("=" * 60)
    
    # 키워드 분석
    t = query.lower()
    category_scores = {}
    
    print("📊 키워드 매칭 분석:")
    for category, config in CATEGORY_CONFIG.items():
        keywords = config["keywords"]
        priority = config["priority"]
        
        matches = sum(1 for kw in keywords if kw.lower() in t)
        if matches > 0:
            # 정규화된 점수 계산 (0-1 범위)
            raw_score = matches * (10 - priority)
            max_possible_score = len(keywords) * (10 - priority)
            normalized_score = raw_score / max_possible_score if max_possible_score > 0 else 0
            
            category_scores[category] = {
                'score': normalized_score,
                'raw_score': raw_score,
                'matches': matches,
                'keywords': [kw for kw in keywords if kw.lower() in t]
            }
            print(f"  {config['emoji']} {category}: {normalized_score:.2f}점 (키워드: {category_scores[category]['keywords']})")
    
    # 임계값 이상의 카테고리들 선택
    relevant_categories = []
    for category, data in category_scores.items():
        if data['score'] >= threshold:
            relevant_categories.append({
                'category': category,
                'score': data['score'],
                'confidence': 'high' if data['score'] >= 0.6 else 'medium',
                'keywords': data['keywords']
            })
    
    # 점수 순으로 정렬
    relevant_categories.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"\n🎯 다중 카테고리 분류 결과:")
    if relevant_categories:
        for i, cat_data in enumerate(relevant_categories, 1):
            confidence_emoji = "🟢" if cat_data['confidence'] == 'high' else "🟡"
            print(f"  {i}. {confidence_emoji} {cat_data['category']}: {cat_data['score']:.2f}점")
        return relevant_categories
    else:
        print("  ❌ 관련 카테고리 없음, 전체 검색 필요")
        return [{'category': 'fallback', 'score': 0.0, 'confidence': 'low', 'keywords': []}]
