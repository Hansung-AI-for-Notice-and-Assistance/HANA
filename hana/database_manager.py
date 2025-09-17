import pymysql
import re
import os
from datetime import datetime
from typing import List, Dict, Optional
import logging
from urllib.parse import urlparse
from dotenv import load_dotenv
import openai
from hana.config import Settings

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clean_markdown_text(text: str) -> str:
    """markdown 문법을 제거하고 순수 텍스트로 변환"""
    if not text:
        return ""
    
    # markdown 문법 제거
    # 헤더 제거 (# ## ###)
    text = re.sub(r'^#{1,6}\s*', '', text, flags=re.MULTILINE)
    
    # 볼드/이탤릭 제거 (**text** *text*)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    
    # 링크 제거 [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    
    # 이미지 제거 ![alt](url)
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', '', text)
    
    # 코드 블록 제거 (```code```)
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    
    # 인라인 코드 제거 (`code`)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    
    # 리스트 마커 제거 (- * +)
    text = re.sub(r'^[\s]*[-*+]\s*', '', text, flags=re.MULTILINE)
    
    # 번호 리스트 제거 (1. 2. 3.)
    text = re.sub(r'^[\s]*\d+\.\s*', '', text, flags=re.MULTILINE)
    
    # 인용문 제거 (> text)
    text = re.sub(r'^[\s]*>\s*', '', text, flags=re.MULTILINE)
    
    # 수평선 제거 (--- ***)
    text = re.sub(r'^[\s]*[-*_]{3,}[\s]*$', '', text, flags=re.MULTILINE)
    
    # HTML 태그 제거
    text = re.sub(r'<[^>]+>', '', text)
    
    # 특수문자 정리 (연속된 공백, 줄바꿈 정리)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n', text)
    
    return text.strip()

def generate_summary(content: str, max_length: int = 65) -> str:
    """OpenAI API를 사용하여 content를 요약"""
    if not content:
        return ""
    
    try:
        # OpenAI API 설정
        settings = Settings()
        openai.api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        
        if not openai.api_key:
            logger.warning("OpenAI API 키가 설정되지 않았습니다. 기본 요약을 생성합니다.")
            return create_fallback_summary(content, max_length)
        
        # content가 너무 길면 앞부분만 사용 (토큰 제한 고려)
        if len(content) > 2000:
            content = content[:2000] + "..."
        
        # markdown 정리
        clean_content = clean_markdown_text(content)
        
        # 요약 프롬프트
        prompt = f"""다음 텍스트를 {max_length}자 이내로 간단히 요약해주세요. 
특수문자나 마크다운 문법 없이 순수한 한국어 텍스트로만 작성해주세요.

텍스트:
{clean_content}

요약:"""
        
        # OpenAI API 호출
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "당신은 한국어 텍스트 요약 전문가입니다. 주어진 텍스트를 정확하고 간결하게 요약합니다."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=100,
            temperature=0.3
        )
        
        summary = response.choices[0].message.content.strip()
        
        # 65자 제한 적용
        if len(summary) > max_length:
            summary = summary[:max_length-3] + "..."
        
        return summary
        
    except Exception as e:
        logger.error(f"OpenAI API 요약 생성 실패: {e}")
        return create_fallback_summary(content, max_length)

def create_fallback_summary(content: str, max_length: int = 65) -> str:
    """OpenAI API 실패 시 기본 요약 생성"""
    if not content:
        return ""
    
    # markdown 정리
    clean_content = clean_markdown_text(content)
    
    # 첫 번째 문장이나 65자 이내로 자르기
    sentences = clean_content.split('.')
    if sentences and len(sentences[0]) <= max_length:
        summary = sentences[0].strip()
        if not summary.endswith('.'):
            summary += '.'
    else:
        summary = clean_content[:max_length-3] + "..."
    
    return summary

class DatabaseManager:
    def __init__(self, host: str = None, user: str = None, 
                 password: str = None, database: str = None, port: int = None):
        # .env 파일 로드
        load_dotenv()
        
        # DATABASE_URL에서 연결 정보 추출
        database_url = os.getenv("DATABASE_URL")
        if database_url:
            parsed_url = self._parse_database_url(database_url)
            self.host = parsed_url['host']
            self.user = parsed_url['user']
            self.password = parsed_url['password']
            self.database = parsed_url['database']
            self.port = parsed_url['port']
        else:
            # 폴백: 기본값 또는 매개변수 사용
            self.host = host or "127.0.0.1"
            self.user = user or "root"
            self.password = password or "ingosa30"
            self.database = database or "hana_local"
            self.port = port or 3306
        
        self.connection = None
        self.cursor = None
    
    def _parse_database_url(self, database_url: str) -> dict:
        """DATABASE_URL을 파싱하여 연결 정보 추출"""
        try:
            # URL 파싱
            parsed = urlparse(database_url)
            
            # URL 디코딩된 비밀번호 처리
            from urllib.parse import unquote
            password = unquote(parsed.password) if parsed.password else None
            
            return {
                'host': parsed.hostname,
                'user': parsed.username,
                'password': password,
                'database': parsed.path.lstrip('/'),
                'port': parsed.port or 3306
            }
        except Exception as e:
            logger.error(f"DATABASE_URL 파싱 오류: {e}")
            raise ValueError(f"잘못된 DATABASE_URL 형식: {database_url}")
    
    def connect(self) -> bool:
        """MySQL 데이터베이스에 연결"""
        try:
            logger.info(f"데이터베이스 연결 시도: {self.host}:{self.port}/{self.database}")
            logger.info(f"사용자: {self.user}")
            logger.info(f"비밀번호 길이: {len(self.password) if self.password else 0}")
            logger.info(f"비밀번호 첫 3자: {self.password[:3] if self.password else 'None'}")
            
            self.connection = pymysql.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database,
                port=self.port,
                charset='utf8mb4',
                autocommit=True
            )
            self.cursor = self.connection.cursor()
            logger.info("데이터베이스 연결 성공")
            return True
        except Exception as e:
            logger.error(f"데이터베이스 연결 오류: {e}")
            logger.error(f"연결 정보: {self.host}:{self.port}/{self.database}, user: {self.user}")
            return False
    
    def create_table(self) -> bool:
        """posts 테이블 생성"""
        try:
            create_table_query = """
            CREATE TABLE IF NOT EXISTS posts (
                post_id INT AUTO_INCREMENT PRIMARY KEY,
                title VARCHAR(500) NOT NULL,
                link TEXT,
                content LONGTEXT,
                summary VARCHAR(100),
                image TEXT,
                startDate DATETIME,
                endDate DATETIME,
                category VARCHAR(100),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE NOW(),
                INDEX idx_category (category),
                INDEX idx_start_date (startDate),
                INDEX idx_title (title(100))
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
            self.cursor.execute(create_table_query)
            logger.info("테이블 생성/확인 완료")
            return True
        except Exception as e:
            logger.error(f"테이블 생성 오류: {e}")
            return False
    
    def parse_notice_data(self, text_content: str) -> List[Dict]:
        """notice_db.txt 파일 내용을 파싱하여 구조화된 데이터로 변환"""
        notices = []
        
        # 공지사항을 구분자로 분할
        notice_blocks = text_content.split('--------------------------------------------------')
        
        for block in notice_blocks:
            if not block.strip():
                continue
                
            notice_data = self._parse_single_notice(block.strip())
            if notice_data:
                notices.append(notice_data)
        
        logger.info(f"총 {len(notices)}개의 공지사항을 파싱했습니다.")
        return notices
    
    def _parse_single_notice(self, block: str) -> Optional[Dict]:
        """단일 공지사항 블록을 파싱"""
        try:
            lines = block.strip().split('\n')
            notice = {}
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # ID 파싱
                if line.startswith('ID:'):
                    notice['id'] = line.replace('ID:', '').strip()
                
                # 제목 파싱
                elif line.startswith('제목:'):
                    notice['title'] = line.replace('제목:', '').strip()
                
                # 링크 파싱
                elif line.startswith('링크:'):
                    notice['link'] = line.replace('링크:', '').strip()
                
                # 게시 날짜 파싱
                elif line.startswith('게시 날짜:'):
                    date_str = line.replace('게시 날짜:', '').strip()
                    notice['date'] = self._parse_date(date_str)
                
                # 시작일 파싱
                elif line.startswith('시작일:'):
                    start_date_str = line.replace('시작일:', '').strip()
                    notice['startDate'] = self._parse_date_or_none(start_date_str)
                
                # 종료일 파싱
                elif line.startswith('종료일:'):
                    end_date_str = line.replace('종료일:', '').strip()
                    notice['endDate'] = self._parse_date_or_none(end_date_str)
                
                # 카테고리 파싱
                elif line.startswith('카테고리:'):
                    notice['category'] = line.replace('카테고리:', '').strip()
                
                # 이미지 URL 파싱
                elif line.startswith('이미지 URL:'):
                    notice['image'] = self._parse_image_urls(lines, lines.index(line))
                
                # 첨부파일 파싱
                elif line.startswith('첨부파일:'):
                    notice['attachments'] = self._parse_attachments(lines, lines.index(line))
                
                # 내용 파싱
                elif line.startswith('내용:'):
                    content_start = lines.index(line)
                    notice['content'] = self._parse_content(lines, content_start)
            
            # 필수 필드 확인
            if 'id' in notice and 'title' in notice:
                return notice
            else:
                logger.warning(f"필수 필드가 없는 공지사항: {notice}")
                return None
                
        except Exception as e:
            logger.error(f"공지사항 파싱 오류: {e}")
            return None
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """날짜 문자열을 datetime 객체로 변환"""
        try:
            # "2025-09-08 11:41:15.0" 형식 처리
            date_str = date_str.replace('.0', '')
            return datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')
        except:
            try:
                # 다른 형식 시도
                return datetime.strptime(date_str, '%Y-%m-%d')
            except:
                logger.warning(f"날짜 파싱 실패: {date_str}")
                return None
    
    def _parse_date_or_none(self, date_str: str) -> Optional[datetime]:
        """날짜 문자열을 datetime 객체로 변환하거나 "없음"인 경우 None 반환"""
        if date_str == "없음" or not date_str.strip():
            return None
        return self._parse_date(date_str)
    
    def _parse_image_urls(self, lines: List[str], start_idx: int) -> str:
        """이미지 URL들을 파싱"""
        image_urls = []
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            if line.startswith('-'):
                image_urls.append(line[1:].strip())
            elif line and not line.startswith(('첨부파일:', '내용:')):
                continue
            else:
                break
        return '\n'.join(image_urls) if image_urls else None
    
    def _parse_attachments(self, lines: List[str], start_idx: int) -> str:
        """첨부파일들을 파싱"""
        attachments = []
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            if line.startswith('-'):
                attachments.append(line[1:].strip())
            elif line and not line.startswith('내용:'):
                continue
            else:
                break
        return '\n'.join(attachments) if attachments else None
    
    def _parse_content(self, lines: List[str], start_idx: int) -> str:
        """내용을 파싱"""
        content_lines = []
        for i in range(start_idx + 1, len(lines)):
            line = lines[i].strip()
            if line and not line.startswith('====='):
                content_lines.append(line)
        return '\n'.join(content_lines) if content_lines else None
    
    def insert_notice(self, notice: Dict) -> bool:
        """단일 공지사항을 데이터베이스에 삽입 (중복 방지, summary 자동 생성)"""
        try:
            # summary가 없으면 content에서 자동 생성
            summary = notice.get('summary')
            if not summary and notice.get('content'):
                summary = generate_summary(notice.get('content'), max_length=65)
                logger.info(f"Summary 자동 생성: {summary[:30]}...")
            
            insert_query = """
            INSERT INTO posts (title, link, content, summary, image, startDate, endDate, category, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW())
            """
            
            values = (
                notice.get('title'),
                notice.get('link'),
                notice.get('content'),
                summary,
                notice.get('image'),
                notice.get('startDate'),
                notice.get('endDate'),
                notice.get('category')
            )
            
            self.cursor.execute(insert_query, values)
            return True
        except Exception as e:
            logger.error(f"공지사항 삽입 오류: {e}")
            return False
    
    def insert_notices_batch(self, notices: List[Dict]) -> int:
        """여러 공지사항을 배치로 삽입 (중복 방지)"""
        success_count = 0
        duplicate_count = 0
        
        for notice in notices:
            try:
                # 제목과 링크로 중복 확인
                check_query = "SELECT COUNT(*) FROM posts WHERE title = %s AND link = %s"
                self.cursor.execute(check_query, (notice.get('title'), notice.get('link')))
                exists = self.cursor.fetchone()[0] > 0
                
                if exists:
                    duplicate_count += 1
                    logger.debug(f"공지사항 '{notice.get('title')}'는 이미 존재합니다. 건너뜁니다.")
                else:
                    if self.insert_notice(notice):
                        success_count += 1
            except Exception as e:
                logger.error(f"공지사항 '{notice.get('title')}' 처리 오류: {e}")
        
        logger.info(f"총 {len(notices)}개 중 {success_count}개 새로 삽입, {duplicate_count}개 중복 건너뜀")
        return success_count
    
    def update_missing_summaries(self) -> int:
        """summary가 없는 기존 레코드들에 summary 생성하여 업데이트"""
        try:
            # summary가 NULL이거나 빈 문자열인 레코드 조회
            select_query = """
            SELECT post_id, title, content 
            FROM posts 
            WHERE (summary IS NULL OR summary = '') AND content IS NOT NULL AND content != ''
            """
            self.cursor.execute(select_query)
            records = self.cursor.fetchall()
            
            updated_count = 0
            for record in records:
                post_id, title, content = record
                try:
                    # summary 생성
                    summary = generate_summary(content, max_length=65)
                    
                    # 업데이트
                    update_query = "UPDATE posts SET summary = %s WHERE post_id = %s"
                    self.cursor.execute(update_query, (summary, post_id))
                    updated_count += 1
                    
                    logger.info(f"Post ID {post_id} summary 업데이트: {summary[:30]}...")
                    
                except Exception as e:
                    logger.error(f"Post ID {post_id} summary 업데이트 실패: {e}")
            
            logger.info(f"총 {updated_count}개 레코드의 summary를 업데이트했습니다.")
            return updated_count
            
        except Exception as e:
            logger.error(f"Summary 업데이트 중 오류 발생: {e}")
            return 0
    
    def get_notice_count(self) -> int:
        """저장된 공지사항 수 조회"""
        try:
            self.cursor.execute("SELECT COUNT(*) FROM posts")
            return self.cursor.fetchone()[0]
        except Exception as e:
            logger.error(f"공지사항 수 조회 오류: {e}")
            return 0
    
    def clear_table(self) -> bool:
        """테이블의 모든 데이터 삭제"""
        try:
            self.cursor.execute("DELETE FROM posts")
            logger.info("테이블 데이터 삭제 완료")
            return True
        except Exception as e:
            logger.error(f"테이블 삭제 오류: {e}")
            return False
    
    def delete_old_posts(self, days_ago: int = 365) -> int:
        """지정된 일수 이전의 공지사항 삭제 (startDate 기준)"""
        try:
            # 작년의 오늘 날짜 계산
            from datetime import datetime, timedelta
            cutoff_date = datetime.now() - timedelta(days=days_ago)
            
            # 삭제할 데이터 수 조회 (startDate가 NULL이 아닌 경우만)
            count_query = "SELECT COUNT(*) FROM posts WHERE startDate IS NOT NULL AND startDate < %s"
            self.cursor.execute(count_query, (cutoff_date,))
            count_to_delete = self.cursor.fetchone()[0]
            
            if count_to_delete > 0:
                # 오래된 데이터 삭제
                delete_query = "DELETE FROM posts WHERE startDate IS NOT NULL AND startDate < %s"
                self.cursor.execute(delete_query, (cutoff_date,))
                logger.info(f"{cutoff_date.strftime('%Y-%m-%d')} 이전 {count_to_delete}개 공지사항 삭제 완료")
                return count_to_delete
            else:
                logger.info("삭제할 오래된 공지사항이 없습니다.")
                return 0
                
        except Exception as e:
            logger.error(f"오래된 공지사항 삭제 오류: {e}")
            return 0
    
    def fix_updated_at_timestamps(self) -> int:
        """updated_at이 0000-00-00인 레코드들을 현재 시간으로 수정"""
        try:
            # updated_at이 0000-00-00인 레코드 수 확인
            count_query = "SELECT COUNT(*) FROM posts WHERE updated_at = '0000-00-00 00:00:00'"
            self.cursor.execute(count_query)
            count_to_fix = self.cursor.fetchone()[0]
            
            if count_to_fix > 0:
                # updated_at을 현재 시간으로 수정
                update_query = "UPDATE posts SET updated_at = NOW() WHERE updated_at = '0000-00-00 00:00:00'"
                self.cursor.execute(update_query)
                logger.info(f"{count_to_fix}개 레코드의 updated_at을 현재 시간으로 수정했습니다.")
                return count_to_fix
            else:
                logger.info("수정할 updated_at 레코드가 없습니다.")
                return 0
                
        except Exception as e:
            logger.error(f"updated_at 수정 오류: {e}")
            return 0
    
    def close(self):
        """데이터베이스 연결 종료"""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
        logger.info("데이터베이스 연결 종료")

def load_notice_data_to_database(file_path: str) -> bool:
    """notice_db.txt 파일을 읽어서 MySQL 데이터베이스에 저장"""
    db_manager = DatabaseManager()
    
    try:
        # 데이터베이스 연결
        if not db_manager.connect():
            return False
        
        # 테이블 생성
        if not db_manager.create_table():
            return False
        
        # 파일 읽기
        with open(file_path, 'r', encoding='utf-8') as file:
            text_content = file.read()
        
        # 데이터 파싱
        notices = db_manager.parse_notice_data(text_content)
        
        if not notices:
            logger.error("파싱된 공지사항이 없습니다.")
            return False
        
        # 오래된 데이터 삭제 (작년의 오늘 이전)
        deleted_count = db_manager.delete_old_posts(days_ago=365)
        if deleted_count > 0:
            logger.info(f"작년의 오늘 이전 {deleted_count}개 공지사항을 삭제했습니다.")
        
        # 기존 데이터의 updated_at 수정 (0000-00-00인 경우)
        db_manager.fix_updated_at_timestamps()
        
        # 데이터 삽입
        success_count = db_manager.insert_notices_batch(notices)
        
        # summary가 없는 기존 레코드들에 summary 생성
        logger.info("기존 데이터의 summary 업데이트 중...")
        updated_summary_count = db_manager.update_missing_summaries()
        
        # 결과 출력
        total_count = db_manager.get_notice_count()
        logger.info(f"데이터베이스에 총 {total_count}개의 공지사항이 저장되었습니다.")
        if updated_summary_count > 0:
            logger.info(f"기존 {updated_summary_count}개 레코드의 summary를 업데이트했습니다.")
        
        return success_count > 0
        
    except Exception as e:
        logger.error(f"데이터 로드 오류: {e}")
        return False
    finally:
        db_manager.close()

if __name__ == "__main__":
    # 테스트 실행
    file_path = "../data/notice_db.txt"
    success = load_notice_data_to_database(file_path)
    
    if success:
        print("✅ 데이터베이스 로드 성공!")
    else:
        print("❌ 데이터베이스 로드 실패!")
