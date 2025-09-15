import pymysql
import re
import os
from datetime import datetime
from typing import List, Dict, Optional
import logging
from urllib.parse import urlparse
from dotenv import load_dotenv

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
            password = parsed.password
            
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
                image TEXT,
                date DATETIME,
                category VARCHAR(100),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_category (category),
                INDEX idx_date (date),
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
        """단일 공지사항을 데이터베이스에 삽입"""
        try:
            insert_query = """
            INSERT INTO posts (title, link, content, image, date, category)
            VALUES (%s, %s, %s, %s, %s, %s)
            """
            
            values = (
                notice.get('title'),
                notice.get('link'),
                notice.get('content'),
                notice.get('image'),
                notice.get('date'),
                notice.get('category')
            )
            
            self.cursor.execute(insert_query, values)
            return True
        except Exception as e:
            logger.error(f"공지사항 삽입 오류: {e}")
            return False
    
    def insert_notices_batch(self, notices: List[Dict]) -> int:
        """여러 공지사항을 배치로 삽입"""
        success_count = 0
        
        for notice in notices:
            if self.insert_notice(notice):
                success_count += 1
        
        logger.info(f"총 {len(notices)}개 중 {success_count}개 공지사항 삽입 성공")
        return success_count
    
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
        
        # 기존 데이터 삭제 (선택사항)
        # db_manager.clear_table()
        
        # 데이터 삽입
        success_count = db_manager.insert_notices_batch(notices)
        
        # 결과 출력
        total_count = db_manager.get_notice_count()
        logger.info(f"데이터베이스에 총 {total_count}개의 공지사항이 저장되었습니다.")
        
        return success_count > 0
        
    except Exception as e:
        logger.error(f"데이터 로드 오류: {e}")
        return False
    finally:
        db_manager.close()

if __name__ == "__main__":
    # 테스트 실행
    file_path = "data/notice_db.txt"
    success = load_notice_data_to_database(file_path)
    
    if success:
        print("✅ 데이터베이스 로드 성공!")
    else:
        print("❌ 데이터베이스 로드 실패!")
