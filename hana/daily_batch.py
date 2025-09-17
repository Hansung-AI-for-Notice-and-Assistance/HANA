"""
매일 실행되는 배치 코드

크롤링된 notice_db.txt 파일을 받아서:
1. 데이터베이스에 적재 (database_manager.py)
2. 벡터 스토어에 적재 (vectorstore.py)

실행 방법:
- 수동 실행: python hana/daily_batch.py
- 스케줄링: cron job 또는 Windows Task Scheduler 설정
"""

import os
import sys
import time
import logging
import json
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv

# 현재 파일의 부모 디렉토리를 Python 경로에 추가
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from hana.database_manager import load_notice_data_to_database
from hana.create_category_index import create_category_indexes
from hana.config import Settings

class DailyBatch:
    def __init__(self):
        """배치 클래스 초기화"""
        load_dotenv()
        self.cfg = Settings()
        self.setup_logging()
        
        # 상태 파일 경로 (마지막 실행 시간 저장)
        self.state_file = "data/batch_state.json"
        self.notice_file = self.cfg.NOTICE_CRAWLING_FILE
        
    def setup_logging(self):
        """로깅 설정"""
        # 로그 디렉토리 생성
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # 로그 파일명 (날짜별)
        today = datetime.now().strftime("%Y%m%d")
        log_file = log_dir / f"daily_batch_{today}.log"
        
        # 로깅 설정
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_state(self):
        """마지막 실행 상태 로드"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"상태 파일 로드 실패: {e}")
        return {"last_run": None, "last_file_mtime": None}
    
    def save_state(self, state):
        """실행 상태 저장"""
        try:
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
            with open(self.state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"상태 파일 저장 실패: {e}")
    
    def check_file_updated(self):
        """notice_db.txt 파일이 업데이트되었는지 확인"""
        if not os.path.exists(self.notice_file):
            self.logger.warning(f"파일이 존재하지 않습니다: {self.notice_file}")
            return False
            
        current_mtime = os.path.getmtime(self.notice_file)
        state = self.load_state()
        last_mtime = state.get("last_file_mtime")
        
        if last_mtime is None or current_mtime > last_mtime:
            self.logger.info(f"파일이 업데이트되었습니다: {self.notice_file}")
            return True
        else:
            self.logger.info("파일이 업데이트되지 않았습니다.")
            return False
    
    def run_database_update(self):
        """데이터베이스 업데이트 실행"""
        self.logger.info("🔄 데이터베이스 업데이트 시작...")
        start_time = time.time()
        
        try:
            # database_manager.py의 load_notice_data_to_database 함수 호출
            success = load_notice_data_to_database(self.notice_file)
            # 중복 데이터가 있어도 성공으로 처리 (데이터가 이미 최신 상태)
            if success is False:
                self.logger.info("모든 데이터가 이미 최신 상태입니다 (중복 건너뜀).")
            
            elapsed_time = time.time() - start_time
            self.logger.info(f"✅ 데이터베이스 업데이트 완료! (소요시간: {elapsed_time:.2f}초)")
            return True
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"❌ 데이터베이스 업데이트 실패: {e} (소요시간: {elapsed_time:.2f}초)")
            return False
    
    def run_vectorstore_update(self):
        """벡터 스토어 업데이트 실행 (중복 방지 및 정리 포함)"""
        self.logger.info("🔄 벡터 스토어 업데이트 시작...")
        start_time = time.time()
        
        try:
            # 벡터 스토어 업데이트 (중복 방지 및 오래된 문서 정리 포함)
            create_category_indexes()
            
            elapsed_time = time.time() - start_time
            self.logger.info(f"✅ 벡터 스토어 업데이트 완료! (소요시간: {elapsed_time:.2f}초)")
            return True
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"❌ 벡터 스토어 업데이트 실패: {e} (소요시간: {elapsed_time:.2f}초)")
            return False
    
    def run_batch(self):
        """메인 배치 실행"""
        self.logger.info("=" * 60)
        self.logger.info(f"🚀 일일 배치 실행 시작 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("=" * 60)
        
        batch_start_time = time.time()
        
        # 파일 업데이트 확인
        if not self.check_file_updated():
            self.logger.info("📁 파일이 업데이트되지 않아 배치를 건너뜁니다.")
            return True
        
        # 데이터베이스 업데이트
        db_success = self.run_database_update()
        if not db_success:
            self.logger.error("❌ 데이터베이스 업데이트 실패로 배치를 중단합니다.")
            return False
        
        # 벡터 스토어 업데이트
        vector_success = self.run_vectorstore_update()
        if not vector_success:
            self.logger.error("❌ 벡터 스토어 업데이트 실패")
            return False
        
        # 상태 저장
        current_mtime = os.path.getmtime(self.notice_file)
        state = {
            "last_run": datetime.now().isoformat(),
            "last_file_mtime": current_mtime,
            "status": "success"
        }
        self.save_state(state)
        
        batch_elapsed_time = time.time() - batch_start_time
        self.logger.info("=" * 60)
        self.logger.info(f"🎉 일일 배치 실행 완료! (총 소요시간: {batch_elapsed_time:.2f}초)")
        self.logger.info("=" * 60)
        
        return True

def main():
    """메인 함수"""
    try:
        batch = DailyBatch()
        success = batch.run_batch()
        
        if success:
            print("✅ 배치 실행이 성공적으로 완료되었습니다.")
            sys.exit(0)
        else:
            print("❌ 배치 실행 중 오류가 발생했습니다.")
            sys.exit(1)
            
    except Exception as e:
        print(f"❌ 배치 실행 중 예상치 못한 오류가 발생했습니다: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()