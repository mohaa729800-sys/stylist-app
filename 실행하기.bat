@echo off
chcp 65001 > nul
title Stylist AI 실행 중...
echo.
echo ========================================
echo   Stylist AI 시작 중...
echo ========================================
echo.

:: 패키지 설치 확인 및 설치
echo [1/2] 필요한 프로그램 설치 중... (최초 1회만, 시간이 걸려요)
pip install fastapi "uvicorn[standard]" python-multipart Pillow transformers numpy accelerate --quiet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet

echo.
echo [2/2] 앱 실행 중...
echo.
echo ========================================
echo   브라우저에서 아래 주소로 접속하세요:
echo   http://localhost:8000
echo ========================================
echo.
echo (이 창을 닫으면 앱이 꺼져요!)
echo.

:: 브라우저 자동 열기
start http://localhost:8000

:: 서버 실행
cd /d "%~dp0"
uvicorn main:app --host 0.0.0.0 --port 8000

pause
