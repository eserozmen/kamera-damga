@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python bulunamadi. Lutfen Python 3.10 veya ustunu kurup PATH'e ekleyin.
    pause
    exit /b 1
)

python -c "import PySide6, cv2, PIL, numpy" >nul 2>&1
if errorlevel 1 (
    echo Eksik bagimliliklar kuruluyor, bu islem birkac dakika surebilir...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Bagimlilik kurulumu basarisiz oldu.
        pause
        exit /b 1
    )
)

python -m kamera_damga.app
if errorlevel 1 pause
endlocal
