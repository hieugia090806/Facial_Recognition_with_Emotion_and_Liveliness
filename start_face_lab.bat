@echo off
REM Face Recognition Lab: update, set up and start (follows README "Run Face Recognition Lab on Windows").
REM Double click this file in the repository folder. Safe to run again: finished steps are skipped.
REM Temporary helper, do not commit.
setlocal
cd /d "%~dp0"

echo.
echo [1/7] Updating code (branch website_completed)...
git switch website_completed
git pull --ff-only
if errorlevel 1 echo WARNING: git pull failed. Continuing with the local code.

echo.
echo [2/7] Python environment and packages...
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv || goto :fail
)
REM --no-deps: everything is already installed; without it pip tries to downgrade numpy for OpenCV 4.12.
".venv\Scripts\python.exe" -m pip install --no-deps -r requirements.txt || goto :fail
REM MiniFASNet needs OpenCV 4.x (Caffe reader). This .venv is Python 3.15: opencv-python 4.12 asks for numpy<2.3,
REM which has no Python 3.15 wheel, so install OpenCV 4.12 without its numpy pin and keep the installed numpy.
".venv\Scripts\python.exe" -m pip install --no-deps opencv-python==4.12.0.88 || goto :fail
".venv\Scripts\python.exe" -c "import cv2, numpy; print('OpenCV', cv2.__version__, 'numpy', numpy.__version__, 'Caffe reader:', hasattr(cv2.dnn, 'readNetFromCaffe'))" || goto :fail

echo.
echo [3/7] Model weights...
if exist "backend_core\weights\face_recognition\face_embedder_best.pt" (
    echo Face recognition weights already present.
) else (
    ".venv\Scripts\python.exe" -m backend_core.scripts.download_weights --only face_recognition || goto :fail
)
if exist "backend_core\weights\emotion_detection\emotion_efficientnet_b0.pt" (
    echo Emotion weights already present.
) else (
    ".venv\Scripts\python.exe" -m backend_core.scripts.download_weights --only emotion_detection || goto :fail
)

echo.
echo [4/7] Frontend packages...
call npm.cmd --prefix frontend_gui/web ci || goto :fail

echo.
echo [5/7] MiniFASNet (tested revision b6d5f04)...
if exist ".venv\Silent-Face-Anti-Spoofing\src\model_lib\MiniFASNet.py" (
    echo MiniFASNet already present.
) else (
    git init .venv/Silent-Face-Anti-Spoofing || goto :fail
    git -C .venv/Silent-Face-Anti-Spoofing fetch --depth 1 https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git b6d5f04ad78778917853b25c778acef6d5626d15 || goto :fail
    REM The upstream repo has a log folder whose name ends with a space, which Windows cannot create.
    REM Check out only the folders MiniFASNet needs (src and resources).
    git -C .venv/Silent-Face-Anti-Spoofing sparse-checkout set --no-cone /src/ /resources/ || goto :fail
    REM protectNTFS=false only lets that bad name stay in the index; sparse checkout never writes it to disk.
    git -C .venv/Silent-Face-Anti-Spoofing -c core.protectNTFS=false checkout --detach FETCH_HEAD || goto :fail
)

echo.
echo [6/7] Local webcam configuration (.venv\webcam.yaml)...
".venv\Scripts\python.exe" -c "from pathlib import Path; import yaml; c=yaml.safe_load(Path('backend_core/configs/config.yaml').read_text(encoding='utf-8')); c['liveness']['minifasnet_dir']='.venv/Silent-Face-Anti-Spoofing'; Path('.venv/webcam.yaml').write_text(yaml.safe_dump(c), encoding='utf-8')" || goto :fail

echo.
echo [7/7] Starting backend and frontend in two new windows...
start "Face Lab BACKEND (keep open)" cmd /k ".venv\Scripts\python.exe -m backend_core.api --config .venv/webcam.yaml"
timeout /t 20 /nobreak >nul
start "Face Lab FRONTEND (keep open)" cmd /k "npm.cmd --prefix frontend_gui/web run dev -- --host 127.0.0.1 --port 5173 --strictPort"
timeout /t 8 /nobreak >nul
start "" "http://127.0.0.1:5173/#demo"
echo.
echo Done. Backend health check: http://127.0.0.1:8000/api/health
echo To stop the app, press Ctrl+C in the BACKEND and FRONTEND windows.
pause
exit /b 0

:fail
echo.
echo FAILED at the step above. Copy the red error text and send it to Claude.
pause
exit /b 1
