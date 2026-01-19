@echo off
echo Starting UIDAI Multi-Level Visualization System...
echo.

echo Starting Backend Server...
cd server
start cmd /k "python main.py"
cd ..

echo.
echo Waiting for backend to initialize...
timeout /t 3 /nobreak > nul

echo Starting Frontend Development Server...
cd client
start cmd /k "npm run dev"
cd ..

echo.
echo System is starting up...
echo Backend: http://localhost:8000
echo Frontend: http://localhost:3000
echo.
echo Press any key to exit...
pause > nul