@echo off
REM =============================================================================
REM One-Click Automated Benchmark Runner for NLP Sentence Matching
REM =============================================================================
cd /d "%~dp0"
echo =============================================================================
echo Starting End-to-End NLP Sentence Matching Automation
echo =============================================================================

if exist ".\.venv\Scripts\python.exe" (
    ".\.venv\Scripts\python.exe" run_all.py %*
) else (
    python run_all.py %*
)

echo.
echo =============================================================================
echo All operations complete. Press any key to exit.
echo =============================================================================
pause
