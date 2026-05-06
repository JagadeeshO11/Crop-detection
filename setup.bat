@echo off
REM Install dependencies globally
pip install --upgrade pip
pip install -r requirements.txt

REM Run the app
streamlit run app.py

pause
