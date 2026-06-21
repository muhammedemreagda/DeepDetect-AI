@echo off
title AI Icerik Tespit Sistemi Baslatici (Flutter)
color 0b
echo =======================================================
echo   TUBITAK 2209-A AI Icerik Tespit Sistemi Baslatici
echo =======================================================
echo.

:: Tanimlanan IP Adresi (Cihazinizin IP adresi degismedigi surece bu IP gecerlidir)
set IP_ADDRESS=192.168.1.108

echo [BILGI] Bilgisayarinizin IP Adresi: %IP_ADDRESS%
echo.

:: 1. Flask API Sunucusunu yeni pencerede baslat
echo [1/2] Flask API (Backend) sunucusu yeni pencerede baslatiliyor...
start "DeepDetect API Sunucusu" cmd /k "cd backend && ..\.venv\Scripts\activate.bat && python app.py"

:: 2. Flutter Mobil Uygulamasini Bagli Cihazda/Emulator'de Baslat
echo [2/2] Flutter Mobil Uygulamasi baslatiliyor...
start "DeepDetect Flutter Mobil" cmd /k "cd mobile_flutter && flutter run"

echo.
echo =======================================================
echo   Baslatma Islemi Tamamlandi!
echo.
echo   1. Acilan "API Sunucusu" penceresinde modellerin yuklenmesini bekleyin.
echo   2. Telefonunuz USB ile bagliysa veya emulator aciksa uygulama otomatik kurulacaktir.
echo =======================================================
echo.
pause
