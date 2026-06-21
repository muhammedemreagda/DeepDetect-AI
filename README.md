# DeepDetect AI - Yapay Zekâ ve Deepfake Tespit Sistemi

Bu proje, TÜBİTAK 2209-A Geliştirme Programı kapsamında hazırlanmış uçtan uca bir yapay zekâ içerik tespit sistemidir. 

Sistem, istemci tarafında modern ve performanslı çalışan **Flutter (Dart)** mobil uygulaması, sunucu tarafında ise çoklu yapay zekâ modelini yöneten **Python Flask REST API** yapısını kullanmaktadır.

---

## 📂 Proje Dizin Yapısı

*   `backend/`: Yapay zekâ modellerini barındıran ve tahmin (inference) işlemlerini gerçekleştiren Flask REST API kaynak kodları.
*   `mobile_flutter/`: Mobil uygulamanın arayüz ve ağ katmanını oluşturan Flutter kaynak kodları.
*   `DeepDetect_AI.apk`: Telefonunuza doğrudan kurup test edebileceğiniz üretim sürümü kurulum dosyası (Release APK).
*   `baslat.bat`: Sunucuyu ve mobil derleme sürecini otomatik başlatan Windows toplu iş betiği.

---

## ⚡ Kurulum ve Çalıştırma Adımları

### 1. Sunucu (Flask API) Kurulumu
1. Bilgisayarınızda Python 3.9+ kurulu olduğundan emin olun.
2. `backend` klasörü içerisine girerek gerekli bağımlılıkları yükleyin:
   ```bash
   cd backend
   pip install -r requirements.txt
   ```
3. Model dosyalarının (`.h5` ve `.keras` uzantılı) proje kök dizininde yer aldığından emin olun.
4. API sunucusunu başlatın:
   ```bash
   python app.py
   ```
   *Sunucu başarıyla başladığında modeller yüklenecek ve `http://0.0.0.0:5000` adresinden dinlemeye başlayacaktır.*

### 2. Mobil Uygulama Çalıştırma

#### Yöntem A: Doğrudan APK Kurulumu (Tavsiye Edilen)
Projenin kök dizininde yer alan **`DeepDetect_AI.apk`** dosyasını Android işletim sistemli telefonunuza aktararak doğrudan kurulum yapabilir ve test edebilirsiniz.

#### Yöntem B: Geliştirici Kodunu Derleme
1. Bilgisayarınızda Flutter SDK'sının kurulu olduğundan emin olun.
2. `mobile_flutter` dizinine girip bağımlılıkları yükleyip uygulamayı başlatın:
   ```bash
   cd mobile_flutter
   flutter pub get
   flutter run
   ```

### 3. Cihaz Bağlantısının Yapılandırılması
Uygulama telefonunuzda açıldıktan sonra:
1. Sağ üstteki **Ayarlar ⚙️** simgesine dokunun.
2. Sunucu adresi kısmına bilgisayarınızın yerel IP adresini portuyla birlikte girin (Örn: `http://192.168.1.105:5000`).
3. **Bağlantıyı Test Et** butonuna tıklayarak yeşil onay ışığını gördükten sonra **Kaydet** butonuna basın.

*Not: Yerel ağ bağlantısının kurulabilmesi için bilgisayarınız ve telefonunuzun aynı Wi-Fi ağına bağlı olması ve Windows Defender Güvenlik Duvarı'nı geçici olarak devre dışı bırakmanız gerekmektedir.*
