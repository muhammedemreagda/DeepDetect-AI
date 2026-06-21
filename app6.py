# 4 model var. ağırlıklarına göre ortalama alıyor.
from flask import Flask, request, jsonify, render_template_string
import numpy as np
import cv2
import os
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

app = Flask(__name__)

MODEL1_PATH = "best_model_v2 (2).h5"
MODEL2_PATH = "best_model_faces.h5"
MODEL3_PATH = "best_model_deepdetect.h5"
MODEL4_PATH = "gravex_200k_best_model.keras"

model1 = None
model2 = None
model3 = None
model4 = None

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def load_models():
    global model1, model2, model3, model4
    if os.path.exists(MODEL1_PATH):
        model1 = tf.keras.models.load_model(MODEL1_PATH)
        print(f"✓ Model 1 (CIFAKE) yüklendi")
    else:
        print(f"⚠ Model 1 bulunamadı: {MODEL1_PATH}")

    if os.path.exists(MODEL2_PATH):
        model2 = tf.keras.models.load_model(MODEL2_PATH)
        print(f"✓ Model 2 (StyleGAN Yüz) yüklendi")
    else:
        print(f"⚠ Model 2 bulunamadı: {MODEL2_PATH}")

    if os.path.exists(MODEL3_PATH):
        model3 = tf.keras.models.load_model(MODEL3_PATH)
        print(f"✓ Model 3 (DeepDetect) yüklendi")
    else:
        print(f"⚠ Model 3 bulunamadı: {MODEL3_PATH}")

    if os.path.exists(MODEL4_PATH):
        model4 = tf.keras.models.load_model(MODEL4_PATH)
        print(f"✓ Model 4 (GRAVEX-200K) yüklendi")
    else:
        print(f"⚠ Model 4 bulunamadı: {MODEL4_PATH}")


def preprocess_cifake_patches(img_rgb, grid_size=4):
    """CIFAKE modeli için görüntüyü 32x32 parçalara böler"""
    h, w = img_rgb.shape[:2]
    if h < 32 or w < 32:
        img_resized = cv2.resize(img_rgb, (32, 32), interpolation=cv2.INTER_AREA)
        return np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)

    patches = []
    step_y = (h - 32) / max(1, (grid_size - 1))
    step_x = (w - 32) / max(1, (grid_size - 1))

    for i in range(grid_size):
        for j in range(grid_size):
            y = int(i * step_y)
            x = int(j * step_x)
            patch = img_rgb[y:y + 32, x:x + 32]
            patches.append(patch.astype(np.float32) / 255.0)

    return np.array(patches)


def preprocess_general(img_rgb, size):
    """Standart ön işleme — rescale 1/255"""
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)


def preprocess_effnet(img_rgb, size=224):
    """EfficientNet için ImageNet standartlarında ön işleme"""
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.expand_dims(effnet_preprocess(img_resized.astype(np.float32)), axis=0)


def detect_face(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return len(faces) > 0


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI İçerik Tespit Sistemi | Hibrit Ensemble</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family: 'Segoe UI', sans-serif; background: #0a0a0f; color: #e8e8f0; min-height: 100vh; display: flex; flex-direction: column; align-items: center; padding: 40px 20px; }
  .container { max-width: 900px; width: 100%; }
  h1 { font-size: 2rem; font-weight: 800; background: linear-gradient(135deg, #fff, #00e5ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 8px; text-align: center; }
  .subtitle { color: #5a5a78; font-size: 13px; text-align:center; margin-bottom:40px; }
  .card { background: #11111a; border: 1px solid #1f1f30; border-radius: 8px; padding: 32px; margin-bottom: 20px; }

  /* YÜKLEME ALANI (Senin Orijinal, Çalışan Kodun) */
  .upload-zone { border: 2px dashed #1f1f30; border-radius: 8px; padding: 48px 24px; text-align: center; cursor: pointer; transition: all .3s; position: relative; }
  .upload-zone:hover { border-color: #00e5ff; background: rgba(0,229,255,.04); }
  .upload-zone input { position:absolute; inset:0; opacity:0; cursor:pointer; width:100%; }
  .upload-icon { font-size: 48px; margin-bottom: 12px; }
  .upload-text { color: #5a5a78; font-size: 14px; }
  .upload-text span { color: #00e5ff; }

  #preview-wrap { display:none; margin-top:20px; text-align:center; }
  #preview { max-width:100%; max-height:300px; border-radius:6px; border:1px solid #1f1f30; }
  .btn { width: 100%; padding: 14px; background: linear-gradient(135deg, #00e5ff, #0088aa); border: none; border-radius: 6px; color: #000; font-size: 15px; font-weight: 700; cursor: pointer; transition: opacity .2s; margin-top: 16px; }
  .btn:hover { opacity: .85; }
  .btn:disabled { opacity: .4; cursor: not-allowed; }
  #result { display:none; }

  .recommendation { border-radius: 8px; padding: 14px 18px; margin-bottom: 16px; font-size: 13px; display: flex; align-items: center; gap: 10px; }
  .rec-face { background: rgba(124,106,247,.1); border: 1px solid rgba(124,106,247,.3); color: #a78bfa; }
  .rec-general { background: rgba(0,229,255,.08); border: 1px solid rgba(0,229,255,.25); color: #00e5ff; }
  .rec-small { background: rgba(255,200,74,.08); border: 1px solid rgba(255,200,74,.3); color: #ffc84a; }
  .rec-icon { font-size: 20px; flex-shrink:0; }
  .rec-text { line-height: 1.5; }
  .rec-text strong { display:block; margin-bottom:2px; }

  .models-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 20px; }
  .model-card { background: #11111a; border: 1px solid #1f1f30; border-radius: 8px; padding: 20px; transition: all .3s; }
  .model-card.active  { border-color: rgba(0,229,255,.4); }
  .model-card.passive { opacity: 0.45; }

  .model-card-title { font-size: 10px; letter-spacing: 2px; text-transform: uppercase; color: #5a5a78; margin-bottom: 4px; display: flex; align-items: center; gap: 6px; }
  .weight-badge { font-size: 9px; padding: 1px 7px; border-radius: 20px; background: rgba(0,229,255,.12); color: #00e5ff; border: 1px solid rgba(0,229,255,.25); margin-left: auto; }
  .passive-badge { font-size: 9px; padding: 1px 7px; border-radius: 20px; background: rgba(255,255,255,.05); color: #5a5a78; border: 1px solid #1f1f30; margin-left: auto; }

  .model-card-name { font-size: 14px; font-weight: 700; color: #fff; margin-bottom: 4px; }

  /* ROZETLER */
  .expertise-badge { display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 10px; font-weight: 700; margin-bottom: 8px; }
  .exp-m1 { background: rgba(255,193,7,.1);   color: #ffc107; border: 1px solid rgba(255,193,7,.3); }
  .exp-m2 { background: rgba(167,139,250,.1); color: #a78bfa; border: 1px solid rgba(167,139,250,.3); }
  .exp-m3 { background: rgba(255,60,90,.1);   color: #ff3c5a; border: 1px solid rgba(255,60,90,.3); }
  .exp-m4 { background: rgba(0,229,255,.1);   color: #00e5ff; border: 1px solid rgba(0,229,255,.3); }

  .model-card-desc { font-size: 11px; color: #8a8a98; margin-bottom: 14px; line-height: 1.6; }
  .passive-note { font-size: 10px; color: #3a3a50; font-style: italic; margin-bottom: 10px; }

  .model-score { font-size: 2rem; font-weight: 800; margin-bottom: 2px; }
  .score-ai   { color: #ff3c5a; }
  .score-real { color: #39ff8f; }
  .score-label { font-size: 11px; color: #5a5a78; margin-bottom: 10px; }

  .split-bar-labels { display: flex; justify-content: space-between; font-size: 10px; margin-bottom: 4px; }
  .lbl-ai   { color: #ff3c5a; }
  .lbl-real { color: #39ff8f; }
  .split-bar { height: 16px; border-radius: 8px; background: #1f1f30; overflow: hidden; position: relative; display: flex; }
  .split-bar-ai   { height: 100%; background: linear-gradient(90deg, #ff3c5a, #ff6b35); transition: width 1s ease; }
  .split-bar-real { height: 100%; background: linear-gradient(90deg, #00c96e, #39ff8f); transition: width 1s ease; flex: 1; }
  .split-bar-divider { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #0a0a0f; transform: translateX(-50%); z-index: 2; }
  .split-bar-pcts { display: flex; justify-content: space-between; font-size: 10px; margin-top: 3px; color: #3a3a50; }

  .final-card { background: #11111a; border: 1px solid #1f1f30; border-radius: 8px; padding: 24px; text-align: center; display:none; }
  .final-title { font-size: 11px; color: #5a5a78; margin-bottom: 12px; letter-spacing: 2px; text-transform: uppercase; }
  .final-ai   { background: rgba(255,60,90,.08);  border-color: rgba(255,60,90,.4); }
  .final-real { background: rgba(57,255,143,.08); border-color: rgba(57,255,143,.4); }
  .final-label { font-size: 2.2rem; font-weight: 800; }
  .final-ai   .final-label { color: #ff3c5a; }
  .final-real .final-label { color: #39ff8f; }
  .final-sub { font-size: 14px; font-weight: 600; color: #e8e8f0; margin-top: 6px; }
  .final-weights { font-size: 11px; color: #5a5a78; margin-top: 14px; line-height: 1.8; }
  .final-weights span { color: #00e5ff; }

  .loading { display:none; text-align:center; padding: 20px; color: #00e5ff; }
  .spinner { width: 32px; height: 32px; border: 3px solid #1f1f30; border-top-color: #00e5ff; border-radius: 50%; animation: spin .8s linear infinite; margin: 0 auto 12px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .error { background: rgba(255,200,74,.08); border: 1px solid rgba(255,200,74,.3); border-radius:6px; padding:16px; color:#ffc84a; font-size:13px; display:none; margin-bottom:16px; }
  footer { margin-top:40px; color:#2a2a3a; font-size:11px; letter-spacing:1px; }
  @media(max-width:700px) { .models-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="container">
  <h1>AI İçerik Tespit Sistemi</h1>
  <p class="subtitle">Yapay zekâ ile üretilmiş fotoğraf tespiti · TÜBİTAK 2209-A · 4 Model Ensemble</p>

  <div class="card">
    <div class="upload-zone">
      <input type="file" id="file-input" accept="image/*">
      <div class="upload-icon">🔍</div>
      <div class="upload-text">Görüntü yüklemek için tıkla veya sürükle<br><span>JPG, PNG, WEBP desteklenir</span></div>
    </div>
    <div id="preview-wrap"><img id="preview" src="" alt="Önizleme"></div>
    <button class="btn" id="analyze-btn" onclick="analyze()" disabled>4 Model ile Analiz Et</button>
  </div>

  <div class="loading" id="loading">
    <div class="spinner"></div>
    <div>4 model analiz ediyor...</div>
  </div>

  <div class="error" id="error-box"></div>

  <div id="result">
    <div id="recommendation" class="recommendation"></div>

    <div class="models-grid">

      <div class="model-card" id="card1">
        <div class="model-card-title">
          Model 1
          <span id="badge1" class="weight-badge">%0</span>
        </div>
        <div class="model-card-name">CIFAKE Dedektörü</div>
        <div class="expertise-badge exp-m1">🎯 Piksel & Gürültü Analizi</div>
        <div class="model-card-desc">
          Stable Diffusion v1.4 ile üretilmiş görüntülerdeki piksel gürültüsünü ve mikro artifact'ları tespit etmek için eğitilmiştir.
          Görüntüyü 16 ayrı 32×32 parçaya bölerek analiz eder.
          <br><br>
          <strong style="color:#ffc107">Veri Seti:</strong> CIFAKE — 60k gerçek (CIFAR-10) + 60k Stable Diffusion v1.4
        </div>
        <div id="passive1" class="passive-note" style="display:none">⚠ Bu görüntü türü için ağırlığı düşürüldü.</div>
        <div class="model-score" id="m1-score">—</div>
        <div class="score-label" id="m1-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar">
          <div class="split-bar-ai" id="m1-bar-ai" style="width:50%"></div>
          <div class="split-bar-real" id="m1-bar-real" style="width:50%"></div>
          <div class="split-bar-divider"></div>
        </div>
        <div class="split-bar-pcts"><span id="m1-pct-ai">%50</span><span id="m1-pct-real">%50</span></div>
      </div>

      <div class="model-card" id="card2">
        <div class="model-card-title">
          Model 2
          <span id="badge2" class="weight-badge">%0</span>
        </div>
        <div class="model-card-name">StyleGAN Yüz Dedektörü</div>
        <div class="expertise-badge exp-m2">👤 Portre & GAN Hataları</div>
        <div class="model-card-desc">
          StyleGAN ile üretilmiş sahte insan yüzlerini tespit eder. Göz asimetrisi, saç/cilt birleşim hataları ve GAN'ların yüz hatlarına bıraktığı izlere odaklanır.
          <br><br>
          <strong style="color:#a78bfa">Veri Seti:</strong> 140k Real & Fake Faces — 70k Flickr-Faces-HQ + 70k StyleGAN
        </div>
        <div id="passive2" class="passive-note" style="display:none">⚠ Görüntüde yüz tespit edilemedi — bu model karara katılmıyor.</div>
        <div class="model-score" id="m2-score">—</div>
        <div class="score-label" id="m2-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar">
          <div class="split-bar-ai" id="m2-bar-ai" style="width:50%"></div>
          <div class="split-bar-real" id="m2-bar-real" style="width:50%"></div>
          <div class="split-bar-divider"></div>
        </div>
        <div class="split-bar-pcts"><span id="m2-pct-ai">%50</span><span id="m2-pct-real">%50</span></div>
      </div>

      <div class="model-card" id="card3">
        <div class="model-card-title">
          Model 3
          <span id="badge3" class="weight-badge">%0</span>
        </div>
        <div class="model-card-name">DeepDetect (Modern AI)</div>
        <div class="expertise-badge exp-m3">✨ Modern AI Estetiği</div>
        <div class="model-card-desc">
          SDXL, FLUX_DEV ve FLUX_PRO gibi modern AI araçlarının ürettiği görüntüleri tespit eder. Midjourney ve benzeri araçların aşırı kusursuz "sinematik" estetiğini tanır.
          <br><br>
          <strong style="color:#ff3c5a">Veri Seti:</strong> DeepDetect-2025 — SDXL + FLUX_DEV + FLUX_PRO (48k gerçek + 41k AI)
        </div>
        <div id="passive3" class="passive-note" style="display:none">⚠ Bu görüntü türü için ağırlığı düşürüldü.</div>
        <div class="model-score" id="m3-score">—</div>
        <div class="score-label" id="m3-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar">
          <div class="split-bar-ai" id="m3-bar-ai" style="width:50%"></div>
          <div class="split-bar-real" id="m3-bar-real" style="width:50%"></div>
          <div class="split-bar-divider"></div>
        </div>
        <div class="split-bar-pcts"><span id="m3-pct-ai">%50</span><span id="m3-pct-real">%50</span></div>
      </div>

      <div class="model-card" id="card4">
        <div class="model-card-title">
          Model 4
          <span id="badge4" class="weight-badge">%0</span>
        </div>
        <div class="model-card-name">GRAVEX-200K</div>
        <div class="expertise-badge exp-m4">🛡️ Deepfake & Yüz Kompozisyonu</div>
        <div class="model-card-desc">
          Sistemin en kapsamlı modelidir. FaceForensics++, DFDC, Celeb-DF v2 ve Stable Diffusion yüzleri dahil 6 farklı kaynaktan derlenen 200.000 yüz görüntüsüyle eğitilmiştir.
          Tüm görüntüler yüz içerdiğinden yüzsüz görüntülerde ağırlığı düşürülür.
          <br><br>
          <strong style="color:#00e5ff">Veri Seti:</strong> GRAVEX-200K — FF++, DFDC, CelebDF v2, SD Faces, 140k Real/Fake (6 kaynak)
        </div>
        <div id="passive4" class="passive-note" style="display:none">⚠ Yüzsüz görüntülerde güvenilirliği düşük — ağırlığı azaltıldı.</div>
        <div class="model-score" id="m4-score">—</div>
        <div class="score-label" id="m4-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar">
          <div class="split-bar-ai" id="m4-bar-ai" style="width:50%"></div>
          <div class="split-bar-real" id="m4-bar-real" style="width:50%"></div>
          <div class="split-bar-divider"></div>
        </div>
        <div class="split-bar-pcts"><span id="m4-pct-ai">%50</span><span id="m4-pct-real">%50</span></div>
      </div>

    </div>

    <div class="final-card" id="final-card">
      <div class="final-title">SİSTEMİN NİHAİ KARARI — AĞIRLIKLI TOPLULUK OYLAMASI</div>
      <div class="final-label" id="final-label">...</div>
      <div class="final-sub" id="final-sub"></div>
      <div class="final-weights" id="final-weights"></div>
    </div>
  </div>
</div>

<footer>TÜBİTAK 2209-A · Muhammed Emre AĞDA · Bandırma Onyedi Eylül Üniversitesi</footer>

<script>
  // YÜKLEME ALANI JS (Senin Orijinal, Çalışan Kodun)
  let selectedFile = null;

  document.getElementById('file-input').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (!file) return;
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = function(ev) {
      document.getElementById('preview').src = ev.target.result;
      document.getElementById('preview-wrap').style.display = 'block';
      document.getElementById('analyze-btn').disabled = false;
      document.getElementById('result').style.display = 'none';
      document.getElementById('error-box').style.display = 'none';
    };
    reader.readAsDataURL(file);
  });

  async function analyze() {
    if (!selectedFile) return;
    document.getElementById('loading').style.display = 'block';
    document.getElementById('result').style.display = 'none';
    document.getElementById('error-box').style.display = 'none';
    document.getElementById('analyze-btn').disabled = true;

    // Kart durumlarını sıfırla
    [1,2,3,4].forEach(n => {
      document.getElementById(`card${n}`).className = 'model-card';
      document.getElementById(`passive${n}`).style.display = 'none';
    });

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch('/predict', { method: 'POST', body: formData });
      const data = await res.json();
      document.getElementById('loading').style.display = 'none';
      document.getElementById('analyze-btn').disabled = false;

      if (data.error) {
        document.getElementById('error-box').textContent = data.error;
        document.getElementById('error-box').style.display = 'block';
        return;
      }

      // Tavsiye kutusu
      const rec = document.getElementById('recommendation');
      if (data.is_small_image) {
        rec.className = 'recommendation rec-small';
        rec.innerHTML = '<div class="rec-icon">🔍</div><div class="rec-text"><strong>Düşük Çözünürlüklü Görüntü</strong>Model 1 (piksel analizi) bu görüntü için daha ağır basmaktadır.</div>';
      } else if (data.face_detected) {
        rec.className = 'recommendation rec-face';
        rec.innerHTML = '<div class="rec-icon">👤</div><div class="rec-text"><strong>İnsan Yüzü Tespit Edildi</strong>Model 2, 3 ve 4 yüz analizi konusunda uzman — ağırlıkları artırıldı.</div>';
      } else {
        rec.className = 'recommendation rec-general';
        rec.innerHTML = '<div class="rec-icon">🖼️</div><div class="rec-text"><strong>Genel Görüntü (Yüzsüz)</strong>Model 2 ve 4 yalnızca yüz görüntülerinde güvenilirdir — ağırlıkları düşürüldü.</div>';
      }

      // Kart aktif/pasif durumu ve ağırlık rozetleri
      const w = data.weights;
      const weights = [w.w1, w.w2, w.w3, w.w4];
      weights.forEach((weight, i) => {
        const n = i + 1;
        const card = document.getElementById(`card${n}`);
        const badge = document.getElementById(`badge${n}`);
        const passive = document.getElementById(`passive${n}`);

        if (weight === 0) {
          card.classList.add('passive');
          badge.className = 'passive-badge';
          badge.textContent = 'Pasif';
          passive.style.display = 'block';
        } else {
          card.classList.add('active');
          badge.className = 'weight-badge';
          badge.textContent = '%' + (weight * 100).toFixed(0);
        }
      });

      // Model skorlarını güncelle
      const updateModelUI = (num, ai_val) => {
        const ai_pct   = (ai_val * 100).toFixed(1);
        const real_pct = (100 - ai_pct).toFixed(1);
        const isAi = ai_val > 0.5;
        document.getElementById(`m${num}-score`).textContent = '%' + (isAi ? ai_pct : real_pct);
        document.getElementById(`m${num}-score`).className = 'model-score ' + (isAi ? 'score-ai' : 'score-real');
        document.getElementById(`m${num}-label`).textContent = isAi ? '⚠ Yapay Zekâ İhtimali' : '✓ Gerçek İhtimali';
        document.getElementById(`m${num}-bar-ai`).style.width   = ai_pct + '%';
        document.getElementById(`m${num}-bar-real`).style.width = real_pct + '%';
        document.getElementById(`m${num}-pct-ai`).textContent   = '%' + ai_pct;
        document.getElementById(`m${num}-pct-real`).textContent = '%' + real_pct;
      };

      updateModelUI(1, data.model1_ai);
      updateModelUI(2, data.model2_ai);
      updateModelUI(3, data.model3_ai);
      updateModelUI(4, data.model4_ai);

      // Final karar
      const finalCard = document.getElementById('final-card');
      const finalScore = data.final_ai_score * 100;
      finalCard.style.display = 'block';

      if (finalScore >= 50) {
        finalCard.className = 'final-card final-ai';
        document.getElementById('final-label').textContent = '%' + finalScore.toFixed(1) + ' YAPAY ZEKÂ';
        document.getElementById('final-sub').textContent = 'Bu görüntünün sentetik/üretilmiş olduğu tespit edildi.';
      } else {
        finalCard.className = 'final-card final-real';
        document.getElementById('final-label').textContent = '%' + (100 - finalScore).toFixed(1) + ' GERÇEK';
        document.getElementById('final-sub').textContent = 'Bu görüntünün doğal bir fotoğraf olduğu tespit edildi.';
      }

      // Ağırlık açıklaması
      const scenario = data.is_small_image ? 'Küçük Görüntü Modu'
                     : data.face_detected   ? 'Yüz Tespit Edildi Modu'
                                            : 'Genel Görüntü Modu';

      document.getElementById('final-weights').innerHTML =
        `<span>Senaryo: ${scenario}</span><br>
         CIFAKE (${(w.w1*100).toFixed(0)}%) &nbsp;|&nbsp;
         StyleGAN Yüz (${(w.w2*100).toFixed(0)}%) &nbsp;|&nbsp;
         DeepDetect (${(w.w3*100).toFixed(0)}%) &nbsp;|&nbsp;
         GRAVEX-200K (${(w.w4*100).toFixed(0)}%)`;

      document.getElementById('result').style.display = 'block';

    } catch (err) {
      document.getElementById('loading').style.display = 'none';
      document.getElementById('analyze-btn').disabled = false;
      document.getElementById('error-box').textContent = 'Hata: ' + err.message;
      document.getElementById('error-box').style.display = 'block';
    }
  }
</script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi'})

    try:
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img_rgb.shape[:2]
        is_small_image = max(h, w) <= 64
        face_detected = detect_face(img_rgb)

        m1_ai = m2_ai = m3_ai = m4_ai = 0.5

        # Model 1 — CIFAKE (32x32 patching, rescale 1/255)
        if model1 is not None:
            patches = preprocess_cifake_patches(img_rgb, grid_size=4)
            preds = model1.predict(patches, verbose=0)
            p1 = float(np.mean(preds))
            m1_ai = 1 - p1

        # Model 2 — StyleGAN Yüz (128x128, rescale 1/255)
        if model2 is not None:
            p2 = float(model2.predict(preprocess_general(img_rgb, 128), verbose=0)[0][0])
            m2_ai = 1 - p2

        # Model 3 — DeepDetect (224x224, EfficientNet preprocess_input)
        if model3 is not None:
            p3 = float(model3.predict(preprocess_effnet(img_rgb, 224), verbose=0)[0][0])
            m3_ai = 1 - p3

        # Model 4 — GRAVEX-200K (224x224, EfficientNet preprocess_input)
        if model4 is not None:
            p4 = float(model4.predict(preprocess_effnet(img_rgb, 224), verbose=0)[0][0])
            m4_ai = 1 - p4

        # ── ADAPTIVE ENSEMBLE AĞIRLIKLARI ────────────────────────────────
        if is_small_image:
            w1, w2, w3, w4 = 0.60, 0.10, 0.15, 0.15
        elif face_detected:
            w1, w2, w3, w4 = 0.05, 0.30, 0.30, 0.35
        else:
            w1, w2, w3, w4 = 0.30, 0.00, 0.55, 0.15

        final_ai_score = (m1_ai * w1) + (m2_ai * w2) + (m3_ai * w3) + (m4_ai * w4)

        return jsonify({
            'model1_ai': round(m1_ai, 4),
            'model2_ai': round(m2_ai, 4),
            'model3_ai': round(m3_ai, 4),
            'model4_ai': round(m4_ai, 4),
            'face_detected': face_detected,
            'is_small_image': is_small_image,
            'final_ai_score': round(final_ai_score, 4),
            'weights': {'w1': w1, 'w2': w2, 'w3': w3, 'w4': w4}
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Sistem hatası: {str(e)}'})


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model1': model1 is not None,
        'model2': model2 is not None,
        'model3': model3 is not None,
        'model4': model4 is not None,
    })


if __name__ == '__main__':
    load_models()
    print("\n" + "=" * 55)
    print("  AI İçerik Tespit Sistemi — 4 Model Adaptive Ensemble")
    print("  http://localhost:5000 adresini aç")
    print("=" * 55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)