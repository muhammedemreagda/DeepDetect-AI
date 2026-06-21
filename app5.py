# 4 farklı model var
from flask import Flask, request, jsonify, render_template_string
import numpy as np
import cv2
import os
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

app = Flask(__name__)

# 4 MODELİ DE SİSTEME TANIMLIYORUZ
MODEL1_PATH = "best_model_v2 (2).h5"
MODEL2_PATH = "best_model_faces.h5"
MODEL3_PATH = "best_model_deepdetect.h5" # Senin kurtardığın model
MODEL4_PATH = "gravex_200k_best_model.keras" # Kaggle'da yeni eğittiğimiz şampiyon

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
        print(f"✓ Model 2 (Faces) yüklendi")
    else:
        print(f"⚠ Model 2 bulunamadı: {MODEL2_PATH}")

    if os.path.exists(MODEL3_PATH):
        model3 = tf.keras.models.load_model(MODEL3_PATH)
        print(f"✓ Model 3 (DeepDetect - Özel Müdahale) yüklendi")
    else:
        print(f"⚠ Model 3 bulunamadı: {MODEL3_PATH}")

    if os.path.exists(MODEL4_PATH):
        model4 = tf.keras.models.load_model(MODEL4_PATH)
        print(f"✓ Model 4 (GRAVEX-200K) yüklendi")
    else:
        print(f"⚠ Model 4 bulunamadı: {MODEL4_PATH} - Kaggle'dan indirdiğin dosyayı klasöre at!")


def preprocess_cifake(img_rgb):
    h, w = img_rgb.shape[:2]
    min_side = min(h, w)
    start_x = (w - min_side) // 2
    start_y = (h - min_side) // 2
    img_cropped = img_rgb[start_y:start_y + min_side, start_x:start_x + min_side]
    img_resized = cv2.resize(img_cropped, (32, 32), interpolation=cv2.INTER_AREA)
    img_final = img_resized.astype(np.float32) / 255.0
    return np.expand_dims(img_final, axis=0)


def preprocess_general(img_rgb, size):
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    img_final = img_resized.astype(np.float32) / 255.0
    return np.expand_dims(img_final, axis=0)


def preprocess_effnet(img_rgb, size=224):
    # Model 3 ve Model 4 aynı boyutu (224x224) ve altyapıyı kullanıyor
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    img_float = img_resized.astype(np.float32)
    img_processed = effnet_preprocess(img_float)
    return np.expand_dims(img_processed, axis=0)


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
<title>AI İçerik Tespit Sistemi | 4 Modelli Altyapı</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: 'Segoe UI', sans-serif;
    background: #0a0a0f; color: #e8e8f0;
    min-height: 100vh; display: flex;
    flex-direction: column; align-items: center;
    padding: 40px 20px;
  }
  .container { max-width: 900px; width: 100%; }
  h1 {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #fff, #00e5ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 8px; text-align: center;
  }
  .subtitle { color: #5a5a78; font-size: 13px; text-align:center; margin-bottom:40px; }
  .card {
    background: #11111a; border: 1px solid #1f1f30;
    border-radius: 8px; padding: 32px; margin-bottom: 20px;
  }
  .upload-zone {
    border: 2px dashed #1f1f30; border-radius: 8px;
    padding: 48px 24px; text-align: center; cursor: pointer;
    transition: all .3s; position: relative;
  }
  .upload-zone:hover { border-color: #00e5ff; background: rgba(0,229,255,.04); }
  .upload-zone input { position:absolute; inset:0; opacity:0; cursor:pointer; width:100%; }
  .upload-icon { font-size: 48px; margin-bottom: 12px; }
  .upload-text { color: #5a5a78; font-size: 14px; }
  .upload-text span { color: #00e5ff; }
  #preview-wrap { display:none; margin-top:20px; text-align:center; }
  #preview { max-width:100%; max-height:300px; border-radius:6px; border:1px solid #1f1f30; }
  .btn {
    width: 100%; padding: 14px;
    background: linear-gradient(135deg, #00e5ff, #0088aa);
    border: none; border-radius: 6px; color: #000;
    font-size: 15px; font-weight: 700; cursor: pointer;
    transition: opacity .2s; margin-top: 16px;
  }
  .btn:hover { opacity: .85; }
  .btn:disabled { opacity: .4; cursor: not-allowed; }
  #result { display:none; }

  .recommendation {
    border-radius: 8px; padding: 14px 18px; margin-bottom: 16px;
    font-size: 13px; display: flex; align-items: center; gap: 10px;
  }
  .rec-face    { background: rgba(124,106,247,.1); border: 1px solid rgba(124,106,247,.3); color: #a78bfa; }
  .rec-general { background: rgba(0,229,255,.08);  border: 1px solid rgba(0,229,255,.25);  color: #00e5ff; }
  .rec-icon { font-size: 20px; flex-shrink:0; }
  .rec-text { line-height: 1.5; }
  .rec-text strong { display:block; margin-bottom:2px; }

  /* 4 Model İçin 2x2 Izgara Tasarımı */
  .models-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 20px; }
  .model-card {
    background: #11111a; border: 1px solid #1f1f30;
    border-radius: 8px; padding: 20px; transition: border-color .3s;
  }
  .model-card.recommended { border-color: rgba(0,229,255,.4); }
  .model-card-title {
    font-size: 10px; letter-spacing: 2px; text-transform: uppercase;
    color: #5a5a78; margin-bottom: 4px;
    display: flex; align-items: center; gap: 6px;
  }
  .rec-badge {
    font-size: 9px; padding: 1px 6px; border-radius: 20px;
    background: rgba(0,229,255,.15); color: #00e5ff;
    border: 1px solid rgba(0,229,255,.3); letter-spacing: 1px;
  }
  .model-card-name  { font-size: 14px; font-weight: 700; color: #fff; margin-bottom: 4px; }
  .model-card-desc  { font-size: 11px; color: #5a5a78; margin-bottom: 14px; line-height: 1.6; }
  .model-score      { font-size: 2rem; font-weight: 800; margin-bottom: 2px; }
  .score-ai   { color: #ff3c5a; }
  .score-real { color: #39ff8f; }
  .score-label { font-size: 11px; color: #5a5a78; margin-bottom: 10px; }

  .split-bar-labels { display: flex; justify-content: space-between; font-size: 10px; margin-bottom: 4px; }
  .lbl-ai   { color: #ff3c5a; }
  .lbl-real { color: #39ff8f; }
  .split-bar {
    height: 16px; border-radius: 8px;
    background: #1f1f30; overflow: hidden;
    position: relative; display: flex;
  }
  .split-bar-ai { height: 100%; background: linear-gradient(90deg, #ff3c5a, #ff6b35); transition: width 1s ease; }
  .split-bar-real { height: 100%; background: linear-gradient(90deg, #00c96e, #39ff8f); transition: width 1s ease; flex: 1; }
  .split-bar-divider { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #0a0a0f; transform: translateX(-50%); z-index: 2; }
  .split-bar-pcts { display: flex; justify-content: space-between; font-size: 10px; margin-top: 3px; color: #3a3a50; }

  .decision-card { background: #11111a; border: 1px solid #1f1f30; border-radius: 8px; padding: 24px; text-align: center; }
  .decision-title { font-size: 13px; color: #5a5a78; margin-bottom: 16px; letter-spacing: 1px; text-transform: uppercase; }
  .decision-note  { font-size: 11px; color: #3a3a50; margin-top: 12px; line-height: 1.6; }
  .decision-btns  { display: flex; gap: 12px; justify-content: center; }
  .d-btn { padding: 12px 32px; border-radius: 6px; border: none; font-size: 14px; font-weight: 700; cursor: pointer; transition: all .2s; }
  .d-btn-ai   { background: rgba(255,60,90,.15);  color: #ff3c5a; border: 1px solid rgba(255,60,90,.4); }
  .d-btn-ai:hover   { background: rgba(255,60,90,.3); }
  .d-btn-real { background: rgba(57,255,143,.1);  color: #39ff8f; border: 1px solid rgba(57,255,143,.3); }
  .d-btn-real:hover { background: rgba(57,255,143,.2); }

  .final-card { border-radius: 8px; padding: 24px; text-align: center; margin-top: 16px; display:none; }
  .final-ai   { background: rgba(255,60,90,.08);  border: 1px solid rgba(255,60,90,.3); }
  .final-real { background: rgba(57,255,143,.08); border: 1px solid rgba(57,255,143,.3); }
  .final-label { font-size: 1.8rem; font-weight: 800; }
  .final-ai   .final-label { color: #ff3c5a; }
  .final-real .final-label { color: #39ff8f; }
  .final-sub { font-size: 13px; color: #5a5a78; margin-top: 6px; }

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
  <p class="subtitle">Yapay zekâ ile üretilmiş fotoğraf tespiti · 4 Modelli Hibrit Altyapı</p>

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
    <div>4 model paralel olarak analiz ediyor...</div>
  </div>

  <div class="error" id="error-box"></div>

  <div id="result">
    <div id="recommendation" class="recommendation"></div>

    <div class="models-grid">
      <div class="model-card" id="card1">
        <div class="model-card-title">Model 1 <span class="rec-badge" id="rec1" style="display:none">TAVSİYE</span></div>
        <div class="model-card-name">CIFAKE Dedektörü</div>
        <div class="model-card-desc">Stable Diffusion ve DALL-E ile üretilmiş genel görüntüleri tespit eder.</div>
        <div class="model-score" id="m1-score">—</div>
        <div class="score-label" id="m1-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar"><div class="split-bar-ai" id="m1-bar-ai" style="width:50%"></div><div class="split-bar-real" id="m1-bar-real" style="width:50%"></div><div class="split-bar-divider"></div></div>
        <div class="split-bar-pcts"><span id="m1-pct-ai">%50</span><span id="m1-pct-real">%50</span></div>
      </div>

      <div class="model-card" id="card2">
        <div class="model-card-title">Model 2 <span class="rec-badge" id="rec2" style="display:none">TAVSİYE</span></div>
        <div class="model-card-name">Yüz Dedektörü</div>
        <div class="model-card-desc">StyleGAN ve FLUX ile üretilmiş sahte insan yüzlerini tespit eder.</div>
        <div class="model-score" id="m2-score">—</div>
        <div class="score-label" id="m2-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar"><div class="split-bar-ai" id="m2-bar-ai" style="width:50%"></div><div class="split-bar-real" id="m2-bar-real" style="width:50%"></div><div class="split-bar-divider"></div></div>
        <div class="split-bar-pcts"><span id="m2-pct-ai">%50</span><span id="m2-pct-real">%50</span></div>
      </div>

      <div class="model-card" id="card3">
        <div class="model-card-title">Model 3 <span class="rec-badge" id="rec3" style="display:none">TAVSİYE</span></div>
        <div class="model-card-name">DeepDetect (Özel Sürüm)</div>
        <div class="model-card-desc">Midjourney, SDXL gibi araçlarla üretilmiş görüntülere karşı manuel optimize edilmiş model.</div>
        <div class="model-score" id="m3-score">—</div>
        <div class="score-label" id="m3-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar"><div class="split-bar-ai" id="m3-bar-ai" style="width:50%"></div><div class="split-bar-real" id="m3-bar-real" style="width:50%"></div><div class="split-bar-divider"></div></div>
        <div class="split-bar-pcts"><span id="m3-pct-ai">%50</span><span id="m3-pct-real">%50</span></div>
      </div>

      <div class="model-card" id="card4">
        <div class="model-card-title">Model 4 <span class="rec-badge" id="rec4" style="display:none">FİNAL MODELİ</span></div>
        <div class="model-card-name">GRAVEX-200K</div>
        <div class="model-card-desc">Kaggle'da 200.000 görselle taze eğitildi. "Yalancı Çoban" tuzaklarına karşı %97.1 isabet oranı sağlar.</div>
        <div class="model-score" id="m4-score">—</div>
        <div class="score-label" id="m4-label">—</div>
        <div class="split-bar-labels"><span class="lbl-ai">🚨 Yapay Zekâ</span><span class="lbl-real">Gerçek ✓</span></div>
        <div class="split-bar"><div class="split-bar-ai" id="m4-bar-ai" style="width:50%"></div><div class="split-bar-real" id="m4-bar-real" style="width:50%"></div><div class="split-bar-divider"></div></div>
        <div class="split-bar-pcts"><span id="m4-pct-ai">%50</span><span id="m4-pct-real">%50</span></div>
      </div>
    </div>

    <div class="decision-card">
      <div class="decision-title">// Senin Kararın</div>
      <div class="decision-btns">
        <button class="d-btn d-btn-ai" onclick="userDecide('AI')">🚨 Yapay Zekâ</button>
        <button class="d-btn d-btn-real" onclick="userDecide('REAL')">✅ Gerçek</button>
      </div>
      <div class="decision-note">Model sonuçlarını değerlendirerek kendi kararını ver.</div>
    </div>

    <div class="final-card" id="final-card">
      <div class="final-label" id="final-label"></div>
      <div class="final-sub" id="final-sub"></div>
    </div>
  </div>
</div>

<footer>TÜBİTAK 2209-A · Muhammed Emre AĞDA · Bandırma Onyedi Eylül Üniversitesi</footer>

<script>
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
    document.getElementById('final-card').style.display = 'none';
    [1,2,3,4].forEach(n => {
      document.getElementById(`card${n}`).classList.remove('recommended');
      document.getElementById(`rec${n}`).style.display = 'none';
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
      if (data.face_detected) {
        rec.className = 'recommendation rec-face';
        rec.innerHTML = '<div class="rec-icon">👤</div><div class="rec-text"><strong>Yüz Tespit Edildi</strong>Model 2, Model 3 ve Model 4 bu fotoğraf için belirleyicidir.</div>';
        document.getElementById('card2').classList.add('recommended');
        document.getElementById('card3').classList.add('recommended');
        document.getElementById('card4').classList.add('recommended');
        document.getElementById('rec2').style.display = 'inline';
        document.getElementById('rec3').style.display = 'inline';
        document.getElementById('rec4').style.display = 'inline';
      } else {
        rec.className = 'recommendation rec-general';
        rec.innerHTML = '<div class="rec-icon">🖼️</div><div class="rec-text"><strong>Genel Görüntü</strong>Yüz bulunamadı. Model 1, Model 3 ve Model 4 sonuçlarını dikkate al.</div>';
        document.getElementById('card1').classList.add('recommended');
        document.getElementById('card3').classList.add('recommended');
        document.getElementById('card4').classList.add('recommended');
        document.getElementById('rec1').style.display = 'inline';
        document.getElementById('rec3').style.display = 'inline';
        document.getElementById('rec4').style.display = 'inline';
      }

      // Skorları güncelle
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
      document.getElementById('result').style.display = 'block';

    } catch (err) {
      document.getElementById('loading').style.display = 'none';
      document.getElementById('analyze-btn').disabled = false;
      document.getElementById('error-box').textContent = 'Hata: ' + err.message;
      document.getElementById('error-box').style.display = 'block';
    }
  }

  function userDecide(decision) {
    const card = document.getElementById('final-card');
    card.style.display = 'block';
    if (decision === 'AI') {
      card.className = 'final-card final-ai';
      document.getElementById('final-label').textContent = '🚨 YAPAY ZEKÂ';
      document.getElementById('final-sub').textContent = 'Görüntünün yapay zekâ üretimi olduğu onaylandı.';
    } else {
      card.className = 'final-card final-real';
      document.getElementById('final-label').textContent = '✅ GERÇEK';
      document.getElementById('final-sub').textContent = 'Görüntünün gerçek/doğal olduğu onaylandı.';
    }
    card.scrollIntoView({ behavior: 'smooth' });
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

        face_detected = detect_face(img_rgb)

        m1_ai = 0.5
        m2_ai = 0.5
        m3_ai = 0.5
        m4_ai = 0.5

        # Model 1 — CIFAKE
        if model1 is not None:
            p1 = float(model1.predict(preprocess_cifake(img_rgb), verbose=0)[0][0])
            m1_ai = 1 - p1

        # Model 2 — Faces
        if model2 is not None:
            p2 = float(model2.predict(preprocess_general(img_rgb, 128), verbose=0)[0][0])
            m2_ai = 1 - p2

        # Model 3 — DeepDetect (Eski Modelin - Özel)
        if model3 is not None:
            raw3 = model3.predict(preprocess_effnet(img_rgb, 224), verbose=0)
            p3 = float(raw3[0][0])
            m3_ai = 1 - p3

        # Model 4 — GRAVEX-200K (Yeni Kaggle Şampiyonu)
        if model4 is not None:
            raw4 = model4.predict(preprocess_effnet(img_rgb, 224), verbose=0)
            p4 = float(raw4[0][0])
            m4_ai = 1 - p4 # Kaggle'da ai=0, real=1 olduğu için.

        return jsonify({
            'model1_ai':     round(m1_ai, 4),
            'model2_ai':     round(m2_ai, 4),
            'model3_ai':     round(m3_ai, 4),
            'model4_ai':     round(m4_ai, 4),
            'face_detected': face_detected,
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
    print("\n" + "=" * 50)
    print("  AI İçerik Tespit Sistemi — 4 Modelli Altyapı")
    print("  http://localhost:5000 adresini aç")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)