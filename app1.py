# ============================================================
#  YAPAY ZEKA İÇERİK TESPİT — FLASK WEB ARAYÜZÜ
#  Raporda: "Flask tabanlı web arayüzü ile bütünleştirme"
#  Kullanım: python app.py → http://localhost:5000
#  Yalnızca CIFAKE modeli var
# ============================================================

from flask import Flask, request, jsonify, render_template_string
import numpy as np
import cv2
import base64
import os
from io import BytesIO
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

# ── Model yükle ───────────────────────────────────────────────
MODEL_PATH = "best_model_v2 (2).h5"
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"✓ Model yüklendi: {MODEL_PATH}")
    else:
        print(f"⚠ Model bulunamadı: {MODEL_PATH}")
        print("  Önce train_model.py çalıştır!")

def preprocess_image(img_array, target_size=32):
    """OpenCV ile görüntü ön işleme"""
    # 32x32'ye küçült
    img = cv2.resize(img_array, (target_size, target_size),
                     interpolation=cv2.INTER_AREA)
    # Normalize
    img = img.astype(np.float32) / 255.0
    # Batch boyutu ekle
    img = np.expand_dims(img, axis=0)
    return img

# ── HTML ARAYÜZÜ ──────────────────────────────────────────────
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI İçerik Tespit Sistemi</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: 'Segoe UI', sans-serif;
    background: #0a0a0f;
    color: #e8e8f0;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 40px 20px;
  }
  .container { max-width: 700px; width: 100%; }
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
  .result-real {
    background: rgba(57,255,143,.08); border: 1px solid rgba(57,255,143,.3);
    border-radius: 8px; padding: 24px; text-align: center;
  }
  .result-fake {
    background: rgba(255,60,90,.08); border: 1px solid rgba(255,60,90,.3);
    border-radius: 8px; padding: 24px; text-align: center;
  }
  .result-label { font-size: 2rem; font-weight: 800; margin-bottom: 8px; }
  .result-real .result-label { color: #39ff8f; }
  .result-fake .result-label { color: #ff3c5a; }
  .result-conf { font-size: 14px; color: #5a5a78; margin-bottom: 16px; }
  .confidence-bar-wrap { background: #1f1f30; border-radius: 4px; height: 8px; overflow:hidden; }
  .confidence-bar { height: 100%; border-radius: 4px; transition: width .8s ease; }
  .bar-real { background: #39ff8f; }
  .bar-fake { background: #ff3c5a; }
  .breakdown { margin-top: 16px; font-size: 12px; color: #5a5a78; }
  .loading { display:none; text-align:center; padding: 20px; color: #00e5ff; }
  .spinner {
    width: 32px; height: 32px; border: 3px solid #1f1f30;
    border-top-color: #00e5ff; border-radius: 50%;
    animation: spin .8s linear infinite; margin: 0 auto 12px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .error { background: rgba(255,200,74,.08); border: 1px solid rgba(255,200,74,.3); border-radius:6px; padding:16px; color:#ffc84a; font-size:13px; display:none; }
  footer { margin-top:40px; color:#2a2a3a; font-size:11px; letter-spacing:1px; }
</style>
</head>
<body>
<div class="container">
  <h1>AI İçerik Tespit Sistemi</h1>
  <p class="subtitle">Yapay zekâ ile üretilmiş fotoğraf tespiti · EfficientNet Transfer Learning</p>

  <div class="card">
    <div class="upload-zone" id="drop-zone">
      <input type="file" id="file-input" accept="image/*">
      <div class="upload-icon">🔍</div>
      <div class="upload-text">
        Görüntü yüklemek için tıkla veya sürükle<br>
        <span>JPG, PNG, WEBP desteklenir</span>
      </div>
    </div>

    <div id="preview-wrap">
      <img id="preview" src="" alt="Önizleme">
    </div>

    <button class="btn" id="analyze-btn" onclick="analyze()" disabled>
      Analiz Et
    </button>
  </div>

  <div class="loading" id="loading">
    <div class="spinner"></div>
    <div>Model analiz ediyor...</div>
  </div>

  <div class="error" id="error-box"></div>

  <div id="result"></div>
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

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch('/predict', { method: 'POST', body: formData });
      const data = await response.json();

      document.getElementById('loading').style.display = 'none';
      document.getElementById('analyze-btn').disabled = false;

      if (data.error) {
        document.getElementById('error-box').textContent = data.error;
        document.getElementById('error-box').style.display = 'block';
        return;
      }

      const isReal = data.prediction === 'REAL';
      const conf = (data.confidence * 100).toFixed(1);
      const cls = isReal ? 'result-real' : 'result-fake';
      const emoji = isReal ? '✅' : '🚨';
      const label = isReal ? 'GERÇEK GÖRÜNTÜ' : 'YAPAY ZEKA ÜRETİMİ';
      const barCls = isReal ? 'bar-real' : 'bar-fake';

      document.getElementById('result').style.display = 'block';
      document.getElementById('result').innerHTML = `
        <div class="${cls}">
          <div class="result-label">${emoji} ${label}</div>
          <div class="result-conf">Güven Skoru: <strong>%${conf}</strong></div>
          <div class="confidence-bar-wrap">
            <div class="confidence-bar ${barCls}" style="width:${conf}%"></div>
          </div>
          <div class="breakdown">
            AI Olasılığı: %${(data.ai_probability * 100).toFixed(1)} &nbsp;|&nbsp;
            Gerçek Olasılığı: %${((1 - data.ai_probability) * 100).toFixed(1)}
          </div>
        </div>
      `;
    } catch (err) {
      document.getElementById('loading').style.display = 'none';
      document.getElementById('analyze-btn').disabled = false;
      document.getElementById('error-box').textContent = 'Sunucu hatası: ' + err.message;
      document.getElementById('error-box').style.display = 'block';
    }
  }
</script>
</body>
</html>
"""

# ── API ENDPOINT'LERİ ──────────────────────────────────────────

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

    allowed = {'jpg', 'jpeg', 'png', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': f'Desteklenmeyen format: {ext}'})

    try:
        # Görüntüyü oku
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Ön işleme
        processed = preprocess_image(img)

        # Tahmin
        if model is None:
            return jsonify({'error': 'Model yüklenmemiş. Önce train_model.py çalıştır!'})

        pred_prob = float(model.predict(processed, verbose=0)[0][0])

        # FAKE=0, REAL=1
        prediction = 'REAL' if pred_prob > 0.5 else 'FAKE'
        confidence = pred_prob if pred_prob > 0.5 else (1 - pred_prob)
        ai_probability = 1 - pred_prob  # FAKE olasılığı

        return jsonify({
            'prediction': prediction,
            'confidence': round(confidence, 4),
            'ai_probability': round(ai_probability, 4),
            'raw_score': round(pred_prob, 4)
        })

    except Exception as e:
        return jsonify({'error': f'İşlem hatası: {str(e)}'})

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_path': MODEL_PATH
    })

# ── BAŞLAT ────────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    print("\n" + "="*50)
    print("  AI İçerik Tespit Sistemi Başlatılıyor...")
    print("  http://localhost:5000 adresini aç")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)