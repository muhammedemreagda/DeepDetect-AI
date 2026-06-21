from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import os
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

app = Flask(__name__)
CORS(app)  # Mobile cihazlardan/emülatörlerden gelen istekler için CORS desteği aktif

# ── Mutlak Yol Yapılandırması (Robust Paths) ──────────────────
# app.py dosyasının bulunduğu dizin (backend/)
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
# Projenin kök dizini (bitirmeApp/)
BASE_DIR = os.path.dirname(BACKEND_DIR)

# ── Fotoğraf modelleri ────────────────────────────────────────
MODEL1_PATH = os.path.join(BASE_DIR, "best_model_v2 (2).h5")
MODEL2_PATH = os.path.join(BASE_DIR, "best_model_faces.h5")
MODEL3_PATH = os.path.join(BASE_DIR, "best_model_deepdetect.h5")
MODEL4_PATH = os.path.join(BASE_DIR, "gravex_200k_best_model.keras")

# ── Video modeli ──────────────────────────────────────────────
VIDEO_MODEL_PATH = os.path.join(BASE_DIR, "best_ff_model_ft3.keras")

model1 = model2 = model3 = model4 = None
video_model = None

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


def load_models():
    global model1, model2, model3, model4, video_model

    # Fotoğraf modelleri
    for name, path, target in [
        ("CIFAKE",       MODEL1_PATH, "model1"),
        ("StyleGAN Yüz", MODEL2_PATH, "model2"),
        ("DeepDetect",   MODEL3_PATH, "model3"),
        ("GRAVEX-200K",  MODEL4_PATH, "model4"),
    ]:
        if os.path.exists(path):
            try:
                globals()[target] = tf.keras.models.load_model(path)
                print(f"✓ {name} yüklendi")
            except Exception as e:
                print(f"⚠ {name} yüklenemedi: {e}")
        else:
            print(f"⚠ {name} bulunamadı: {path}")

    # Video modeli — weights ile yükle
    if os.path.exists(VIDEO_MODEL_PATH):
        try:
            from tensorflow.keras.applications import EfficientNetB0
            from tensorflow.keras import Sequential
            from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D

            base = EfficientNetB0(
                include_top=False,
                weights=None,
                input_shape=(224, 224, 3)
            )
            vm = Sequential([
                base,
                GlobalAveragePooling2D(),
                Dense(256, activation="relu"),
                Dropout(0.5),
                Dense(128, activation="relu"),
                Dropout(0.3),
                Dense(1, activation="sigmoid")
            ])
            vm.build((None, 224, 224, 3))
            vm.load_weights(VIDEO_MODEL_PATH)
            video_model = vm
            print("✓ FF++ Video yüklendi")
        except Exception as e:
            print(f"⚠ Video modeli yüklenemedi: {e}")
    else:
        print(f"⚠ Video modeli bulunamadı: {VIDEO_MODEL_PATH}")


# ── Fotoğraf ön işleme ────────────────────────────────────────
def preprocess_cifake_patches(img_rgb, grid_size=4):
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
            patch = img_rgb[y:y+32, x:x+32]
            patches.append(patch.astype(np.float32) / 255.0)
    return np.array(patches)


def preprocess_general(img_rgb, size):
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)


def preprocess_effnet(img_rgb, size=224):
    img_resized = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.expand_dims(effnet_preprocess(img_resized.astype(np.float32)), axis=0)


def detect_face(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return len(faces) > 0


# ── Video ön işleme ───────────────────────────────────────────
def extract_frames(video_path, max_frames=16):
    """Videodan eşit aralıklı frame çıkarır, EfficientNet preprocess uygular."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, min(max_frames, total), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (224, 224))
        frame_processed = effnet_preprocess(frame_resized.astype(np.float32))
        frames.append(frame_processed)
    cap.release()

    if len(frames) == 0:
        return None
    return np.array(frames)


@app.route('/')
def index():
    return jsonify({
        'status': 'aktif',
        'title': 'AI İçerik Tespit Sistemi REST API',
        'author': 'Muhammed Emre AĞDA',
        'project': 'TÜBİTAK 2209-A',
        'endpoints': {
            'predict': 'POST - Fotoğraf Analizi (4 Model)',
            'predict_video': 'POST - Video Analizi (FF++ Modeli)',
            'health': 'GET - Sistem Sağlık ve Model Durumu'
        }
    })


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi'}), 400

    try:
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({'error': 'Geçersiz görsel dosyası'}), 400
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img_rgb.shape[:2]
        is_small_image = max(h, w) <= 64
        face_detected = detect_face(img_rgb)

        m1_ai = m2_ai = m3_ai = m4_ai = 0.5

        if model1 is not None:
            patches = preprocess_cifake_patches(img_rgb, grid_size=4)
            preds = model1.predict(patches, verbose=0)
            m1_ai = 1 - float(np.mean(preds))

        if model2 is not None:
            p2 = float(model2.predict(preprocess_general(img_rgb, 128), verbose=0)[0][0])
            m2_ai = 1 - p2

        if model3 is not None:
            p3 = float(model3.predict(preprocess_effnet(img_rgb, 224), verbose=0)[0][0])
            m3_ai = 1 - p3

        if model4 is not None:
            p4 = float(model4.predict(preprocess_effnet(img_rgb, 224), verbose=0)[0][0])
            m4_ai = 1 - p4

        # Ağırlıkların ayarlanması
        if is_small_image:
            w1, w2, w3, w4 = 0.70, 0.10, 0.10, 0.10
        elif face_detected:
            w1, w2, w3, w4 = 0.10, 0.30, 0.25, 0.35
        else:
            w1, w2, w3, w4 = 0.30, 0.10, 0.50, 0.10

        final_ai_score = (m1_ai*w1) + (m2_ai*w2) + (m3_ai*w3) + (m4_ai*w4)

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
        return jsonify({'error': f'Sistem hatası: {str(e)}'}), 500


@app.route('/predict_video', methods=['POST'])
def predict_video():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi'}), 400

    if video_model is None:
        return jsonify({'error': 'Video modeli sunucuda yüklü değil'}), 503

    temp_path = os.path.join(BACKEND_DIR, 'temp_video.mp4')
    try:
        # Videoyu geçici dosyaya kaydet
        file.save(temp_path)

        # Frame çıkar
        frames = extract_frames(temp_path, max_frames=16)
        if os.path.exists(temp_path):
            os.remove(temp_path)

        if frames is None or len(frames) == 0:
            return jsonify({'error': 'Videodan analiz edilebilir kare çıkarılamadı'}), 400

        # Her frame için tahmin
        preds = video_model.predict(frames, verbose=0)
        ai_score = float(np.mean(preds))

        return jsonify({
            'ai_score': round(ai_score, 4),
            'frames_analyzed': len(frames),
            'decision': 'deepfake' if ai_score > 0.5 else 'real'
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({'error': f'Sistem hatası: {str(e)}'}), 500


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model1': model1 is not None,
        'model2': model2 is not None,
        'model3': model3 is not None,
        'model4': model4 is not None,
        'video_model': video_model is not None,
    })


if __name__ == '__main__':
    load_models()
    print("\n" + "=" * 55)
    print("  AI REST API — Flask Sunucusu Başlatılıyor")
    print("  Dinleme Adresi: http://0.0.0.0:5000")
    print("=" * 55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
