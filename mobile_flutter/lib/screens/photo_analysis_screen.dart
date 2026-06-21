import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../theme/colors.dart';
import '../utils/api_service.dart';
import '../widgets/model_result_card.dart';

class PhotoAnalysisScreen extends StatefulWidget {
  const PhotoAnalysisScreen({super.key});

  @override
  State<PhotoAnalysisScreen> createState() => _PhotoAnalysisScreenState();
}

class _PhotoAnalysisScreenState extends State<PhotoAnalysisScreen> {
  final ImagePicker _picker = ImagePicker();
  XFile? _imageFile;
  bool _loading = false;
  String? _error;
  Map<String, dynamic>? _result;

  Future<void> _pickImage(ImageSource source) async {
    try {
      final pickedFile = await _picker.pickImage(
        source: source,
        imageQuality: 100,
      );
      if (pickedFile != null) {
        setState(() {
          _imageFile = pickedFile;
          _result = null;
          _error = null;
        });
      }
    } catch (e) {
      setState(() {
        _error = 'Medya seçimi sırasında hata oluştu: $e';
      });
    }
  }

  Future<void> _analyze() async {
    if (_imageFile == null) return;
    setState(() {
      _loading = true;
      _error = null;
      _result = null;
    });

    try {
      final res = await ApiService.predictImage(_imageFile!.path);
      setState(() {
        if (res.containsKey('error')) {
          _error = res['error'];
        } else {
          _result = res;
        }
      });
    } catch (e) {
      setState(() {
        _error = e.toString().replaceFirst('Exception: ', '');
      });
    } finally {
      setState(() {
        _loading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final rec = _getRecommendationDetails();
    final double finalScore = _result != null ? _result!['final_ai_score'] * 100 : 0.0;
    final bool isAi = finalScore >= 50;

    return Scaffold(
      backgroundColor: AppColors.background,
      appBar: AppBar(
        title: const Text(
          'Fotoğraf Analizi',
          style: TextStyle(fontWeight: FontWeight.bold, fontSize: 18, color: AppColors.white),
        ),
        backgroundColor: AppColors.card,
        elevation: 0,
        centerTitle: true,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            
            // Medya Önizleme Alanı
            Container(
              width: double.infinity,
              height: 250,
              decoration: BoxDecoration(
                color: AppColors.card,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: AppColors.border),
              ),
              clipBehavior: _imageFile != null ? Clip.antiAlias : Clip.none,
              child: _imageFile != null
                  ? Stack(
                      fit: StackFit.expand,
                      children: [
                        Image.file(File(_imageFile!.path), fit: BoxFit.cover),
                        Positioned(
                          right: 12,
                          top: 12,
                          child: GestureDetector(
                            onTap: _loading ? null : () => setState(() => _imageFile = null),
                            child: Container(
                              padding: const EdgeInsets.symmetric(vertical: 6, horizontal: 12),
                              decoration: BoxDecoration(
                                color: Colors.black.withOpacity(0.65),
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: const Text(
                                '✖ Kaldır',
                                style: TextStyle(
                                  color: AppColors.white,
                                  fontSize: 10,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ],
                    )
                  : InkWell(
                      onTap: () => _pickImage(ImageSource.gallery),
                      borderRadius: BorderRadius.circular(14),
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: const [
                          Text('🔍', style: TextStyle(fontSize: 40)),
                          SizedBox(height: 12),
                          Text(
                            'Analiz İçin Görüntü Seçin',
                            style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold, color: AppColors.white),
                          ),
                          SizedBox(height: 6),
                          Text(
                            'JPG, PNG veya WEBP dosyaları desteklenir',
                            style: TextStyle(fontSize: 11, color: AppColors.textSecondary),
                          ),
                        ],
                      ),
                    ),
            ),
            const SizedBox(height: 16),

            // Fotoğraf Seçme Butonları (Görsel seçili değilse göster)
            if (_imageFile == null)
              Row(
                children: [
                  Expanded(
                    child: ElevatedButton(
                      onPressed: () => _pickImage(ImageSource.gallery),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppColors.card,
                        side: const BorderSide(color: AppColors.border),
                        padding: const EdgeInsets.symmetric(vertical: 14),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                      ),
                      child: const Text(
                        '📂 Galeriden Seç',
                        style: TextStyle(color: AppColors.white, fontSize: 13, fontWeight: FontWeight.w600),
                      ),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: ElevatedButton(
                      onPressed: () => _pickImage(ImageSource.camera),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppColors.card,
                        side: const BorderSide(color: AppColors.border),
                        padding: const EdgeInsets.symmetric(vertical: 14),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                      ),
                      child: const Text(
                        '📸 Fotoğraf Çek',
                        style: TextStyle(color: AppColors.white, fontSize: 13, fontWeight: FontWeight.w600),
                      ),
                    ),
                  ),
                ],
              ),

            // Analiz Tetikleme Butonu
            if (_imageFile != null && _result == null && !_loading)
              SizedBox(
                width: double.infinity,
                height: 52,
                child: ElevatedButton(
                  onPressed: _analyze,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: AppColors.primary,
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                  ),
                  child: const Text(
                    '⚡ 4 Model ile Analiz Et',
                    style: TextStyle(color: AppColors.black, fontSize: 15, fontWeight: FontWeight.bold),
                  ),
                ),
              ),

            // Yükleme Durumu
            if (_loading)
              Center(
                child: Padding(
                  padding: const EdgeInsets.all(30),
                  child: Column(
                    children: const [
                      CircularProgressIndicator(valueColor: AlwaysStoppedAnimation<Color>(AppColors.primary)),
                      SizedBox(height: 16),
                      Text(
                        '4 Topluluk Modeli Eşzamanlı Analiz Ediyor...',
                        style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: AppColors.primary),
                        textAlign: TextAlign.center,
                      ),
                      SizedBox(height: 6),
                      Text(
                        'Modellerin yüklenmesi ve hesaplama 2-3 sn sürebilir.',
                        style: TextStyle(fontSize: 10, color: AppColors.textSecondary),
                        textAlign: TextAlign.center,
                      ),
                    ],
                  ),
                ),
              ),

            // Hata Durumu
            if (_error != null)
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: AppColors.aiGlass,
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(color: AppColors.ai.withOpacity(0.25)),
                ),
                child: Column(
                  children: [
                    const Text(
                      '⚠ ANALİZ HATASI',
                      style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold, color: AppColors.ai, letterSpacing: 1.5),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      _error!,
                      style: const TextStyle(fontSize: 12, color: AppColors.text, height: 1.5),
                      textAlign: TextAlign.center,
                    ),
                    const SizedBox(height: 14),
                    ElevatedButton(
                      onPressed: _analyze,
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppColors.ai,
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                      ),
                      child: const Text('Yeniden Dene', style: TextStyle(color: AppColors.white, fontSize: 11, fontWeight: FontWeight.bold)),
                    ),
                  ],
                ),
              ),

            // Sonuç Bölümü
            if (_result != null) ...[
              
              // 1. Öneri Rozeti
              if (rec != null)
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: rec['bgColor'],
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: rec['borderColor']),
                  ),
                  child: Row(
                    children: [
                      Text(rec['icon'], style: const TextStyle(fontSize: 24)),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              rec['title'],
                              style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: rec['color']),
                            ),
                            const SizedBox(height: 2),
                            Text(
                              rec['desc'],
                              style: const TextStyle(fontSize: 10, color: AppColors.textSecondary, height: 1.4),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              const SizedBox(height: 16),

              // 2. Nihai Karar Kartı
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  color: isAi ? AppColors.aiGlass : AppColors.realGlass,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: isAi ? AppColors.ai.withOpacity(0.4) : AppColors.real.withOpacity(0.4)),
                ),
                child: Column(
                  children: [
                    const Text(
                      'SİSTEMİN NİHAİ KARARI (ENSEMBLE)',
                      style: TextStyle(fontSize: 9, fontWeight: FontWeight.bold, color: AppColors.textSecondary, letterSpacing: 1.5),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      isAi
                          ? '%${finalScore.toStringAsFixed(1)} YAPAY ZEKÂ'
                          : '%${(100 - finalScore).toStringAsFixed(1)} GERÇEK',
                      style: TextStyle(
                        fontSize: 28,
                        fontWeight: FontWeight.w900,
                        color: isAi ? AppColors.ai : AppColors.real,
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      isAi
                          ? 'Görselde pikseller arası yapay gürültüler veya GAN manipülasyon izleri tespit edilmiştir.'
                          : 'Görselde yapay zekâ izine rastlanmamıştır, doğal fotoğraf özellikleri taşımaktadır.',
                      textAlign: TextAlign.center,
                      style: const TextStyle(fontSize: 11, color: AppColors.text, height: 1.5),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),

              const Text(
                'MODEL DETAYLARI VE KATKILARI',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.bold,
                  color: AppColors.primary,
                  letterSpacing: 2,
                ),
              ),
              const SizedBox(height: 14),

              // 3. Modellerin Listelenmesi
              ModelResultCard(
                modelNumber: 1,
                modelName: 'CIFAKE Dedektörü',
                weight: _result!['weights']['w1']?.toDouble() ?? 0.0,
                expertise: '🎯 Piksel & Gürültü Analizi',
                description: 'Stable Diffusion tabanlı görüntülerdeki piksel gürültülerini ve mikro artifact\'ları inceler.',
                aiScore: _result!['model1_ai']?.toDouble() ?? 0.0,
                isActive: (_result!['weights']['w1']?.toDouble() ?? 0.0) > 0,
                passiveReason: 'Görüntü türü nedeniyle bu modelin ağırlığı düşürüldü.',
              ),

              ModelResultCard(
                modelNumber: 2,
                modelName: 'StyleGAN Yüz Dedektörü',
                weight: _result!['weights']['w2']?.toDouble() ?? 0.0,
                expertise: '👤 Portre & GAN Hataları',
                description: 'StyleGAN ile üretilmiş sahte yüzleri analiz eder, GAN imzalarına odaklanır.',
                aiScore: _result!['model2_ai']?.toDouble() ?? 0.0,
                isActive: (_result!['weights']['w2']?.toDouble() ?? 0.0) > 0,
                passiveReason: 'Görüntüde insan yüzü tespit edilemediği için karara dahil edilmedi.',
              ),

              ModelResultCard(
                modelNumber: 3,
                modelName: 'DeepDetect (Modern AI)',
                weight: _result!['weights']['w3']?.toDouble() ?? 0.0,
                expertise: '✨ Modern AI Estetiği',
                description: 'SDXL, FLUX_DEV ve FLUX_PRO gibi yeni nesil algoritmaların pürüzsüzlük izlerini inceler.',
                aiScore: _result!['model3_ai']?.toDouble() ?? 0.0,
                isActive: (_result!['weights']['w3']?.toDouble() ?? 0.0) > 0,
                passiveReason: 'Görüntü türü nedeniyle bu modelin ağırlığı düşürüldü.',
              ),

              ModelResultCard(
                modelNumber: 4,
                modelName: 'GRAVEX-200K',
                weight: _result!['weights']['w4']?.toDouble() ?? 0.0,
                expertise: '🛡️ Deepfake & Yüz Kompozisyonu',
                description: '200.000+ yüz içeren devasa veri setiyle eğitilmiştir, derin manipülasyonları tespit eder.',
                aiScore: _result!['model4_ai']?.toDouble() ?? 0.0,
                isActive: (_result!['weights']['w4']?.toDouble() ?? 0.0) > 0,
                passiveReason: 'Yüz bulunmayan görüntülerde güvenilirlik düşük olduğundan ağırlığı düşürüldü.',
              ),

              const SizedBox(height: 10),
              
              // Sıfırlama Butonu
              SizedBox(
                width: double.infinity,
                height: 48,
                child: OutlinedButton(
                  onPressed: () {
                    setState(() {
                      _imageFile = null;
                      _result = null;
                    });
                  },
                  style: OutlinedButton.styleFrom(
                    side: const BorderSide(color: AppColors.border),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                  ),
                  child: const Text(
                    '🔄 Başka Görsel Analiz Et',
                    style: TextStyle(color: AppColors.white, fontSize: 13, fontWeight: FontWeight.w600),
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Map<String, dynamic>? _getRecommendationDetails() {
    if (_result == null) return null;
    if (_result!['is_small_image'] == true) {
      return {
        'icon': '🔍',
        'title': 'Düşük Çözünürlüklü Görüntü',
        'desc': 'Model 1 (CIFAKE) daha ağır basacak şekilde (%70) yapılandırıldı.',
        'color': AppColors.warning,
        'bgColor': AppColors.warningGlass,
        'borderColor': AppColors.warning.withOpacity(0.25),
      };
    } else if (_result!['face_detected'] == true) {
      return {
        'icon': '👤',
        'title': 'İnsan Yüzü Tespit Edildi',
        'desc': 'Yüz analizi uzmanı Model 2, 3 ve 4 ağırlıkları artırıldı.',
        'color': AppColors.accent,
        'bgColor': AppColors.accentGlass,
        'borderColor': AppColors.accent.withOpacity(0.25),
      };
    } else {
      return {
        'icon': '🖼️',
        'title': 'Genel Görüntü (Yüzsüz)',
        'desc': 'Model 1 ve 3 ağırlıkları artırıldı, yüz modelleri devredışı bırakıldı.',
        'color': AppColors.primary,
        'bgColor': AppColors.primaryGlass,
        'borderColor': AppColors.primary.withOpacity(0.25),
      };
    }
  }
}
