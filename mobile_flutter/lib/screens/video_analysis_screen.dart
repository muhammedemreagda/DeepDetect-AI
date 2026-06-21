import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:video_player/video_player.dart';
import '../theme/colors.dart';
import '../utils/api_service.dart';
import '../widgets/premium_progress_bar.dart';

class VideoAnalysisScreen extends StatefulWidget {
  const VideoAnalysisScreen({super.key});

  @override
  State<VideoAnalysisScreen> createState() => _VideoAnalysisScreenState();
}

class _VideoAnalysisScreenState extends State<VideoAnalysisScreen> {
  final ImagePicker _picker = ImagePicker();
  XFile? _videoFile;
  VideoPlayerController? _videoController;
  bool _loading = false;
  String? _error;
  Map<String, dynamic>? _result;

  Future<void> _pickVideo() async {
    try {
      final pickedFile = await _picker.pickVideo(
        source: ImageSource.gallery,
        maxDuration: const Duration(minutes: 5),
      );
      if (pickedFile != null) {
        // Eski controller'ı temizle
        await _videoController?.dispose();
        
        final controller = VideoPlayerController.file(File(pickedFile.path));
        await controller.initialize();
        
        setState(() {
          _videoFile = pickedFile;
          _videoController = controller;
          _result = null;
          _error = null;
        });
      }
    } catch (e) {
      setState(() {
        _error = 'Video seçimi sırasında hata oluştu: $e';
      });
    }
  }

  Future<void> _analyze() async {
    if (_videoFile == null) return;
    setState(() {
      _loading = true;
      _error = null;
      _result = null;
    });

    try {
      final res = await ApiService.predictVideo(_videoFile!.path);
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
  void dispose() {
    _videoController?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final double finalScore = _result != null ? _result!['ai_score'] * 100 : 0.0;
    final bool isAi = finalScore >= 50;

    return Scaffold(
      backgroundColor: AppColors.background,
      appBar: AppBar(
        title: const Text(
          'Video Analizi',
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
            
            // Video Önizleme Alanı
            Container(
              width: double.infinity,
              height: 250,
              decoration: BoxDecoration(
                color: AppColors.card,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: AppColors.border),
              ),
              clipBehavior: Clip.antiAlias,
              child: _videoFile != null && _videoController != null
                  ? Stack(
                      alignment: Alignment.center,
                      children: [
                        AspectRatio(
                          aspectRatio: _videoController!.value.aspectRatio,
                          child: VideoPlayer(_videoController!),
                        ),
                        // Oynat / Durdur Butonu
                        GestureDetector(
                          onTap: () {
                            setState(() {
                              _videoController!.value.isPlaying
                                  ? _videoController!.pause()
                                  : _videoController!.play();
                            });
                          },
                          child: Container(
                            width: 50,
                            height: 50,
                            decoration: BoxDecoration(
                              color: Colors.black.withOpacity(0.5),
                              shape: BoxShape.circle,
                            ),
                            child: Icon(
                              _videoController!.value.isPlaying ? Icons.pause : Icons.play_arrow,
                              color: Colors.white,
                              size: 28,
                            ),
                          ),
                        ),
                        Positioned(
                          right: 12,
                          top: 12,
                          child: GestureDetector(
                            onTap: _loading
                                ? null
                                : () async {
                                    await _videoController?.dispose();
                                    setState(() {
                                      _videoFile = null;
                                      _videoController = null;
                                    });
                                  },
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
                      onTap: _pickVideo,
                      borderRadius: BorderRadius.circular(14),
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: const [
                          Text('🎬', style: TextStyle(fontSize: 40)),
                          SizedBox(height: 12),
                          Text(
                            'Analiz İçin Video Seçin',
                            style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold, color: AppColors.white),
                          ),
                          SizedBox(height: 6),
                          Text(
                            'MP4, AVI veya MOV dosyaları desteklenir',
                            style: TextStyle(fontSize: 11, color: AppColors.textSecondary),
                          ),
                        ],
                      ),
                    ),
            ),
            const SizedBox(height: 16),

            // Video Seç Butonu (Seçilmemişse)
            if (_videoFile == null)
              SizedBox(
                width: double.infinity,
                height: 48,
                child: ElevatedButton(
                  onPressed: _pickVideo,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: AppColors.card,
                    side: const BorderSide(color: AppColors.border),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                  ),
                  child: const Text(
                    '📂 Galeriden Video Seç',
                    style: TextStyle(color: AppColors.white, fontSize: 13, fontWeight: FontWeight.w600),
                  ),
                ),
              ),

            // Analiz Butonu
            if (_videoFile != null && _result == null && !_loading)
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
                    '⚡ Video Analiz Et (FF++)',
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
                        'Video Analiz Ediliyor...',
                        style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: AppColors.primary),
                        textAlign: TextAlign.center,
                      ),
                      SizedBox(height: 6),
                      Text(
                        'Eşit aralıklı 16 kare (frame) çıkarılıyor ve analiz ediliyor.',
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
              
              // 1. Teknik Bilgi Rozeti
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: AppColors.primaryGlass,
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(color: AppColors.primary.withOpacity(0.25)),
                ),
                child: Row(
                  children: const [
                    Text('🛡️', style: TextStyle(fontSize: 24)),
                    SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'FaceForensics++ Video Modeli',
                            style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: AppColors.primary),
                          ),
                          SizedBox(height: 2),
                          Text(
                            'EfficientNetB0 + Fine-Tuning · Val Accuracy: %89.4 · Deepfakes, Face2Face ve FaceSwap tekniklerini inceler.',
                            style: TextStyle(fontSize: 10, color: AppColors.textSecondary, height: 1.4),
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
                      'VİDEO TESPİT SONUCU',
                      style: TextStyle(fontSize: 9, fontWeight: FontWeight.bold, color: AppColors.textSecondary, letterSpacing: 1.5),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      isAi
                          ? '%${finalScore.toStringAsFixed(1)} DEEPFAKE'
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
                          ? 'Videonun yapay zekâ modellemesi ile manipüle edildiği, yüz ifadelerinin sentezlendiği tespit edilmiştir.'
                          : 'Videonun orijinal kareler içerdiği, herhangi bir sahte yüz izi taşımadığı tespit edilmiştir.',
                      textAlign: TextAlign.center,
                      style: const TextStyle(fontSize: 11, color: AppColors.text, height: 1.5),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),

              const Text(
                'ANALİZ METRİKLERİ',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.bold,
                  color: AppColors.primary,
                  letterSpacing: 2,
                ),
              ),
              const SizedBox(height: 14),

              // 3. Detaylı Skor Kartı
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: AppColors.card,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: AppColors.border),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Temporal Analiz Sonuçları',
                      style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold, color: AppColors.white),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Yüklediğiniz videodan homojen aralıklarla ${_result!['frames_analyzed']} kare (frame) çekilmiş, her kare üzerinde sınıflandırma yapılarak ortalama skor hesaplanmıştır.',
                      style: const TextStyle(fontSize: 11, color: AppColors.textSecondary, height: 1.5),
                    ),
                    const SizedBox(height: 12),
                    const Divider(color: Colors.white10),
                    const SizedBox(height: 8),
                    Text(
                      isAi ? '%${finalScore.toStringAsFixed(1)}' : '%${(100 - finalScore).toStringAsFixed(1)}',
                      style: TextStyle(
                        fontSize: 24,
                        fontWeight: FontWeight.w800,
                        color: isAi ? AppColors.ai : AppColors.real,
                      ),
                    ),
                    Text(
                      isAi ? '⚠ Deepfake İhtimali' : '✓ Güvenli Video İhtimali',
                      style: const TextStyle(
                        fontSize: 10,
                        color: AppColors.muted,
                      ),
                    ),
                    const SizedBox(height: 10),
                    PremiumProgressBar(aiScore: _result!['ai_score']?.toDouble() ?? 0.0),
                  ],
                ),
              ),
              const SizedBox(height: 10),
              
              // Sıfırlama Butonu
              SizedBox(
                width: double.infinity,
                height: 48,
                child: OutlinedButton(
                  onPressed: () {
                    setState(() {
                      _videoFile = null;
                      _result = null;
                    });
                  },
                  style: OutlinedButton.styleFrom(
                    side: const BorderSide(color: AppColors.border),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                  ),
                  child: const Text(
                    '🔄 Başka Video Analiz Et',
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
}
