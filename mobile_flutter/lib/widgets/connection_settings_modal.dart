import 'package:flutter/material.dart';
import '../theme/colors.dart';
import '../utils/api_service.dart';

class ConnectionSettingsModal extends StatefulWidget {
  final VoidCallback onSave;

  const ConnectionSettingsModal({super.key, required this.onSave});

  @override
  State<ConnectionSettingsModal> createState() => _ConnectionSettingsModalState();
}

class _ConnectionSettingsModalState extends State<ConnectionSettingsModal> {
  final TextEditingController _controller = TextEditingController();
  bool _testing = false;
  String? _status; // 'success', 'error', null

  @override
  void initState() {
    super.initState();
    _controller.text = ApiService.serverUrl;
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  Future<void> _testConnection() async {
    if (_controller.text.trim().isEmpty) return;
    setState(() {
      _testing = true;
      _status = null;
    });

    final previousUrl = ApiService.serverUrl;
    await ApiService.setServerUrl(_controller.text);

    final isHealthy = await ApiService.checkApiHealth();

    if (isHealthy) {
      setState(() {
        _status = 'success';
      });
    } else {
      setState(() {
        _status = 'error';
      });
      // Eski adrese geri dön
      await ApiService.setServerUrl(previousUrl);
    }

    setState(() {
      _testing = false;
    });
  }

  void _save() async {
    await ApiService.setServerUrl(_controller.text);
    widget.onSave();
    if (mounted) {
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: Container(
        padding: EdgeInsets.only(
          left: 24,
          right: 24,
          top: 24,
          bottom: MediaQuery.of(context).viewInsets.bottom + 24,
        ),
        decoration: const BoxDecoration(
          color: AppColors.card,
          borderRadius: BorderRadius.vertical(top: Radius.circular(16)),
          border: Border(top: BorderSide(color: AppColors.border)),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Center(
              child: Text(
                'Sunucu Bağlantı Ayarı',
                style: TextStyle(
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                  color: AppColors.white,
                ),
              ),
            ),
            const SizedBox(height: 8),
            const Text(
              'Mobil uygulamanın Flask API sunucunuza erişebilmesi için bilgisayarınızın IP adresini girin.',
              textAlign: TextAlign.center,
              style: TextStyle(
                fontSize: 12,
                color: AppColors.textSecondary,
                height: 1.5,
              ),
            ),
            const SizedBox(height: 20),
            
            const Text(
              'SUNUCU URL ADRESİ',
              style: TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.bold,
                color: AppColors.primary,
                letterSpacing: 1,
              ),
            ),
            const SizedBox(height: 6),
            
            TextField(
              controller: _controller,
              style: const TextStyle(color: AppColors.white, fontSize: 14),
              decoration: InputDecoration(
                fillColor: const Color(0xFF07070A),
                filled: true,
                hintText: 'http://192.168.1.100:5000',
                hintStyle: const TextStyle(color: AppColors.muted),
                contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(8),
                  borderSide: const BorderSide(color: AppColors.border),
                ),
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(8),
                  borderSide: const BorderSide(color: AppColors.primary),
                ),
              ),
              autocorrect: false,
              enableSuggestions: false,
              keyboardType: TextInputType.url,
            ),
            const SizedBox(height: 16),

            if (_status == 'success')
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: AppColors.realGlass,
                  borderRadius: BorderRadius.circular(6),
                  border: Border.all(color: AppColors.real.withOpacity(0.2)),
                ),
                child: Row(
                  children: [
                    Container(
                      width: 6,
                      height: 6,
                      decoration: const BoxDecoration(
                        color: AppColors.real,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 8),
                    const Text(
                      'Bağlantı Başarılı (Sunucu Aktif)',
                      style: TextStyle(
                        fontSize: 11,
                        fontWeight: FontWeight.bold,
                        color: AppColors.real,
                      ),
                    ),
                  ],
                ),
              ),

            if (_status == 'error')
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: AppColors.aiGlass,
                  borderRadius: BorderRadius.circular(6),
                  border: Border.all(color: AppColors.ai.withOpacity(0.2)),
                ),
                child: Row(
                  children: [
                    Container(
                      width: 6,
                      height: 6,
                      decoration: const BoxDecoration(
                        color: AppColors.ai,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 8),
                    const Text(
                      'Bağlantı Başarısız (Sunucu Çevrimdışı)',
                      style: TextStyle(
                        fontSize: 11,
                        fontWeight: FontWeight.bold,
                        color: AppColors.ai,
                      ),
                    ),
                  ],
                ),
              ),

            const SizedBox(height: 20),

            Row(
              children: [
                Expanded(
                  flex: 12,
                  child: OutlinedButton(
                    onPressed: _testing ? null : _testConnection,
                    style: OutlinedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      side: const BorderSide(color: AppColors.border),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                    ),
                    child: _testing
                        ? const SizedBox(
                            width: 16,
                            height: 16,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              valueColor: AlwaysStoppedAnimation<Color>(AppColors.primary),
                            ),
                          )
                        : const Text(
                            'Test Et',
                            style: TextStyle(
                              color: AppColors.white,
                              fontWeight: FontWeight.w600,
                              fontSize: 13,
                            ),
                          ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  flex: 10,
                  child: ElevatedButton(
                    onPressed: _save,
                    style: ElevatedButton.styleFrom(
                      backgroundColor: AppColors.primary,
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                    ),
                    child: const Text(
                      'Kaydet',
                      style: TextStyle(
                        color: AppColors.black,
                        fontWeight: FontWeight.bold,
                        fontSize: 13,
                      ),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Center(
              child: TextButton(
                onPressed: () => Navigator.of(context).pop(),
                child: const Text(
                  'Vazgeç',
                  style: TextStyle(color: AppColors.muted, fontSize: 12),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
