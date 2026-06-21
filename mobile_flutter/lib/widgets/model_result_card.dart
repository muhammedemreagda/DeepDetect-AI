import 'package:flutter/material.dart';
import '../theme/colors.dart';
import 'premium_progress_bar.dart';

class ModelResultCard extends StatelessWidget {
  final int modelNumber;
  final String modelName;
  final double weight;
  final String expertise;
  final String description;
  final double aiScore;
  final bool isActive;
  final String passiveReason;

  const ModelResultCard({
    super.key,
    required this.modelNumber,
    required this.modelName,
    required this.weight,
    required this.expertise,
    required this.description,
    required this.aiScore,
    required this.isActive,
    required this.passiveReason,
  });

  @override
  Widget build(BuildContext context) {
    final bool isAi = aiScore > 0.5;
    final double confidence = isAi ? aiScore * 100 : (1 - aiScore) * 100;

    Color expertiseColor;
    Color expertiseBg;
    switch (modelNumber) {
      case 1:
        expertiseColor = AppColors.warning;
        expertiseBg = AppColors.warningGlass;
        break;
      case 2:
        expertiseColor = AppColors.accent;
        expertiseBg = AppColors.accentGlass;
        break;
      case 3:
        expertiseColor = AppColors.ai;
        expertiseBg = AppColors.aiGlass;
        break;
      case 4:
      default:
        expertiseColor = AppColors.primary;
        expertiseBg = AppColors.primaryGlass;
        break;
    }

    return Opacity(
      opacity: isActive ? 1.0 : 0.45,
      child: Container(
        width: double.infinity,
        margin: const EdgeInsets.only(bottom: 16),
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: AppColors.card,
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: AppColors.border),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Üst Satır
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(
                  'MODEL $modelNumber',
                  style: const TextStyle(
                    fontSize: 9,
                    fontWeight: FontWeight.bold,
                    color: AppColors.muted,
                    letterSpacing: 2,
                  ),
                ),
                if (isActive)
                  Container(
                    padding: const EdgeInsets.symmetric(vertical: 2, horizontal: 8),
                    decoration: BoxDecoration(
                      color: AppColors.primaryGlass,
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: AppColors.primary.withOpacity(0.25)),
                    ),
                    child: Text(
                      '%${(weight * 100).round()} Ağırlık',
                      style: const TextStyle(
                        fontSize: 9,
                        fontWeight: FontWeight.bold,
                        color: AppColors.primary,
                      ),
                    ),
                  )
                else
                  Container(
                    padding: const EdgeInsets.symmetric(vertical: 2, horizontal: 8),
                    decoration: BoxDecoration(
                      color: Colors.white.withOpacity(0.05),
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: AppColors.border),
                    ),
                    child: const Text(
                      'Pasif',
                      style: TextStyle(
                        fontSize: 9,
                        fontWeight: FontWeight.bold,
                        color: AppColors.muted,
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 6),
            
            // Model İsmi
            Text(
              modelName,
              style: const TextStyle(
                fontSize: 16,
                fontWeight: FontWeight.bold,
                color: AppColors.white,
              ),
            ),
            const SizedBox(height: 6),

            // Uzmanlık Alanı Rozeti
            Container(
              padding: const EdgeInsets.symmetric(vertical: 3, horizontal: 8),
              decoration: BoxDecoration(
                color: expertiseBg,
                borderRadius: BorderRadius.circular(4),
                border: Border.all(color: expertiseColor.withOpacity(0.2)),
              ),
              child: Text(
                expertise,
                style: TextStyle(
                  fontSize: 9,
                  fontWeight: FontWeight.bold,
                  color: expertiseColor,
                ),
              ),
            ),
            const SizedBox(height: 10),

            // Açıklama
            Text(
              description,
              style: const TextStyle(
                fontSize: 11,
                color: AppColors.textSecondary,
                height: 1.5,
              ),
            ),

            // Pasif Nedeni
            if (!isActive) ...[
              const SizedBox(height: 10),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(8),
                decoration: BoxDecoration(
                  color: Colors.white.withOpacity(0.02),
                  borderRadius: BorderRadius.circular(6),
                ),
                child: Text(
                  '⚠ $passiveReason',
                  style: const TextStyle(
                    fontSize: 10,
                    color: AppColors.muted,
                    fontStyle: FontStyle.italic,
                  ),
                ),
              ),
            ],

            // Sonuç Bölümü (Aktifse)
            if (isActive) ...[
              const SizedBox(height: 12),
              const Divider(color: Colors.white10),
              const SizedBox(height: 8),
              Text(
                '%${confidence.toStringAsFixed(1)}',
                style: TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.w800,
                  color: isAi ? AppColors.ai : AppColors.real,
                ),
              ),
              Text(
                isAi ? '⚠ Yapay Zekâ İhtimali' : '✓ Gerçek İhtimali',
                style: const TextStyle(
                  fontSize: 10,
                  color: AppColors.muted,
                ),
              ),
              const SizedBox(height: 10),
              PremiumProgressBar(aiScore: aiScore),
            ],
          ],
        ),
      ),
    );
  }
}
