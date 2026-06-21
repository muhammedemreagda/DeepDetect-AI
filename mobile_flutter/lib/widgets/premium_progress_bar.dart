import 'package:flutter/material.dart';
import '../theme/colors.dart';

class PremiumProgressBar extends StatelessWidget {
  final double aiScore;

  const PremiumProgressBar({super.key, required this.aiScore});

  @override
  Widget build(BuildContext context) {
    final double aiPct = aiScore * 100;
    final double realPct = 100 - aiPct;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            const Text(
              '🚨 Yapay Zekâ',
              style: TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.bold,
                color: AppColors.ai,
              ),
            ),
            const Text(
              'Gerçek ✓',
              style: TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.bold,
                color: AppColors.real,
              ),
            ),
          ],
        ),
        const SizedBox(height: 6),
        ClipRRect(
          borderRadius: BorderRadius.circular(9),
          child: Container(
            height: 18,
            color: AppColors.border,
            child: Stack(
              children: [
                Row(
                  children: [
                    Expanded(
                      flex: (aiPct * 10).round(),
                      child: Container(color: AppColors.ai),
                    ),
                    Expanded(
                      flex: (realPct * 10).round(),
                      child: Container(color: AppColors.real),
                    ),
                  ],
                ),
                Align(
                  alignment: Alignment.center,
                  child: Container(
                    width: 2,
                    color: AppColors.background,
                  ),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 4),
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(
              '%${aiPct.toStringAsFixed(1)}',
              style: const TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.w600,
                color: AppColors.textSecondary,
              ),
            ),
            Text(
              '%${realPct.toStringAsFixed(1)}',
              style: const TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.w600,
                color: AppColors.textSecondary,
              ),
            ),
          ],
        ),
      ],
    );
  }
}
