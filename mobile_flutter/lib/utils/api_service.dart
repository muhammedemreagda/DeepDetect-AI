import 'dart:convert';
import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

class ApiService {
  static const String _ipKey = 'server_ip';
  static String _serverUrl = '';
  static final List<Function(String)> _listeners = [];

  static String get serverUrl {
    if (_serverUrl.isEmpty) {
      if (Platform.isAndroid && !kIsWeb) {
        _serverUrl = 'http://10.0.2.2:5000'; // Android emulator localhost
      } else {
        _serverUrl = 'http://127.0.0.1:5000';
      }
    }
    return _serverUrl;
  }

  static Future<void> init() async {
    final prefs = await SharedPreferences.getInstance();
    final savedIp = prefs.getString(_ipKey);
    if (savedIp != null && savedIp.isNotEmpty) {
      _serverUrl = savedIp;
    }
  }

  static Future<void> setServerUrl(String url) async {
    String cleanUrl = url.trim();
    if (cleanUrl.endsWith('/')) {
      cleanUrl = cleanUrl.substring(0, cleanUrl.length - 1);
    }
    if (!cleanUrl.startsWith('http://') && !cleanUrl.startsWith('https://')) {
      cleanUrl = 'http://$cleanUrl';
    }
    _serverUrl = cleanUrl;
    
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_ipKey, cleanUrl);

    for (var listener in _listeners) {
      listener(cleanUrl);
    }
  }

  static void subscribe(Function(String) listener) {
    _listeners.add(listener);
  }

  static void unsubscribe(Function(String) listener) {
    _listeners.remove(listener);
  }

  static Future<bool> checkApiHealth() async {
    try {
      final response = await http.get(
        Uri.parse('$serverUrl/health'),
      ).timeout(const Duration(seconds: 4));
      
      if (response.statusCode != 200) return false;
      final data = json.decode(response.body);
      return data['status'] == 'ok';
    } catch (e) {
      debugPrint('API Health Check Error: $e');
      return false;
    }
  }

  static Future<Map<String, dynamic>> predictImage(String filePath) async {
    final request = http.MultipartRequest(
      'POST',
      Uri.parse('$serverUrl/predict'),
    );

    final file = await http.MultipartFile.fromPath(
      'file',
      filePath,
    );
    request.files.add(file);

    final streamedResponse = await request.send().timeout(const Duration(seconds: 15));
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode != 200) {
      try {
        final errData = json.decode(response.body);
        throw Exception(errData['error'] ?? 'Sunucu hatası (${response.statusCode})');
      } catch (_) {
        throw Exception('Analiz sırasında bir sunucu hatası oluştu (${response.statusCode})');
      }
    }

    return json.decode(utf8.decode(response.bodyBytes));
  }

  static Future<Map<String, dynamic>> predictVideo(String filePath) async {
    final request = http.MultipartRequest(
      'POST',
      Uri.parse('$serverUrl/predict_video'),
    );

    final file = await http.MultipartFile.fromPath(
      'file',
      filePath,
    );
    request.files.add(file);

    final streamedResponse = await request.send().timeout(const Duration(seconds: 45));
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode != 200) {
      try {
        final errData = json.decode(response.body);
        throw Exception(errData['error'] ?? 'Sunucu hatası (${response.statusCode})');
      } catch (_) {
        throw Exception('Video analizi sırasında sunucu hatası oluştu (${response.statusCode})');
      }
    }

    return json.decode(utf8.decode(response.bodyBytes));
  }
}
