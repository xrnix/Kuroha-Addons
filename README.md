# Kuroha Add-ons

Standalone repository for Kuroha's optional in-app dynamic add-ons (loaded in-process via `PathClassLoader` with zero external APK installs).

## Modules
- **`translate-addon`** (`kuroha-translate-addon.apk`): On-device ML Kit multi-script OCR (Japanese, Korean, Chinese, Latin) + offline ML Kit Translate.
- **`upscale-addon`** (`kuroha-upscale-addon.apk`): On-device neural 2× super-resolution (ONNX Runtime Android + Anime4K-GAN-x2 FP16) + real-time Android 13+ AGSL GPU Anime4K/CAS shaders.
