# models/

Model weights are not stored in git. They ship inside the offline package
(`MediVoiceEdge_<version>_win64_offline.zip`) or can be rebuilt online with
`scripts/fetch_models.py`. Expected layout (≈1.85 GB):

```
models/
  asr/ct2/phowhisper-small-int8/     252 MB  Vietnamese ASR (faster-whisper INT8)
  asr/ct2/distil-small-en-int8/      172 MB  English ASR (faster-whisper INT8)
  mt/ct2/vinai-vi2en-v2-int8/        441 MB  VI→EN MT (CTranslate2 INT8) + tokenizer/
  mt/ct2/vinai-en2vi-v2-int8/        441 MB  EN→VI MT (CTranslate2 INT8) + tokenizer/
  tts/vieneu_hf/hub/...              285 MB  VieNeu-TTS v3 Turbo INT8 + MOSS codec (offline HF cache)
  tts/en_GB-cori-high.onnx(.json)    114 MB  English female voice (Piper)
  tts/en_US-ryan-high.onnx(.json)    121 MB  English male voice (Piper)
  tts/vi_VN-vais1000-medium.onnx     63 MB   Vietnamese fallback voice (Piper)
  mediapipe/                         28 MB   Sign language: MediaPipe hand + pose landmarkers, WASM runtime (browser)
```

Sources, revisions and licenses: `THIRD_PARTY_NOTICES.md`.
