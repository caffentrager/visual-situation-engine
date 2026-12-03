# TIPS와 TIPSv2 공식 공개 상태

Google DeepMind는 TIPS(ICLR 2025)와 TIPSv2(CVPR 2026)의 소스, PyTorch 및 JAX 체크포인트, 추론 노트북을 공개했습니다. 별도로 Google의 Hugging Face 컬렉션은 TIPSv2의 네 인코더와 DPT 헤드를 배포합니다. 이 프로젝트는 Google의 HF Safetensors와 Transformers 내장 Tipsv2 구현을 사용하며 원격 모델 코드를 실행하지 않습니다. [공식 GitHub](https://github.com/google-deepmind/tips) · [TIPS 논문](https://arxiv.org/abs/2410.16512) · [TIPSv2 논문](https://arxiv.org/abs/2604.12012) · [Google Hugging Face 컬렉션](https://huggingface.co/collections/google/tipsv2)

| 계열 | 공개 모델 | Vision / Text 파라미터 | 참조 해상도 | 임베딩 차원 |
| --- | --- | ---: | ---: | ---: |
| v2 | [B/14](https://huggingface.co/google/tipsv2-b14) | 85.7M / 109.6M | 448² | 768 |
| v2 | [L/14](https://huggingface.co/google/tipsv2-l14) | 303.2M / 183.9M | 448² | 1024 |
| v2 | [SO/14](https://huggingface.co/google/tipsv2-so400m14) | 412.4M / 448.3M | 448² | 1152 |
| v2 | [g/14](https://huggingface.co/google/tipsv2-g14) | 1.1B / 389.1M | 448² | 1536 |
| v1 | S/14-HR | 약 22M / 34M | 448² | 384 |
| v1 | B/14-HR | 85.7M / 109.6M | 448² | 768 |
| v1 | L/14-HR | 303.2M / 183.9M | 448² | 1024 |
| v1 | SO/14-HR | 412.4M / 448.3M | 448² | 1152 |
| v1 | g/14-HR | 1.1B / 389.1M | 448² | 1536 |
| v1 | g/14-LR | 1.1B / 389.1M | 224² | 1536 |

파라미터 열은 공식 저장소의 체크포인트 기준입니다. CVPR 부록 Table 7의 계수에는 차이가 있으며 B/14는 86.3M/109.6M(총 195.9M), L/14는 304.0M/183.9M(487.9M), SO/14는 413.3M/448.3M(861.7M), g/14는 약 1.5B입니다. v1 표의 해상도와 차원은 Google 카드에 따릅니다. HF 카드의 변환본은 Apache-2.0으로 표시되며 DeepMind GitHub는 소프트웨어 Apache-2.0, 기타 배포 자료 CC-BY-4.0을 표기합니다. [CVPR 부록](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cao_TIPSv2_Advancing_Vision-Language_CVPR_2026_supplemental.pdf#page=4) · [공식 체크포인트 표와 라이선스](https://github.com/google-deepmind/tips#checkpoints) · [TIPSv1 모델 카드](https://huggingface.co/google/tipsv1-g14-lowres)

## 입력과 출력

- RGB 이미지는 모델에서 14×14 패치로 처리합니다. 공식 HF 설정은 448×448이며 위치 임베딩 보간으로 패치 크기의 배수 해상도를 사용할 수 있습니다. 프로젝트의 기본값은 224×224, 캐시와 최적화 검증은 [BENCHMARK.md](BENCHMARK.md)에 있습니다.
- Transformers의 get_image_features와 get_text_features에서 pooler_output을 얻고 L2 정규화합니다. 이미지·텍스트와 이미지·이미지 내적을 코사인으로 계산합니다. 텍스트는 SentencePiece 기반으로 최대 64토큰을 사용합니다. 다중 라벨 분류에는 소프트맥스나 온도 보정을 적용하지 않으므로 스코어의 의미는 유사도입니다. 검증에는 영어 프롬프트를 사용했습니다. [Transformers 공식 문서](https://huggingface.co/docs/transformers/v5.24.0/model_doc/tipsv2)
- 공간 특징은 전역 토큰 이후의 패치 토큰이며 224² B/14에서 16×16×768입니다. 공식 데모의 zero-shot segmentation은 패치·텍스트 정렬을 활용하는 별도 후처리 사례입니다. 탐지 박스, 개체 추적, OCR, 동작 인식, 생성형 설명 출력은 기본 인코더 기능의 범위 밖입니다. 프로젝트는 사람 박스에 별도의 Torchvision SSDLite 또는 OpenCV HOG 검출기를 사용합니다. [TIPSv2 공식 데모·노트북](https://gdm-tipsv2.github.io/) · [Torchvision SSDLite](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)
- FP32 가중치가 공개되어 있으며 앱은 PyTorch의 FP32, FP16, BF16 변환 옵션을 제공합니다. FP16은 CUDA, BF16 CUDA는 하드웨어 지원 확인 후 사용합니다. CPU 기본은 FP32이고 CPU BF16은 PyTorch와 CPU 연산지원에 의존합니다. 자체 CPU/GPU 측정은 [벤치마크](BENCHMARK.md)를 참고하세요.
- Google의 공식 릴리스 목록에서 ONNX 또는 TensorRT 체크포인트를 확인하지 못했습니다. 별도 실험으로 B/14 FP32의 고정 형태 이미지·텍스트 전역 임베딩을 ONNX로 변환하고 PyTorch와 대조했습니다. TensorRT 10.16에서는 고정 해상도의 위치 임베딩을 사전 계산한 뒤 B/14 이미지 타워를 변환했습니다. 동적 입력, 텍스트 TensorRT 변환과 서버 통합은 별도 확인이 필요합니다. [실험 결과](BENCHMARK.md#tensorrt-고정-입력-이미지-실험) · [PyTorch ONNX 내보내기](https://docs.pytorch.org/tutorials/beginner/onnx/export_simple_model_to_onnx_tutorial.html) · [NVIDIA TensorRT 지원 표](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html) · [제삼자 변환 프로젝트](https://github.com/Armaggheddon/tips-onnx)
- Windows의 단일 모니터는 DXcam DXGI Desktop Duplication을 우선 사용합니다. 가상 데스크톱은 MSS가 담당합니다. [DXcam 공식 저장소](https://github.com/ra1nty/DXcam)
