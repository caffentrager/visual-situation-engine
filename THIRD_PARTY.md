# 라이선스 및 의존성

엔진 코드의 라이선스는 MIT입니다. [LICENSE](LICENSE)

Google Hugging Face의 TIPSv2 B/14·L/14·SO/14·g/14 모델 카드는 Apache-2.0으로 표시되어 있습니다. Google DeepMind의 GitHub는 소프트웨어 Apache-2.0, 기타 배포 자료 CC-BY-4.0을 명시합니다. 이 저장소에는 가중치와 외부 데이터셋을 포함하지 않습니다. [모델 컬렉션](https://huggingface.co/collections/google/tipsv2) · [업스트림 라이선스](https://github.com/google-deepmind/tips#license-and-disclaimer)

| 용도 | 직접 의존성 |
| --- | --- |
| REST/WebSocket 서버 | FastAPI, Pydantic, Uvicorn |
| 프레임과 이미지 | NumPy, OpenCV headless, Pillow |
| 화면 입력 | DXcam (Windows), MSS |
| 성능 지표 | psutil, nvidia-ml-py |
| 실제 모델 | PyTorch, torchvision, Transformers, SentencePiece, protobuf |
| 테스트와 샘플 클라이언트 | pytest, HTTPX, websockets |
| 선택적 ONNX 실험 | ONNX, ONNX Script, ONNX Runtime |
| 선택적 TensorRT 실험 | NVIDIA TensorRT CUDA 12 휠, 프로젝트 런타임 의존성과 별도 설치 |

지원 범위의 원본은 [pyproject.toml](pyproject.toml)입니다. Windows CUDA 벤치마크 환경의 주요 버전은 Python 3.12.13, torch 2.10.0+cu128, torchvision 0.25.0+cu128, Transformers 5.24.0, OpenCV 4.14.0.94 및 DXcam 0.3.0입니다. GPU 드라이버와 CUDA 바이너리는 NVIDIA 및 각 배포판의 조건을 따릅니다.
