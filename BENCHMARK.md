# 벤치마크

2026-12-03 Windows 실측입니다. AMD Ryzen 5 5600(6코어), RAM 64 GB, GeForce RTX 3070 8 GiB 및 NVIDIA 드라이버 621.47에서 Python 3.12.13, PyTorch 2.10.0+cu128, Transformers 5.24.0을 사용했습니다. 실행별 원본은 [results](results)에 있습니다.

## 재현

~~~powershell
Set-Location E:\llama\visual-situation-engine
.\.venv\Scripts\python.exe -m visual_situation.benchmark --device cuda --precision fp16 --iterations 40 --output .runtime\result.json
~~~

이미 받은 모델은 기본적으로 오프라인 캐시에서 읽습니다. 다른 가중치를 받으면서 실행하려면 --download를 지정합니다. 로딩 시간에는 Python 모듈 초기화와 가중치 로딩이 포함되고 아래 결과는 네트워크 다운로드를 제외합니다. 첫 추론은 패치 특징을 CPU로 가져온 단일 이미지입니다. 정상 상태 측정은 40회 이미지 전처리, 임베딩, 두 라벨 계산을 포함합니다. 텍스트 캐시와 no_grad 비교용으로 --no-text-cache와 --no-inference-mode, 변화 게이트 비교용으로 --no-gate를 사용합니다. --model, --device, --precision, --size로 조합을 선택할 수 있습니다.

## 추론 실측

ms 단위입니다. 직렬 FPS는 평균 지연의 역수입니다. 최고 샘플 FPS는 지연이 가장 낮았던 한 번의 역수로, 지속 캡처 FPS와는 별도로 집계합니다.

| 모델 / 장치 / 정밀도 / 입력 | 로드 ms | 첫 추론 ms | 평균 | P50 | P95 | P99 | 직렬 / 최고 FPS | CUDA 예약 피크 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B/14 · CUDA FP16 · 224² | 6,222 | 353 | 12.36 | 11.84 | 17.79 | 20.60 | 80.9 / 119.8 | 416 |
| B/14 · CUDA FP32 · 224² | 5,633 | 211 | 13.65 | 13.61 | 15.70 | 21.91 | 73.2 / 90.9 | 846 |
| B/14 · CUDA BF16 · 224² | 5,934 | 275 | 10.88 | 10.46 | 14.86 | 17.71 | 91.9 / 121.1 | 416 |
| B/14 · CUDA FP16 · 448² | 5,988 | 373 | 18.57 | 17.56 | 24.01 | 28.23 | 53.8 / 75.5 | 432 |
| B/14 · CPU FP32 · 224² | 5,238 | 182 | 188.46 | 170.07 | 289.43 | 355.61 | 5.3 / 6.2 | — |
| L/14 · CUDA FP16 · 224² | 7,122 | 323 | 26.16 | 24.25 | 38.20 | 53.80 | 38.2 / 53.9 | 972 |

CUDA 예약 피크는 PyTorch 프로세스 할당기이고 카드 전체 피크는 NVML 지표입니다. CPU 프로필에서도 화면을 구동하는 GPU의 카드 전체 사용량이 잡힙니다. RAM은 최대 관측값, CPU/GPU 사용률은 로딩과 정상 상태를 포함한 200ms 표본의 산술평균입니다.

| 프로필 | 프로세스 RAM MiB | 시스템 RAM MiB | GPU 전체 VRAM MiB | 시스템 CPU % | GPU % |
| --- | ---: | ---: | ---: | ---: | ---: |
| B/14 CUDA FP16 224² | 1,830 | 16,068 | 2,380 | 42.3 | 34.6 |
| B/14 CUDA FP32 224² | 1,436 | 15,579 | 2,804 | 32.8 | 34.0 |
| B/14 CUDA BF16 224² | 1,751 | 15,878 | 2,380 | 45.5 | 25.3 |
| B/14 CUDA FP16 448² | 1,832 | 16,082 | 2,396 | 49.1 | 29.5 |
| B/14 CPU FP32 224² | 1,473 | 15,792 | 1,783 | 58.3 | 28.6 |
| L/14 CUDA FP16 224² | 2,388 | 16,688 | 2,926 | 57.1 | 34.1 |

B/14 FP16은 FP32 대비 PyTorch 예약 메모리를 430 MiB 줄였습니다. 이 실행에서 BF16이 더 낮은 평균 지연을 기록했습니다. 단일 반복의 백분위 변동이 있어 정밀도 선택은 필요한 VRAM과 대상 라벨의 품질도 함께 비교해야 합니다. 실제 로컬 LLM과의 동시 부하는 측정하지 않았습니다.

## 변화 게이트와 시간 상태

| CUDA FP16 224² B/14 설정 | 정상 상태 평균 / P95 ms | 32프레임 중 추론 | 활성 라벨 정확도 | 장면 전환 포착 |
| --- | ---: | ---: | ---: | ---: |
| 기본값 | 12.36 / 17.79 | 12 | 26/32 | 2/3 |
| 변화 게이트 끔 | 10.87 / 16.59 | 32 | 26/32 | 2/3 |
| 텍스트 캐시 끔 | 21.24 / 25.19 | 12 | 26/32 | 2/3 |
| inference_mode 대신 no_grad | 17.19 / 30.97 | 12 | 26/32 | 2/3 |

변화 게이트는 이 시퀀스에서 62.5%의 모델 호출을 건너뛰었고 같은 수의 장면 전환을 포착했습니다. 1.6초마다 바뀌는 합성 시퀀스에 2초 쿨다운을 사용해 인접 전환 하나가 억제됐습니다. 기본 프로필의 장면 프레임 정확도는 31/32, 정밀도 2/2, 재현율 2/3입니다. 전체 기대 이벤트는 7건이고 4건을 매칭했습니다. 매칭된 이벤트 지연은 평균 362.2ms, P95 413.4ms입니다. 누락은 매칭 개수에 표시하며 지연 통계에서는 제외합니다.

샘플은 빨간 사각형과 초록 원 이미지 두 장을 번갈아 5 FPS 시간축으로 32프레임 생성합니다. 단순 top-1은 32/32이며 실제 화면·웹캠에 일반화할 수 있는 정확도 수치는 이 데이터에서 얻을 수 없습니다. 이벤트 지연은 정답 시각과 최초 일치 예측의 샘플 시각 차이에 해당 프레임의 실제 처리 시간을 더합니다. 캡처 드라이버와 WebSocket 전송 지연은 이 수치의 범위 밖입니다. 기본 1초 창에서 이벤트를 일대일 매칭합니다.

## Windows 캡처와 대시보드

RTX 3070의 DXGI Desktop Duplication으로 마스킹한 64×64 ROI를 분석하는 통합 테스트에서 캡처 속도를 측정했습니다. 설정은 일반 6 FPS, 유휴 2 FPS였습니다. 2초 집계 창에서 일반 6.0 FPS, 유휴 1.5–2.0 FPS가 관측됐습니다. 이 테스트의 텍스트·이미지 인코더는 결정적 테스트 대역입니다. 실제 B/14로 별도 Chromium 통합 테스트를 실행해 OpenCV 합성 동영상 재생, 모델 설정 표시, 신규 라벨 등록, 미리보기, 유사도·이벤트 WebSocket 표시, 모바일 레이아웃, 캡처 중지를 확인했습니다.

GPU 할당기 한도를 0.01%로 설정해 공식 B/14의 CUDA 로딩 실패를 유도했고, CPU FP32로 다시 로드해 임베딩을 계산하는 것까지 확인했습니다. 실제 가중치와 네이티브 DXGI를 포함한 pytest 13개 및 Chromium 통합 테스트를 통과했습니다.

## ONNX 고정 입력 실험

동일한 B/14 FP32 모델로 이미지·텍스트 전역 임베딩을 별도로 내보냈습니다. ONNX Runtime 1.32.0 CPU와 PyTorch CPU를 동일 텐서, 6개 스레드, 준비 2회 후 15회로 비교했습니다. 전처리, 토큰화, 이미지 패치 출력은 제외했습니다.

| 인코더 | 입력 텐서 | PyTorch P50 / P95 ms | ONNX Runtime P50 / P95 ms | 최대 절대 오차 |
| --- | --- | ---: | ---: | ---: |
| 이미지 | 1×3×224×224 | 165.08 / 199.29 | 187.29 / 314.13 | 1.79×10⁻⁷ |
| 텍스트 | 2×3 토큰과 마스크 | 23.52 / 37.51 | 12.92 / 17.34 | 1.79×10⁻⁷ |

두 그래프 모두 PyTorch 대비 최소 코사인 0.9999997을 넘겼습니다. 텍스트는 라벨 설정 시 사전 계산하고 반복 비용은 이미지가 지배하므로, 측정한 CPU ONNX 경로를 기본 실행 경로에 추가하지 않았습니다. [이미지 결과](results/onnx-image.json) · [텍스트 결과](results/onnx-text.json)

~~~powershell
. .\scripts\runtime.ps1
uv pip install --python $PythonExe -e '.[model,export]'
& $PythonExe .\scripts\probe_onnx.py --tower image --size 224
& $PythonExe .\scripts\probe_onnx.py --tower text
~~~

## TensorRT 고정 입력 이미지 실험

TensorRT 10.16.1.11의 ONNX 파서는 224²의 원본 그래프에 있는 안티앨리어싱 Resize를 거부했습니다. 224² 모델에 필요한 위치 임베딩을 공식 PyTorch 보간 함수로 사전 계산하고 고정 가중치로 저장하자 변환이 가능했습니다. 변환 전 위치 보간을 그대로 실행한 PyTorch 대비 고정 ONNX 그래프의 최대 절대 오차는 1.85×10⁻⁷ 미만이었습니다. [고정 ONNX 결과](results/onnx-static-image.json)

같은 GPU의 동일 전용 CUDA 스트림에서 1×3×224×224 입력 40회를 CUDA 이벤트로 측정했습니다. 입력 전처리, CPU–GPU 전송, 텍스트 분류, 이벤트 엔진, 웹 전송은 이 실험의 범위 밖입니다. 수치와 엔진 빌드 시간의 원본은 [TensorRT 결과](results/tensorrt-image.json)에 있습니다.

| B/14 이미지 GPU 연산 | P50 ms | P95 ms | P99 ms |
| --- | ---: | ---: | ---: |
| TensorRT · FP16 허용 | 2.85 | 6.85 | 7.93 |
| PyTorch · FP16 | 5.69 | 8.78 | 8.87 |

TensorRT 빌드는 26.71초 걸렸습니다. PyTorch FP16과 비교한 임베딩 코사인은 0.999980, 최대 절대 오차는 0.000964였습니다. 서버 기본 백엔드는 PyTorch입니다.

~~~powershell
. .\scripts\runtime.ps1
uv pip install --target .runtime\tensorrt 'tensorrt-cu12==10.16.1.11'
& $PythonExe .\scripts\probe_onnx.py --tower image --size 224 --static-positions
& $PythonExe .\scripts\probe_tensorrt.py
~~~

## 사용자 데이터

다음 형식의 manifest JSON에 실제 로컬 이미지와 시각·라벨을 넣고 --manifest로 전달합니다. 경로는 매니페스트에 상대적입니다. expected_label, scene_changed, expected_events는 평가할 프레임에만 지정할 수 있습니다. 장면 정확도와 정밀도는 모든 프레임에 scene_changed 값을 제공했을 때 계산합니다. scene_changed가 true면 SCENE_CHANGED 정답이 자동 추가됩니다. expected_events에는 나머지 기대 이벤트를 넣습니다. config 파일로 시간 엔진 임계값을 바꿀 수 있습니다.

~~~json
{
  "labels": [{"label": "browser", "prompts": ["a screenshot of a web browser"], "enter": 0.21, "exit": 0.18}],
  "frames": [
    {"image": "a.png", "seconds": 0.0, "expected_label": null, "scene_changed": false},
    {"image": "b.png", "seconds": 0.2, "expected_label": "browser", "scene_changed": true,
     "expected_events": [{"type": "CONTEXT_ENTERED", "label": "browser"}]}
  ]
}
~~~

SO/14, g/14, 실기기 웹캠, Linux, 동시 LLM 부하는 이번 실측 범위에서 제외했습니다. 동적 ONNX 형태, ONNX Runtime GPU, TensorRT 텍스트 그래프 및 TensorRT를 통한 전체 서버 파이프라인은 별도 검증 과제입니다.
