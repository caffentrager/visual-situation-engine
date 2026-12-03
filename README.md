# Visual Situation Engine

TIPSv2로 화면, 웹캠, 영상 파일, 외부 입력을 로컬 분석하는 독립 실행형 서비스입니다. 외부 에이전트는 REST와 WebSocket으로 구조화된 상황, 이벤트, 성능 지표를 구독할 수 있습니다. 기본 모델은 Google TIPSv2-B/14입니다.

## Windows

Python 가상 환경, CUDA 의존성, 모델 캐시, 임시 파일을 E 드라이브의 프로젝트 안에 둡니다. 설치에는 PATH에서 실행할 수 있는 uv와 NVIDIA CUDA 12.8 호환 드라이버가 필요합니다.

~~~powershell
Set-Location E:\llama\visual-situation-engine
.\scripts\install.ps1
.\scripts\run.ps1
~~~

브라우저에서 [로컬 대시보드](http://127.0.0.1:8765)를 열고 **캡처 시작**을 누릅니다. 첫 분석에서 공식 가중치를 내려받으므로 이후 실행보다 오래 걸릴 수 있습니다. 가중치를 받은 후 고급 설정에서 model.offline을 true로 바꾸면 캐시에서만 로드합니다. CPU 전용 설치에는 .\scripts\install.ps1 -Device cpu를 사용합니다.

대시보드에서 감지 프롬프트와 진입·이탈 임계값을 정할 수 있습니다. 사용 환경에 맞는 이미지로 유사도를 관찰하고 임계값을 조정하세요. 기본 프롬프트와 임계값은 시작 설정입니다. 동영상 재생이나 타이핑 동작 자체는 화면에 보이는 단서로만 추론합니다.

설정은 기본적으로 config.local.json에 저장됩니다. 예제를 복제하려면 다음 명령을 사용합니다.

~~~powershell
Copy-Item config.example.json config.local.json
.\scripts\run.ps1 --config config.local.json
~~~

기본은 단일 모니터 전체입니다. 모니터를 선택하거나 -1로 가상 데스크톱 전체를 캡처할 수 있습니다. Windows 개별 모니터의 auto 백엔드는 DXGI 초기화를 먼저 시도합니다. 웹캠은 카메라 인덱스를, 동영상은 로컬 파일 경로를 지정합니다. 고급 설정의 capture.roi와 privacy.masks는 리사이즈 전 원본 픽셀 좌표이며, ROI는 입력 경계 안에 있어야 합니다.

영상 위에 사람 위치를 표시하려면 **모델과 캡처 → 사람 박스 → SSDLite**를 선택합니다. 검출된 사람마다 미리보기 이미지에 테두리와 검출 점수가 표시됩니다. 처음 켜면 Torchvision의 약 13.4MB 가중치를 로컬 캐시에 받습니다. 미리보기를 끄면 API에서 좌표와 이벤트를 계속 받을 수 있습니다. [Torchvision SSDLite 문서](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)

## 연결 및 검증

~~~powershell
$img = 'E:\path\to\sample.png'
.\.venv\Scripts\python.exe .\clients\events.py --image $img
.\.venv\Scripts\python.exe .\clients\events.py
.\scripts\test.ps1 -Model
~~~

JavaScript 예제는 [clients/events.mjs](clients/events.mjs)에 있습니다. Node.js 22 이상에서 불러올 수 있습니다. Windows 설치 파일과 실행 파일은 프로젝트 상대 경로를 사용합니다. Linux는 [설치 가이드](LINUX.md)를 참고하세요.
Windows DXGI까지 확인하려면 테스트 실행에 -Desktop을 추가합니다. 테스트는 마스킹된 64×64 영역으로 캡처 및 적응형 FPS를 검증합니다.

- [API](API.md) · 엔드포인트, 인증 및 데이터 형식
- [아키텍처](ARCHITECTURE.md) · 구성 요소, 이벤트와 단계별 완료 조건
- [모델 조사](RESEARCH.md) · 공개 가중치, 지원 기능, 정밀도 및 변환
- [벤치마크](BENCHMARK.md) · 측정 방법, 실측값, 한계
- [라이선스 및 의존성](THIRD_PARTY.md)

## 개인정보

캡처는 사용자 요청으로 시작되며 대시보드가 활동 상태를 표시합니다. 영상은 디스크에 저장하지 않습니다. 캡처 미리보기와 추론, 선택적으로 활성화한 VLM 콜백 앞에서 픽셀 마스크를 적용합니다. 기본 서버는 127.0.0.1에서만 수신하며, 외부 바인딩을 켜면 토큰을 요구합니다. 외부 VLM 확장은 실행 인자로 명시적으로 지정할 때만 동작합니다. 영상 전송 여부와 대상은 해당 콜백의 구현으로 결정됩니다.

이 프로젝트는 MIT 라이선스입니다. TIPSv2 모델은 별도 라이선스의 적용을 받습니다.
