# Linux 설치

Ubuntu 계열 x86_64, Python 3.12, uv를 기준으로 합니다. 이 가이드의 경로는 원하는 데이터 드라이브 아래에서도 그대로 사용할 수 있습니다.

~~~bash
cd /path/to/visual-situation-engine
export UV_CACHE_DIR="$PWD/.runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
export UV_PYTHON_BIN_DIR="$PWD/.runtime/bin"
export HF_HOME="$PWD/.runtime/huggingface"
export TORCH_HOME="$PWD/.runtime/torch"
export HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="$PWD/.runtime/tmp"
mkdir -p "$TMPDIR"
uv python install 3.12 --no-bin
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0
uv pip install --python .venv/bin/python -e '.[model,test]'
.venv/bin/python -m visual_situation
~~~

CPU 환경에서는 PyTorch 인덱스를 https://download.pytorch.org/whl/cpu로 지정합니다. CUDA 환경에는 CUDA 12.8 호환 NVIDIA 드라이버가 필요합니다. PyTorch 배포판의 CUDA 런타임을 사용합니다.

데스크톱 캡처에는 현재 세션의 DISPLAY와 X11 캡처 권한이 필요합니다. Wayland에서는 XWayland가 전체 화면을 제공하지 않을 수 있으며 네이티브 Wayland 포털 캡처는 구현 범위에 포함되지 않습니다. 웹캠은 /dev/video* 접근 권한이 필요합니다. 데스크톱 없는 서버에서는 동영상 입력과 POST /analyze를 사용할 수 있습니다.

~~~bash
.venv/bin/python -m pytest -q
VISION_TEST_MODEL=1 .venv/bin/python -m pytest -q
~~~

두 번째 명령은 기본 B/14 모델이 HF_HOME에 있을 때 실행합니다. 설치·실행 가이드는 Windows 실측과 별도로 제공되며 Linux 실기기 검증은 보류 상태입니다.
