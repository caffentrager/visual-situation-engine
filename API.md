# API

기본 주소는 http://127.0.0.1:8765입니다. 브라우저 API 문서는 /docs에서 볼 수 있습니다. API는 단일 엔진을 가진 단일 서버 프로세스로 실행합니다.

| 메서드 | 경로 | 동작 |
| --- | --- | --- |
| GET | /health | 프로세스 응답 및 인증 사용 여부. 모델 로드 여부는 /status 참조 |
| GET | /status | 캡처 활동, 모델 로드, 실행 장치·정밀도, 마지막 캡처 오류 |
| GET | /models | 확인된 TIPSv2 체크포인트와 메타데이터 |
| GET | /context | 마지막 스냅샷. 아직 분석 결과가 없으면 null |
| GET | /events?after=0&limit=100 | after보다 큰 이벤트 ID의 보존분을 오름차순으로 반환 |
| GET | /metrics | 최근 2초 캡처·추론률, 추론 최근/P95, 처리·건너뜀·드롭 카운터, CPU·RAM·GPU |
| GET | /config | 활성 설정 |
| PUT | /config | JSON 전체 설정 교체. 변경 전 캡처 중지 |
| POST | /labels | label, prompts, enter, exit 및 선택적 context로 단일 라벨 저장 |
| POST | /analyze?spatial=false | raw JPEG/PNG/WebP. 최대 12 MiB, 24 MP. 분석 결과 반환 |
| POST | /capture/start | 현재 설정으로 백그라운드 캡처 시작. 202 응답 후 /status 확인 |
| POST | /capture/stop | 중지 신호 전송 및 미리보기 제거. worker_active로 종료 진행 확인 |
| GET | /preview.jpg | 마지막 마스킹 JPEG. 검출기를 켜면 그 프레임의 사람 박스와 점수를 함께 표시 |

영상을 캡처 중이거나 다른 분석과 충돌하는 쓰기 요청은 409를 반환할 수 있습니다. PUT의 디스크 쓰기는 서버가 실행 중인 설정 파일을 대상으로 합니다. 동시에 서로 다른 영상을 추적할 때는 독립 서버를 사용하세요. /analyze의 spatial=true는 패치 격자 형태 [H,W,D]를 덧붙입니다. Python TipsEncoder의 encode_image(..., spatial=True)에서 실제 특징 벡터를 얻을 수 있습니다.

~~~bash
curl -H 'Content-Type: image/png' --data-binary @sample.png \
  'http://127.0.0.1:8765/analyze?spatial=true'
~~~

스냅샷의 similarity와 점수 항목은 score_type이 cosine_similarity이며 범위는 −1~1입니다. 장면의 similarity는 평활화한 값입니다. scores의 similarity는 현재 원시 점수, smoothed_similarity는 이동평균입니다. image_distance는 새 추론의 이전 임베딩과의 거리(1 − cosine)이며 해당 프레임에서 비교가 없으면 null입니다. timestamp는 UTC ISO-8601이고 duration_seconds는 초입니다. objects의 bbox_xyxy는 마스킹 및 ROI 후 분석 프레임 기준의 정규화 좌표입니다. SSDLite의 score_type은 detector_confidence, OpenCV HOG의 score_type은 svm_margin입니다. SSDLite의 검출 기준은 detector.min_confidence로 지정합니다.

~~~json
{
  "timestamp": "2026-12-03T09:00:00+00:00",
  "source": "desktop",
  "score_type": "cosine_similarity",
  "scene": {"label": "coding", "similarity": 0.27, "duration_seconds": 4.2},
  "events": [{"id": 14, "type": "CONTEXT_ENTERED", "label": "coding",
    "timestamp": "2026-12-03T09:00:00+00:00", "source": "desktop"}],
  "scene_changed": false,
  "context": "The screen appears to show a source code editor."
}
~~~

위 예제는 주요 필드만 담은 예시이며 수치는 실측이 아닙니다.

## WebSocket

| 경로 | 프레임 |
| --- | --- |
| /ws/events?after=0 | 이벤트 한 건마다 JSON 객체. 재연결할 때 마지막 ID를 after로 전달 |
| /ws/context | 현재 최신 컨텍스트 또는 null. 수신이 느리면 중간 스냅샷 생략 가능 |
| /ws/metrics | 약 1초마다 JSON 지표 |

VISION_API_TOKEN을 설정하면 보호된 REST 요청에 Authorization: Bearer TOKEN을 보냅니다. WebSocket에서는 연결 직후 5초 안에 첫 프레임으로 {"token":"TOKEN"}을 보냅니다. 브라우저 대시보드는 입력한 토큰을 탭 메모리에 둡니다. /, /health 및 정적 대시보드 자산은 공개 읽기입니다. 브라우저 Origin이 요청 Host와 다르면 요청을 거부합니다.

외부 바인딩에는 --allow-remote, --host 0.0.0.0 및 24자 이상의 VISION_API_TOKEN이 필요합니다. 원격으로 화면 또는 토큰을 전달할 경우 HTTPS/WSS를 구동하는 리버스 프록시나 신뢰할 수 있는 보안 터널을 사용합니다. 토큰 보유자는 캡처를 시작하고 설정을 변경할 수 있습니다.
