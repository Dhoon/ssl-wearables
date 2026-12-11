# research/

엔씨랩 산학협력 연구 코드: 웨어러블 센서 기반 연속 운동 인식 및 반복 횟수 추정.

## 원칙

- upstream(OxWearables/ssl-wearables)의 원본 파일은 수정하지 않는다. 필요한 기능은 이 폴더에서 import해서 사용한다(예: `hubconf.harnet30`, `sslearning.*`).
- CPU와 GPU에서 모두 동작해야 한다. 장치는 자동으로 선택하고(CUDA가 있으면 사용), CUDA를 강제하지 않는다.
- 데이터, 출력, 가중치 경로는 CLI 인자나 환경변수로 받는다. 코드에 경로를 직접 적지 않는다.
- 로컬 PC에서는 개발과 CPU 동작 검증만 한다. 학습, fine-tuning, 평가는 Brev GPU 인스턴스에서 실행한다.
- 실험 결과는 `runs/<NAME>/`에 저장한다. 이 폴더는 Git에 올리지 않는다(`.gitignore`의 `runs/`). PC로는 log, json, npz처럼 작은 파일만 가져온다.

구조와 의존성 파일은 구현을 시작할 때 추가한다.
