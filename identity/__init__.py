"""identity — C5 신원 식별 패키지 (강민수). run_pipeline.py 가 `from identity import identify` 로 자동 연결한다.

필요한 환경변수 (가중치는 저장소에 올리지 않는다)
  WHO_LEGIBILITY   판독 가능성 ResNet34 (.pth)      드라이브 파란학기/c5_runs/legibility_gsr_ft.pth  (축구 학습, 문서 48)
                   예전 하키 가중치 models_koshkina/legibility_resnet34_hockey.pth 를 쓰면 WHO_LEG_TH=0.5
  WHO_PARSEQ_CKPT  PARSeq 하키 체크포인트 (.ckpt)   드라이브 파란학기/models_koshkina/parseq_hockey.ckpt  (구조·하이퍼파라미터)
  WHO_PARSEQ_FT    미세조정 state_dict (.pt)        **권장: 드라이브 파란학기/c5_runs/parseq_snmotclean_ft.pt** (11/17, 아래 측정)
                   SoccerNet PARSeq(WHO_PARSEQ_CKPT=parseq_soccernet.ckpt) 를 출발점으로, GSR 학습 경기 크롭 중 SNGS-116~150 을 뺀
                   97 시퀀스의 판독 가능 크롭 9,848장으로 미세조정 (평가용 35 · TUNE 과 겹치는 시퀀스 0개, 에폭은 TUNE 크롭으로 고름)
                   ⚠ 예전 parseq_gsr_ft.pt 는 SNGS-132~150 으로 학습돼 평가용 29 와 겹친다 → SoccerNet 평가에 쓰지 말 것
  WHO_STRHUB       <jersey-number-pipeline>/str/parseq  (git clone https://github.com/mkoshkina/jersey-number-pipeline)
  WHO_ROSTER       (선택) 문서 01 형식 로스터 JSON. 없으면 '#번호' 로 표시
  WHO_THR          (선택) 확정 문턱, 기본 0.6 (새 검출기·새 추적 기준, 문서 50. 옛 추적이면 1.0)
  WHO_EVERY        (선택) 확정 전 선수를 몇 프레임마다 읽을지, 기본 5 (11/14 변경, 예전 10. 확정된 선수 재확인은 10프레임마다 그대로)
  WHO_EXCLUSIVE    (선택) 같은 팀 라벨에 같은 번호는 화면에 한 명만 확정, 기본 1 (11/14 추가)
  WHO_RECHECK      (선택) 확정된 선수도 계속 읽어 ID 전환 때 확정 취소, 기본 1 (0 이면 예전 규칙)
  WHO_TEAMFLIP     (선택) 확정 때와 반대 팀 라벨이 이어지면 확정 취소, 기본 1 (새 추적에서 재채택, 문서 50. 0 이면 끔)
  WHO_LEG_TH       (선택) 판독 문턱, 기본 0.3 (축구 학습 판독 모델 기준)

  권장값 (SoccerNet 공개 가중치, Koshkina 저장소의 soccer 버전): WHO_THR=0.6 (기본값), WHO_LEG_TH=0.5, 읽는 간격 5 + exclusive (11/14 기본값)
    11/14 평가용 29 (새 C3 추적 위 재생): 읽는 간격 10 49.2% · 90.5% → 간격 5 + exclusive 51.6% · 90.4% (정확도 +2.3 [1.3, 3.5], 정밀도 −0.1) — engine.py 기록 참고
    그래프 이름 채우기(c5/c5_graph.py, 오프라인)는 +0.7 · 정밀도 −2.7 이라 기각, 외형 갤러리도 기각
    SoccerNet EVAL 29 시퀀스(재생): 하키 가중치 38.2% · 81.2% → SoccerNet 가중치 49.1% · 88.2% (thr 0.5), thr 0.6 은 49.2% · 90.5%
    TUNE 14 시퀀스: 하키 24.2% · 86.1% → SoccerNet thr 0.6 42.2% · 86.3% (thr 0.5 대비 정밀도 +3.6%p [2.0, 5.3])
    ⚠ SoccerNet 가중치가 SoccerNet 트래킹 영상으로 학습돼 EVAL/TUNE 과 겹칠 수 있다 (겹침 여부 확인 못 함) → 숫자는 참고용,
      겹침 없는 기준선은 하키 가중치 결과다. 처음 보는 경기에서는 더 낮을 수 있다.
    읽는 간격 5 는 정확도 +2~3%p 이지만 정밀도 −1~4%p 에 읽는 횟수 2배라 채택하지 않음. 판독 문턱 0.3~0.7 은 차이 없음.
    엔진 옵션(inherit, 팀 바뀜 취소, 재확인, team_map)은 지금 기본값이 최선 (바꾸면 같거나 나빠짐)
  뒤늦게 이름 채우기(백필, 지연 허용 표시): 확정된 트랙의 앞 구간에 같은 이름을 채운다 (c5/c5_replay_identity.backfill)
    EVAL 29 (SoccerNet 가중치, thr 0.5): 실시간 49.1% · 88.2% → 1초 54.3% → 3초 59.0% · 86.6% → 10초 66.7% → 오프라인 68.7% · 86.1%
    TUNE 14 (thr 0.6): 42.2% → 3초 50.3% → 10초 57.9% → 오프라인 62.8%
    영상 다시 그리기: c5/c5_render_names.py --video a.mp4 --run-dir out/ --out out/overlay.mp4 --window 75 (0=실시간, all=오프라인)
  값 바꿔 보기: c5/c5_replay_identity.py (저장된 추적 위에서 이름 식별만 다시 돌림)
  PARSeq 미세조정 (11/17, 강민수 셀 46~50 — f45f642 기본값 그대로, 판독 결과를 실제 engine.py 에 넣은 모의실험 · 실제 실행과 100% 일치 확인):
    판독 상한(TUNE): 판독 가능 크롭을 PARSeq 가 완벽히 읽으면 정확도 +18.9%p, 판독 가능성 모델 개선은 +1.6%p → PARSeq 가 병목
    TUNE 크롭 읽기 정확도 63.5 → 75.2% (에폭 8). TUNE 42.0 · 87.5 → 51.3 · 93.8 (정확도 +9.3 [6.9, 11.7], 정밀도 +6.4 [3.4, 9.1])
    평가용 29 (한 번, 팀 채택 규칙): 52.4 · 91.0 → 56.0 [51.8, 60.0] · 94.3 (정확도 +3.6 [1.7, 5.7], 정밀도 +3.3 [2.1, 4.6]) → 채택
      3초 지연(백필 75): 61.6 · 89.9 → 65.7 · 93.7 (+4.0 [2.2, 5.9]) · 선수 단위: 82.3 · 90.2 → 86.9 · 95.0
    새 PARSeq 위에서 규칙 다시(TUNE): thr0.5 · 0.4 · bias1 은 정밀도 −2~3%p, recheck5 변화 없음, 판독 0.3 만 통과(+0.8 · −0.7)
      → 평가용 29 +0.46 [0.09, 0.93] · 정밀도 0.00 으로 기준(+0.5 초과) 미달 → 판독 문턱 0.5 유지
"""
from .engine import identify, configure, reset, Identifier, Roster   # noqa: F401
