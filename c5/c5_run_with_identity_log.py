"""
run_pipeline.py 를 수정 없이 돌리되, 이름 식별(identity) 결과를 <out>/identity_log.json 으로 따로 남기는 실행기.

왜: run_pipeline.py 는 frames.jsonl 에 identity 를 쓰지 않는다(오버레이 영상에만 그림). 그래서 이름 정확도를 재려면
    identity.identify 가 프레임마다 돌려준 값을 가로채서 저장해야 한다. 공유 파일(run_pipeline.py, identity/)은 고치지 않는다.

쓰는 법: run_pipeline.py 와 같은 인자를 그대로 준다.
    python c5/c5_run_with_identity_log.py --video a.mp4 --person-weights ... --ball-weights ... --out out/ --no-video
저장 형식: {"프레임번호": {"track_id": {"player_name", "identity_status", "vote_count"}}}
"""
import os, sys, json

ROOT = os.environ.get('WHO_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import identity                                   # 민수의 신원 패키지

LOG = {}
_orig = identity.identify


def _record(frame_num, tracks, img, appearance=None):
    out = _orig(frame_num, tracks, img, appearance)
    LOG[str(int(frame_num))] = {str(k): {f: (v or {}).get(f) for f in ('player_name', 'identity_status', 'vote_count', 'source')}
                                for k, v in (out or {}).items()}
    return out


identity.identify = _record                       # run_pipeline.main() 안의 `from identity import identify` 가 이걸 받는다

import run_pipeline

if '--out' not in sys.argv:
    raise SystemExit('--out 이 필요함')
OUT = sys.argv[sys.argv.index('--out') + 1]
try:
    run_pipeline.main()
finally:                                          # 중간에 죽어도 지금까지 기록은 남긴다
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'identity_log.json'), 'w', encoding='utf-8') as f:
        json.dump(LOG, f, ensure_ascii=False)
