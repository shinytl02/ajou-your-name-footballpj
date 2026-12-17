# C3 --reid-track 속도 재기 (Colab GPU 런타임) — 같은 영상 1500프레임(25fps 1분)을 세 설정으로 돌려 FPS와 추적 통계 비교
#   예전(--no-reid-track)  /  새 기본(--reid-track)  /  새 기본 + --reid-skip-low
#   11/13 1차 측정: 예전 22.8 FPS, --reid-track 21.3, --reid-track --no-reid-swap 21.5
# FPS는 run_pipeline이 찍는 값(모델+후처리, 영상 저장 제외). 설정마다 새 프로세스라 워밍업 조건이 같다.

# ===== 셀 1: 설치 · 경로 =====
import subprocess, os, sys, re, json, time, getpass
subprocess.run('pip -q install ultralytics==8.3.100 "scipy>=1.18" lap', shell=True)
from google.colab import drive
if not os.path.isdir('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
if not os.path.exists('/content/wdp'):
    tok = getpass.getpass('토큰: ')
    subprocess.run(['git', 'clone', '-b', 'c2c3-gate2-fill', f'https://{tok}@github.com/shinytl02/who_dat_player.git', '/content/wdp'])
else:
    subprocess.run('cd /content/wdp && git fetch -q origin c2c3-gate2-fill && git checkout -q c2c3-gate2-fill && git reset -q --hard origin/c2c3-gate2-fill', shell=True)
print(subprocess.run('cd /content/wdp && git log --oneline -1', shell=True, capture_output=True, text=True).stdout)
sys.path[:0] = ['/content/wdp', '/content/wdp/c3']
import numpy as np
import c3_baseline as C
DRV = '/content/real_drive/MyDrive'
PERSON_W = globals().get('PERSON_W') or C.find_file(DRV, 'person_ft.pt')[0]
REID_W = globals().get('REID_W') or C.find_file(DRV, 'reid_r18_v2.pt')[0]
BALL_W = globals().get('BALL_W') or f'{DRV}/rtdetr_v5_finetune/ball_1536_ft_overnight/weights/best.pt'
VIDEO = globals().get('VIDEO') or f'{DRV}/rtdetr_models/c3_baseline/unseen_clips/clip_12m.mp4'
OUT_ROOT = f'{DRV}/rtdetr_models/c3_baseline/speed_reidtrack'
for k, p in (('선수', PERSON_W), ('외형', REID_W), ('공', BALL_W), ('영상', VIDEO)):
    print(f'{k}: {p}  {"OK" if os.path.exists(p) else "★ 없음 ★"}')


# ===== 셀 2: 세 설정으로 돌리기 (설정당 2~3분) =====
START, N_FRAMES = globals().get('START', 0), globals().get('N_FRAMES', 1500)
MAKE_VIDEO = globals().get('MAKE_VIDEO', False)           # True면 overlay.mp4도 저장 (데모용, 느려짐 — FPS 숫자는 영상 저장 제외라 그대로)
WRAP = '''
import sys
sys.path[:0] = ["/content/wdp", "/content/wdp/c3"]
sys.modules["identity"] = None                     # 신원(C5) 끔: 추적 속도만 보려고
import run_pipeline
sys.argv = ["run_pipeline.py"] + {args}
run_pipeline.main()
'''
# 11/13부터 --reid-weights 를 주면 --reid-track 이 기본. 예전 방식은 --no-reid-track
# 11/13 2차 측정: 예전 23.4 FPS(42.7ms), --reid-track 21.9(45.7ms), + skip-low 22.8(43.9ms) → skip-low가 기본이 됨
CONFIGS = [('예전 (--no-reid-track)', 'old', ['--no-reid-track']),
           ('새 기본 (--reid-track + skip-low)', 'reid_track', []),
           ('--reid-embed-low (skip-low 끔)', 'reid_track_embedlow', ['--reid-embed-low'])]


def run_one(tag, extra):
    out = f'{OUT_ROOT}/{tag}'; os.makedirs(out, exist_ok=True)
    args = ['--video', VIDEO, '--out', out, '--person-weights', PERSON_W, '--ball-weights', BALL_W, '--reid-weights', REID_W,
            '--start', str(START), '--max-frames', str(N_FRAMES)] + ([] if MAKE_VIDEO else ['--no-video']) + extra
    open('/content/_wrap.py', 'w').write(WRAP.format(args=repr(args)))
    t0 = time.time()
    r = subprocess.run([sys.executable, '/content/_wrap.py'], capture_output=True, text=True)
    done = [l for l in (r.stdout or '').splitlines() if l.startswith('완료')]
    if r.returncode or not done:
        print(f'★ {tag} 실패 ★\n', (r.stdout or '')[-800:], (r.stderr or '')[-1500:])
        return out, None
    print(f'[{tag}] {done[-1]}  (전체 {time.time() - t0:.0f}초)')
    m = re.search(r'FPS ([\d.]+)', done[-1])
    return out, float(m.group(1)) if m else None


def track_stats(out):
    rows = [json.loads(l) for l in open(f'{out}/frames.jsonl')]
    wide = [r for r in rows if r.get('shot') == 'wide']
    per = [len(r['tracks']) for r in wide]
    life = {}
    for r in wide:
        for t in r['tracks']:
            life[t['track_id']] = life.get(t['track_id'], 0) + 1
    L = np.array(list(life.values())) if life else np.array([0])
    return dict(프레임당_선수=float(np.mean(per)) if per else 0.0, 고유ID수=len(life), 트랙_중앙길이=float(np.median(L)),
                짧은트랙_비율=float(np.mean(L < 10) * 100))


RES = {}
for name, tag, extra in CONFIGS:
    out, fps = run_one(tag, extra)
    if fps is not None:
        RES[name] = dict(FPS=fps, ms=1000 / fps, **track_stats(out))
print(f'\n{"설정":30s} {"FPS":>6s} {"ms/프레임":>9s} {"선수/프레임":>10s} {"고유ID":>7s} {"트랙중앙길이":>11s} {"짧은트랙%":>9s}')
for name, r in RES.items():
    print(f'{name:30s} {r["FPS"]:6.1f} {r["ms"]:9.1f} {r["프레임당_선수"]:10.1f} {r["고유ID수"]:7d} {r["트랙_중앙길이"]:11.0f} {r["짧은트랙_비율"]:9.1f}')
print('\n(처음 보는 경기라 정답이 없음: 고유ID가 적고 트랙이 길수록 번호가 덜 바뀐 것. 정확도는 SoccerNet 평가용 35개 숫자를 씀)')
json.dump(RES, open(f'{OUT_ROOT}/speed.json', 'w'), ensure_ascii=False, indent=1)
