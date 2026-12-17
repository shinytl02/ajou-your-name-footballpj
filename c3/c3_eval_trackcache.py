# C3 추적 개선 실험 (검출 캐시 → CPU로 설정 바꿔 가며) — Colab
# 순서: 셀 1(설치·경로) → 셀 2(캐시 만들기, GPU 약 35분, 한 번만) → 셀 3(평가 준비 + 재현 확인) → 셀 4(TUNE에서 단계별 선택) → 셀 5(EVAL 결과표)
# 런타임이 끊기면: 셀 1 → (셀 2는 이미 만든 시퀀스를 건너뜀) → 셀 3 → ... 다시. 캐시는 Drive에 저장됨.
# 규칙: 값은 TUNE 14개(SNMOT-187~200)에서만 고른다. 바꿀 때마다 HOTA가 0.1 넘게 올라야 채택. EVAL 35개(116~150)는 셀 5에서 한 번.

# ===== 셀 1: 설치 · 경로 (런타임 새로 켜면 항상 먼저) =====
import subprocess
subprocess.run('pip -q install ultralytics==8.3.100 "scipy>=1.18" && pip -q install --no-deps git+https://github.com/JonathonLuiten/TrackEval.git', shell=True)
try:                                                # Colab numpy가 새 버전이라 옛 scipy는 import에서 죽음 (11/9 노트북에서도 겪음)
    import scipy.spatial, scipy.optimize
except Exception as e:
    raise SystemExit(f'scipy를 못 불러옴({e}). 메뉴 [런타임 → 세션 다시 시작] 후 셀 1부터 다시 실행하세요.')
import os, sys, re, glob, json, zipfile, time, io, contextlib, shutil
import numpy as np
for _n, _t in (('float', float), ('int', int), ('bool', bool)):
    if not hasattr(np, _n): setattr(np, _n, _t)
from google.colab import drive
if not os.path.isdir('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
REPO = '/content/wdp'
for d in ('c3', 'c2'):
    if f'{REPO}/{d}' not in sys.path: sys.path.insert(0, f'{REPO}/{d}')
import importlib, c3_baseline as C, c3_trackcache as TC, c3_relink, c3_reid
for m in (C, TC, c3_relink, c3_reid): importlib.reload(m)

DRV = '/content/real_drive/MyDrive'
D = f'{DRV}/rtdetr_models/c3_baseline'
PERSON_W = globals().get('PERSON_W') or C.find_file(DRV, 'person_ft.pt')[0]       # 11/9 설정 탐색과 같은 가중치
REID_W = globals().get('REID_W') or C.find_file(DRV, 'reid_r18_v2.pt')[0]
TEST_ZIP = globals().get('TEST_ZIP') or C.find_file(DRV, 'test.zip')[0]
CACHE = f'{D}/det_cache_c01'                       # Drive에 저장 (런타임 끊겨도 남음)
TUNE = [f'SNMOT-{n}' for n in range(187, 201)]
EVAL = [f'SNMOT-{n}' for n in range(116, 151)]
print(PERSON_W, REID_W, TEST_ZIP, CACHE, sep='\n')


# ===== 셀 2: 캐시 만들기 (GPU 런타임, 49개 약 35분. 이미 있는 시퀀스는 건너뜀) =====
import torch
print('GPU:', torch.cuda.is_available())
TC.build_cache(TEST_ZIP, TUNE + EVAL, PERSON_W, REID_W, CACHE, conf=0.1, imgsz=1280, batch=8)


# ===== 셀 3: 평가 준비 + 11/9 숫자 재현 확인 (CPU로 충분) =====
LOCAL = '/content/det_cache'
os.makedirs(LOCAL, exist_ok=True)
for s in TUNE + EVAL:
    if not os.path.exists(f'{LOCAL}/{s}.npz'):
        shutil.copy(f'{CACHE}/{s}.npz', f'{LOCAL}/{s}.npz')
if not glob.glob('/content/sn_gt/**/SNMOT-116', recursive=True) or not glob.glob('/content/sn_gt/**/SNMOT-200', recursive=True):
    with zipfile.ZipFile(TEST_ZIP) as z:
        z.extractall('/content/sn_gt', members=[n for n in z.namelist() if '/img1/' not in n])
SD = {os.path.basename(d): d for d in glob.glob('/content/sn_gt/**/SNMOT-*', recursive=True) if os.path.isdir(d)}
GT_ROOT = '/content/tc_gt'
SEQ_LEN = C.build_eval_gt([SD[s] for s in TUNE + EVAL], GT_ROOT)
WORK = '/content/tc_work'
RES_PATH = f'{D}/results_trackcache.json'
RES = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}


def _key(split, tk, pk):
    return split + '|' + json.dumps(tk, sort_keys=True) + '|' + json.dumps(pk, sort_keys=True)


def run(split, tk, pk, stages=('fin',)):
    """tk: TC.track 설정, pk: TC.post 설정. 결과 {stage: {HOTA,...}} (같은 설정은 다시 안 돌림)"""
    seqs = TUNE if split == 'TUNE' else EVAL
    key = _key(split, tk, pk)
    if key in RES and all(s in RES[key] for s in stages):
        return RES[key]
    name = f'{split}_{len(RES):03d}'
    t0 = time.time()
    for s in seqs:
        cache = TC.SeqCache(f'{LOCAL}/{s}.npz')
        raw = TC.track(cache, **tk); rl, fin = TC.post(raw, cache, **pk)
        for st, rows in (('raw', raw), ('rl', rl), ('fin', fin)):
            if st in stages:
                TC.write_mot(f'{WORK}/{name}_{st}/data/{s}.txt', rows)
    out = dict(RES.get(key, {}))
    with contextlib.redirect_stdout(io.StringIO()):
        for st in stages:
            out[st] = C.evaluate_hota({s: SEQ_LEN[s] for s in seqs}, GT_ROOT, WORK, f'{name}_{st}')
    out['sec'] = time.time() - t0
    RES[key] = out; json.dump(RES, open(RES_PATH, 'w'), indent=1)
    return out


def line(label, r, base=None):
    d = '' if base is None else f'  (HOTA {r["HOTA"] - base["HOTA"]:+.2f}, AssA {r["AssA"] - base["AssA"]:+.2f}, IDF1 {r["IDF1"] - base["IDF1"]:+.2f})'
    print(f'{label:44s} HOTA {r["HOTA"]:6.2f}  DetA {r["DetA"]:6.2f}  AssA {r["AssA"]:6.2f}  IDF1 {r["IDF1"]:6.2f}  IDSW {r["IDSW"]:5d}{d}')


BASE_T = dict(conf_in=0.25)                        # 11/9 설정(0.7/0.7) 그대로: 검출 conf 0.25 이상만, 외형 매칭 없음
BASE_P = {}
print('[재현 확인: TUNE 14개, 이 코드 vs 11/9 노트북(model.track)]')
r = run('TUNE', BASE_T, BASE_P, stages=('raw', 'rl', 'fin'))
old = json.load(open(f'{D}/sweep_botsort/results_tune14.json')).get('newtr70_m70', {})
for st, lab in (('raw', 'BoT-SORT만'), ('rl', '+재연결'), ('fin', '+외형 되돌리기(최종)')):
    line(f'이 코드  {lab}', r[st])
    if st in old: line(f'11/9 기록 {lab}', old[st])
print(f'(걸린 시간 {r["sec"]:.0f}초. 두 줄이 HOTA 1 이내면 재현 OK. 차이가 크면 결과를 붙여서 물어보기)')


# ===== 셀 4: TUNE 14개에서 단계별 선택 (각 단계에서 HOTA가 0.1 넘게 오른 것만 채택, 20~30분) =====
STAGES = [
    ('L 낮은 conf 검출로 기존 트랙 잇기', 't', [dict(conf_in=0.1), dict(conf_in=0.1, track_high_thresh=0.4), dict(conf_in=0.1, track_high_thresh=0.5)]),
    ('R 학습한 외형으로 매칭', 't', [dict(with_reid=True, appearance_thresh=a, proximity_thresh=p) for a in (0.15, 0.25, 0.35) for p in (0.5, 0.7)]),
    ('B 잃어버린 트랙 기억 길이', 't', [dict(track_buffer=b) for b in (60, 90)]),
    ('G 재연결에 외형 조건', 'p', [dict(app_tau=t) for t in (0.2, 0.4, 0.6)]),
]
cur_t, cur_p = dict(BASE_T), dict(BASE_P)
best = run('TUNE', cur_t, cur_p)['fin']
print('[TUNE 14개, 최종 단계 기준]'); line('기준', best)
CHOSEN = []
for title, where, opts in STAGES:
    print(f'\n-- {title}')
    cands = []
    for o in opts:
        tk = {**cur_t, **o} if where == 't' else cur_t
        pk = {**cur_p, **o} if where == 'p' else cur_p
        r = run('TUNE', tk, pk)['fin']; line('   ' + json.dumps(o), r, best); cands.append((r['HOTA'], o, tk, pk, r))
    h, o, tk, pk, r = max(cands, key=lambda c: c[0])
    if h > best['HOTA'] + 0.1:
        cur_t, cur_p, best = tk, pk, r; CHOSEN.append((title, o)); print(f'   → 채택 {o}')
    else:
        print('   → 채택 안 함 (0.1 넘게 오른 것 없음)')
print('\n최종 선택:', CHOSEN, '\n track:', cur_t, '\n post:', cur_p)


# ===== 셀 5: EVAL 35개 결과표 (셀 4에서 고른 것을 누적으로 하나씩 더함, 한 번만) =====
print('[EVAL 35개] ← 이 숫자를 보고 설정을 다시 바꾸면 안 됨')
old35 = json.load(open(f'{D}/sweep_botsort_eval35/results_eval35.json')).get('newtr70_m70', {})
if 'fin' in old35: line('11/9 기록 (최종)', old35['fin'])
tk, pk = dict(BASE_T), dict(BASE_P)
b = run('EVAL', tk, pk, stages=('raw', 'rl', 'fin'))
line('기준 (이 코드, 최종)', b['fin'])
for title, o in CHOSEN:
    if any(k in o for k in ('app_tau',)): pk = {**pk, **o}
    else: tk = {**tk, **o}
    r = run('EVAL', tk, pk, stages=('raw', 'rl', 'fin'))
    line('+ ' + title, r['fin'], b['fin'])
if CHOSEN:
    print('\n[단계별: 최종 설정]')
    for st, lab in (('raw', 'BoT-SORT만'), ('rl', '+재연결'), ('fin', '+외형 되돌리기')):
        line(f'기준 {lab}', b[st]); line(f'새 설정 {lab}', r[st], b[st])


# ===== 셀 6: 2차 조정 — TUNE 14개에서 1차 선택 주변을 촘촘히 + 예전 값 다시 고르기 (약 15~20분) =====
# 1차 선택(11/11): track = 외형 매칭(appearance 0.25, proximity 0.7), post = 재연결 외형 조건 app_tau 0.2
# 규칙은 같음: 각 단계에서 HOTA가 0.1 넘게 오른 것만 채택. 단, '외형 되돌리기 끄기'는 속도 이득이 있으므로 0.1 넘게 떨어지지 않으면 채택.
POST_KEYS = {'app_tau', 'app_alpha', 'relink_kw', 'swap_kw', 'swap'}
R1_T = dict(conf_in=0.25, with_reid=True, appearance_thresh=0.25, proximity_thresh=0.7)
R1_P = dict(app_tau=0.2)
cur_t, cur_p = dict(R1_T), dict(R1_P)
best = run('TUNE', cur_t, cur_p)['fin']
print('[2차 조정, TUNE 14개, 최종 단계 기준]'); line('1차 선택', best)
STAGES2 = [
    ('R 외형 매칭 촘촘히', [dict(appearance_thresh=a, proximity_thresh=p) for a in (0.2, 0.25, 0.3) for p in (0.6, 0.7, 0.8) if (a, p) != (0.25, 0.7)], False),
    ('G 재연결 외형 조건 촘촘히', [dict(app_tau=t) for t in (0.1, 0.15, 0.25, 0.3)], False),
    ('L 낮은 conf로 잇기 (새 설정 위에서)', [dict(conf_in=0.1, track_high_thresh=h) for h in (0.4, 0.5, 0.6)], False),
    ('재연결 값 다시 고르기 (T, a)', [dict(relink_kw=dict(T=T, a=a)) for T, a in ((60, 1.0), (120, 1.0), (90, 0.75), (90, 1.5))], False),
    ('외형 되돌리기 margin / 끄기', [dict(swap_kw=dict(margin=m)) for m in (0.15, 0.35)] + [dict(swap=False)], True),
]
CHOSEN2 = []
for title, opts, speed in STAGES2:
    print(f'\n-- {title}')
    cands = []
    for o in opts:
        po = {k: v for k, v in o.items() if k in POST_KEYS}; to = {k: v for k, v in o.items() if k not in POST_KEYS}
        tk, pk = {**cur_t, **to}, {**cur_p, **po}
        r = run('TUNE', tk, pk)['fin']; line('   ' + json.dumps(o), r, best); cands.append((r['HOTA'], o, tk, pk, r))
    h, o, tk, pk, r = max(cands, key=lambda c: c[0])
    off = [c for c in cands if c[1] == dict(swap=False)]
    if h > best['HOTA'] + 0.1:
        cur_t, cur_p, best = tk, pk, r; CHOSEN2.append((title, o)); print(f'   → 채택 {o}')
    elif speed and off and off[0][0] >= best['HOTA'] - 0.1:
        _, o, tk, pk, r = off[0]; cur_t, cur_p, best = tk, pk, r; CHOSEN2.append((title, o))
        print(f'   → 채택 {o} (0.1 넘게 떨어지지 않아서. 외형 되돌리기를 빼면 그만큼 빨라짐)')
    else:
        print('   → 채택 안 함')
print('\n2차 선택:', CHOSEN2, '\n track:', cur_t, '\n post:', cur_p)
R2_T, R2_P = dict(cur_t), dict(cur_p)


# ===== 셀 7: EVAL 35개 2차 확인 (셀 6에서 고른 설정으로 한 번. 보고서에는 '2차 조정'이라고 적기) =====
print('[EVAL 35개, 2차] ← 이 숫자를 보고 설정을 다시 바꾸면 안 됨')
b = run('EVAL', BASE_T, BASE_P, stages=('raw', 'rl', 'fin'))
r1 = run('EVAL', R1_T, R1_P, stages=('raw', 'rl', 'fin'))
r2 = run('EVAL', R2_T, R2_P, stages=('raw', 'rl', 'fin'))
line('기준 (11/9 설정, 이 코드)', b['fin'])
line('1차 (외형 매칭 + 재연결 외형 조건)', r1['fin'], b['fin'])
line('2차 ' + json.dumps([o for _, o in CHOSEN2]), r2['fin'], b['fin'])
print('\n[2차 설정 단계별]')
for st, lab in (('raw', 'BoT-SORT만'), ('rl', '+재연결'), ('fin', '최종')):
    line(f'기준 {lab}', b[st]); line(f'2차 {lab}', r2[st], b[st])
if R2_P.get('swap', True):
    off = run('EVAL', R2_T, {**R2_P, 'swap': False})
    line('참고: 2차에서 외형 되돌리기만 끔 (속도용)', off['fin'], b['fin'])


# ===== 셀 8: 낮은 conf 검출 외형 생략(--reid-skip-low)이 정확도를 깎는지 (셀 1·3 다음, 약 5분) =====
# 속도용 변경이라 '외형 되돌리기 끄기'와 같은 규칙: TUNE에서 0.1 넘게 안 떨어지면 써도 됨. EVAL은 참고로 같이 출력.
R2_T = globals().get('R2_T') or dict(conf_in=0.1, with_reid=True, appearance_thresh=0.25, proximity_thresh=0.8, track_high_thresh=0.6)
R2_P = globals().get('R2_P') or dict(app_tau=0.25, relink_kw=dict(T=120, a=1.0))
SK_T, SK_P = {**R2_T, 'embed_low': False}, {**R2_P, 'emb_min_conf': R2_T['track_high_thresh']}
out = {}
for split in ('TUNE', 'EVAL'):
    a = run(split, R2_T, R2_P)['fin']; b = run(split, SK_T, SK_P)['fin']; out[split] = (a, b)
    line(f'{split} 2차 설정 (지금 --reid-track)', a); line(f'{split} + 낮은 conf 외형 생략', b, a)
d = out['TUNE'][1]['HOTA'] - out['TUNE'][0]['HOTA']
print('\n→', '써도 됨 (TUNE에서 0.1 넘게 안 떨어짐)' if d >= -0.1 else f'쓰지 않음 (TUNE HOTA {d:+.2f})')


# ===== 셀 9: C2 궤적 방식을 C3 재연결에 — 새 트랙을 L프레임 지켜본 뒤 한꺼번에 짝짓기 (셀 1·3 다음, TUNE 약 10분 + EVAL) =====
# 비교 기준 = 지금 기본(--reid-track + skip-low): 외형 매칭 + 낮은 conf 2차 매칭 + Relinker(T 120, 외형 조건 0.25) + 외형 되돌리기
# 궤적 재연결: c3_trackcache.window_relink. L = 새 트랙을 지켜보는 프레임 수 (화면 표시가 그만큼 늦어짐, 0 이면 지연 없음)
import importlib; importlib.reload(TC)
NOW_T = dict(conf_in=0.1, with_reid=True, appearance_thresh=0.25, proximity_thresh=0.8, track_high_thresh=0.6, embed_low=False)
NOW_P = dict(app_tau=0.25, relink_kw=dict(T=120, a=1.0), emb_min_conf=0.6)
base = run('TUNE', NOW_T, NOW_P)['fin']
print('[TUNE 14, 최종 단계]'); line('지금 기본 (Relinker)', base)
WGRID = [dict(L=l, T=120, tau=t, app_w=w) for l in (0, 10, 25) for t in (0.25, 0.4) for w in (0.5, 1.0)]
resW = []
for wcfg in WGRID:
    r = run('TUNE', NOW_T, dict(emb_min_conf=0.6, window=wcfg))['fin']
    line('  궤적 ' + json.dumps(wcfg), r, base); resW.append((r['HOTA'], wcfg))
h, WPICK = max(resW, key=lambda x: x[0])
if h > base['HOTA'] + 0.1:
    print(f'\n→ 채택 후보 {WPICK} (TUNE HOTA {h:.2f}, 지금 {base["HOTA"]:.2f})')
    print('\n[EVAL 35 — 한 번만]')
    b = run('EVAL', NOW_T, NOW_P, stages=('raw', 'rl', 'fin')); w = run('EVAL', NOW_T, dict(emb_min_conf=0.6, window=WPICK), stages=('raw', 'rl', 'fin'))
    line('지금 기본 (Relinker)', b['fin']); line('궤적 재연결 ' + json.dumps(WPICK), w['fin'], b['fin'])
    line('  (참고) 재연결까지만: 지금', b['rl']); line('  (참고) 재연결까지만: 궤적', w['rl'], b['rl'])
else:
    print('\n→ TUNE 에서 0.1 넘게 오른 설정이 없음 — EVAL 은 돌리지 않음')


# ===== 셀 10: 시퀀스 추적기 (윈도우 최소비용흐름, c3_seqtrack) vs 지금 BoT-SORT — TUNE 에서 고르고 EVAL 한 번 (셀 1·3 다음, TUNE 약 30분) =====
# 교수님 피드백(11/9) "C3 도 시퀀스 방식으로". BoT-SORT 자리에 시퀀스 추적기를 넣고, 뒤에 (a) 재연결 + 외형 되돌리기 (지금과 같음),
# (b) 외형 되돌리기만 을 붙여 본다. 결과는 Drive results_seqtrack.json 에 저장 (끊겨도 끝난 설정은 건너뜀)
# ※ v1 기록용 (11/15 결과: 8개 설정 모두 최종 HOTA 48.2~53.4 < 지금 67.70). v1 값(beta 0.1, c_birth 2.0)을 고정해서 돌린다. 고친 v2 는 셀 11
import importlib, c3_seqtrack as SQ
importlib.reload(SQ); importlib.reload(TC)
subprocess.run('pip -q install ortools', shell=True)
NOW_T = dict(conf_in=0.1, with_reid=True, appearance_thresh=0.25, proximity_thresh=0.8, track_high_thresh=0.6, embed_low=False)
NOW_P = dict(app_tau=0.25, relink_kw=dict(T=120, a=1.0), emb_min_conf=0.6)
SWAP_ONLY = dict(relink_kw=dict(T=0), emb_min_conf=0.6)          # T=0 → 재연결 안 함, 외형 되돌리기만
SQ_PATH = f'{D}/results_seqtrack.json'
SQ_V1 = dict(beta=0.1, c_birth=2.0, w_app=0.5)                  # v1 기본값 (v2 에서 바뀜)
SQRES = json.load(open(SQ_PATH)) if os.path.exists(SQ_PATH) else {}


def run_seq(split, scfg):
    seqs = TUNE if split == 'TUNE' else EVAL
    key = split + '|' + json.dumps(scfg, sort_keys=True)
    if key in SQRES:
        return SQRES[key]
    name = f'SQ{split}_{len(SQRES):03d}'; t0 = time.time()
    for s in seqs:
        cache = TC.SeqCache(f'{LOCAL}/{s}.npz')
        raw = SQ.track_seq(cache, **{**SQ_V1, **scfg})
        _, fin = TC.post(raw, cache, **NOW_P); _, so = TC.post(raw, cache, **SWAP_ONLY)
        for st, rows in (('raw', raw), ('fin', fin), ('swap', so)):
            TC.write_mot(f'{WORK}/{name}_{st}/data/{s}.txt', rows)
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for st in ('raw', 'fin', 'swap'):
            out[st] = C.evaluate_hota({s: SEQ_LEN[s] for s in seqs}, GT_ROOT, WORK, f'{name}_{st}')
    out['sec'] = time.time() - t0
    SQRES[key] = out; json.dump(SQRES, open(SQ_PATH, 'w'), indent=1)
    return out


b = run('TUNE', NOW_T, NOW_P, stages=('raw', 'rl', 'fin'))
print('[TUNE 14]'); line('지금 BoT-SORT 추적만', b['raw']); line('지금 BoT-SORT 최종', b['fin'])
SGRID = [dict(N=n, lam_gap=lg, w_app=wa) for n in (5, 10) for lg in (0.02, 0.1) for wa in (0.5, 1.0)]
cand = []
for scfg in SGRID:
    r = run_seq('TUNE', scfg)
    print(f'-- 시퀀스 {json.dumps(scfg)}  ({r["sec"] / 60:.1f}분)')
    line('   추적만', r['raw'], b['raw']); line('   + 재연결 + 되돌리기', r['fin'], b['fin']); line('   + 되돌리기만', r['swap'], b['fin'])
    cand += [(r['fin']['HOTA'], scfg, 'fin'), (r['swap']['HOTA'], scfg, 'swap')]
h, SPICK, SPOST = max(cand, key=lambda x: x[0])
print(f'\n최고: {SPICK} + {"재연결+되돌리기" if SPOST == "fin" else "되돌리기만"} → TUNE HOTA {h:.2f} (지금 {b["fin"]["HOTA"]:.2f})')
if h > b['fin']['HOTA'] + 0.1:
    print('\n[EVAL 35 — 한 번만]')
    be = run('EVAL', NOW_T, NOW_P, stages=('raw', 'rl', 'fin')); se = run_seq('EVAL', SPICK)
    line('지금 BoT-SORT 최종', be['fin']); line('시퀀스 추적기 최종', se[SPOST], be['fin']); line('(참고) 추적만: BoT-SORT', be['raw']); line('(참고) 추적만: 시퀀스', se['raw'], be['raw'])
else:
    print('→ TUNE 에서 0.1 넘게 오른 설정이 없음 — EVAL 은 돌리지 않음 (추적만 단계 비교는 위 표 참고)')


# ===== 셀 11: 시퀀스 추적기 v2 + 궤적 다듬기 — BoT-SORT 와 공정 비교, TUNE 에서 고르고 EVAL 한 번 (셀 1·3 다음, TUNE 약 15분) =====
# v1 이 망가진 이유 (셀 10, 가짜 데이터로 재현): 약한 검출(conf 0.1~0.3, 같은 선수의 중복 박스)에도 점수를 줘서 같은 선수에 '유령 트랙'이
#   하나 더 생기고, 두 트랙이 프레임마다 진짜 박스를 번갈아 가져감 → IDSW 2300~3500. 새 트랙 비용(2.0)도 싸서 유령이 쉽게 생김
# v2 (c3_seqtrack 새 기본값): beta 0.3 (약한 검출은 이어 주기만, 점수 거의 0), 새 트랙 비용 5.0 (검출 2개 이상 이어져야 새 트랙), 외형 1.0
# 궤적 다듬기 SQ.smooth_tracks(k): 프레임 f 박스를 앞뒤 k프레임 같은 트랙 박스로 직선 맞춤 (화면 k프레임 지연, C2 궤적처럼 앞뒤를 같이 봄).
#   어느 추적기 결과에나 붙으므로 BoT-SORT 에도 붙여서 비교 → '추적기 차이'와 '다듬기 효과'를 나눠 볼 수 있다
#   src det: 검출 원래 박스로 맞춤 / row: 추적기가 낸 박스로 맞춤 (BoT-SORT 는 칼만 필터 박스, 시퀀스는 검출 박스라 같음)
# 결과 (11/15): TUNE 최고 = BoT-SORT + 다듬기 k3 det 68.50 (+0.81). 시퀀스 v2 는 N5 + k3 63.18 이 최고 (−4.51)
#   EVAL 35: 지금 67.84 → BoT-SORT + 다듬기 k3 68.46 (+0.62, IDSW 1009 → 863) / 시퀀스 N5 + k3 65.99 (−1.85) → 시퀀스 추적기 기각, 다듬기는 쓸 만함
import importlib, c3_seqtrack as SQ
importlib.reload(TC); importlib.reload(SQ)
subprocess.run('pip -q install ortools', shell=True)
NOW_T = dict(conf_in=0.1, with_reid=True, appearance_thresh=0.25, proximity_thresh=0.8, track_high_thresh=0.6, embed_low=False)
NOW_P = dict(app_tau=0.25, relink_kw=dict(T=120, a=1.0), emb_min_conf=0.6)
V2_PATH = f'{D}/results_seqtrack_v2.json'
V2 = json.load(open(V2_PATH)) if os.path.exists(V2_PATH) else {}
TRK = {'BoT-SORT': None, '시퀀스 N5': dict(N=5), '시퀀스 N10': dict(N=10)}
SM_BOT = [None] + [dict(k=k, src=src) for k in (1, 2, 3) for src in ('det', 'row')]
SM_SEQ = [None] + [dict(k=k, src='det') for k in (1, 2, 3)]


def smtag(sm):
    return '-' if sm is None else f'k{sm["k"]}{sm["src"]}'


def run_v2(split, trk, sms, raw_too=False):
    """trk 로 추적 → 재연결 + 되돌리기 → 다듬기(sms 각각). 결과 V2[split|trk|단계] (끝난 것은 건너뜀)"""
    seqs = TUNE if split == 'TUNE' else EVAL
    want = {f'{split}|{trk}|fin|{smtag(sm)}': sm for sm in sms}
    if raw_too:
        want[f'{split}|{trk}|raw|-'] = 'raw'
    if all(k in V2 for k in want):
        return
    t0 = time.time(); name = f'V2{split}_{len(V2):03d}'
    for s in seqs:
        cache = TC.SeqCache(f'{LOCAL}/{s}.npz')
        raw = TC.track(cache, **NOW_T) if TRK[trk] is None else SQ.track_seq(cache, **TRK[trk])
        fin = TC.post(raw, cache, **NOW_P)[1]
        for k, sm in want.items():
            rows = raw if sm == 'raw' else (fin if sm is None else SQ.smooth_tracks(fin, cache, **sm))
            TC.write_mot(f'{WORK}/{name}_{list(want).index(k)}/data/{s}.txt', rows)
    with contextlib.redirect_stdout(io.StringIO()):
        for i, k in enumerate(want):
            V2[k] = C.evaluate_hota({s: SEQ_LEN[s] for s in seqs}, GT_ROOT, WORK, f'{name}_{i}')
    print(f'  ({split} {trk} {(time.time() - t0) / 60:.1f}분)')
    json.dump(V2, open(V2_PATH, 'w'), indent=1)


def smname(sm):
    return '' if sm is None else f' + 다듬기 k{sm["k"]} {sm["src"]}'


for trk in TRK:
    run_v2('TUNE', trk, SM_BOT if TRK[trk] is None else SM_SEQ, raw_too=True)
B0 = V2['TUNE|BoT-SORT|fin|-']
print('[TUNE 14] 최종 = 추적 → 재연결 + 외형 되돌리기 (→ 다듬기). 괄호: 지금 BoT-SORT 최종 대비')
cand = []
for trk in TRK:
    line(f'{trk} 추적만', V2[f'TUNE|{trk}|raw|-'])
    for sm in (SM_BOT if TRK[trk] is None else SM_SEQ):
        r = V2[f'TUNE|{trk}|fin|{smtag(sm)}']; line(f'{trk} 최종{smname(sm)}', r, B0); cand.append((r['HOTA'], trk, sm))
best = max(cand, key=lambda x: x[0])
best_bot = max([c for c in cand if c[1] == 'BoT-SORT' and c[2] is not None], key=lambda x: x[0])
best_seq = max([c for c in cand if c[1] != 'BoT-SORT'], key=lambda x: x[0])
print(f'\n최고: {best[1]}{smname(best[2])} → TUNE {best[0]:.2f} (지금 {B0["HOTA"]:.2f}, {best[0] - B0["HOTA"]:+.2f})')
if best[0] > B0['HOTA'] + 0.1:
    print('\n[EVAL 35 — 한 번만. TUNE 에서 고른 것만]')
    run_v2('EVAL', 'BoT-SORT', [None, best_bot[2]]); run_v2('EVAL', best_seq[1], [best_seq[2]], raw_too=True)
    E0 = V2['EVAL|BoT-SORT|fin|-']
    line('지금 BoT-SORT 최종', E0)
    line(f'BoT-SORT 최종{smname(best_bot[2])}', V2[f'EVAL|BoT-SORT|fin|{smtag(best_bot[2])}'], E0)
    line(f'{best_seq[1]} 최종{smname(best_seq[2])}', V2[f'EVAL|{best_seq[1]}|fin|{smtag(best_seq[2])}'], E0)
    line(f'(참고) {best_seq[1]} 추적만', V2[f'EVAL|{best_seq[1]}|raw|-'])
else:
    print('→ TUNE 에서 0.1 넘게 오른 것이 없음 — EVAL 은 돌리지 않음')


# ===== 셀 12: 파이프라인과 같은 다듬기(--smooth-k, 추적기 박스로 맞춤)의 EVAL 35 숫자 (셀 1·3·11 다음, 약 2분) =====
# 셀 11 의 EVAL 은 검출 박스로 맞춘 것(k3 det). run_pipeline 의 TrackSmoother 는 추적기가 낸 박스로 맞춘다 (k3 row, TUNE +0.73).
# 스트리밍 TrackSmoother 와 smooth_tracks(src='row') 는 가짜 데이터에서 박스 차이 0.05px 이하 (반올림만 다름)
# 결과 (11/15): k3 row HOTA 68.46 (+0.63), DetA 75.19, AssA 62.45, IDF1 80.09, IDSW 848 — k3 det (68.46, IDSW 863) 와 같음
run_v2('EVAL', 'BoT-SORT', [None, dict(k=3, src='det'), dict(k=3, src='row')])
E0 = V2['EVAL|BoT-SORT|fin|-']
line('지금 BoT-SORT 최종', E0)
line('+ 다듬기 k3 det (셀 11)', V2['EVAL|BoT-SORT|fin|k3det'], E0)
line('+ 다듬기 k3 row (= run_pipeline --smooth-k 3)', V2['EVAL|BoT-SORT|fin|k3row'], E0)
