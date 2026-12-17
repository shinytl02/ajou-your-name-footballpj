# C5 더 올리기 (2026-11-14) — 두 갈래, 둘 다 TUNE 에서 고르고 평가용 29개에서 한 번만 확인
#   A. 그래프 (오프라인 · 지연 표시, 모델 안 씀, CPU 몇 분): c5_graph.graph_fill
#      상한 = 이름 없는 프레임 중 다른 트랙으로 클립 어딘가에서 맞게 불린 선수 10.5% (c5_gap_analysis.graph_potential)
#      ※ TUNE 은 tune_new(하키 가중치로 돈 실행)의 이름 로그로 값을 고른다 — 이어 붙이는 규칙은 읽기 모델과 거의 무관하다고 보고,
#        평가용 29개는 new_soc(SoccerNet 가중치, 지금 기본값)로 확인
#   B. 실시간 읽기 (GPU 재생): 확정 전 선수 더 자주 읽기(every) · 같은 팀 같은 번호 한 명(exclusive) · 한 자리 번호 가중치(bias1) · 문턱(thr)
#      틀린 이름의 34% 가 '같은 이름이 같은 프레임에 두 트랙' (graph_potential)
# 순서: 셀 1 → 셀 2 (A, CPU) → 셀 3 (모델 준비, GPU) → 셀 4 (B, TUNE) → 셀 5 (B, 평가용 29개)
# ⚠ 11/14 이후 엔진 기본값이 every 5 + exclusive 로 바뀌었다. 이 파일의 'base' 를 예전 기준(11/14 측정 때의 base)과 같게 하려면
#   BASE = dict(thr=0.6, leg_th=0.5, every=10, exclusive=False) 로 두고 돌릴 것
# ⚠ 이 파일 경로를 담는 변수 이름으로 M 을 쓰지 말 것 — 셀 3 이 `from identity import models as M` 으로 덮어쓴다 (MORE 같은 이름을 쓰기)

# ===== 셀 1: 경로 (repo 는 c5-improve 브랜치가 /content/wdp 에 있어야 함) =====
import os, sys, json, warnings, importlib
warnings.filterwarnings('ignore')
from google.colab import drive
if not os.path.isdir('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
for d in ('/content/wdp/c3', '/content/wdp/c5', '/content/wdp'):
    if d not in sys.path:
        sys.path.insert(0, d)
import c5_eval_snmot as E, c5_replay_identity as RP, c5_graph as GR
for m in (E, RP, GR):
    importlib.reload(m)
R = '/content/real_drive/MyDrive'
OUT = f'{R}/rtdetr_models/c3_baseline/c5_eval'
TEST = f'{R}/SoccerNet/tracking/test.zip'
WORK = '/content/c5_work'
TUNE_SEQS = E.existing(E.TUNE, TEST)
print('평가용', len(E.EVAL), 'TUNE', len(TUNE_SEQS), '| 실행 결과 있음:', os.path.exists(f'{OUT}/new_soc/SNMOT-116/identity_log.json'),
      os.path.exists(f'{OUT}/tune_new/{TUNE_SEQS[0]}/identity_log.json'))


# ===== 셀 2: A. 그래프 — TUNE 에서 값 고르고 평가용 29개 (CPU, 몇 분) =====
GRID = [dict(base=b, speed=s, margin=m) for b in (1.0, 1.5, 3.0) for s in (0.15, 0.3) for m in (1.5, 2.0)]
print('[TUNE 14, 오프라인 기준으로 값 고르기]  규칙: 정밀도가 백필보다 1%p 넘게 안 떨어지는 것 중 정확도 최고')
scores = []
for cfg in GRID:
    r = GR.eval_graph(OUT, 'tune_new', TUNE_SEQS, TEST, windows=(None,), cfg=cfg, verbose=False)
    tb, _ = E.summarize(r[(None, '백필')]); tg, _ = E.summarize(r[(None, '백필+그래프')])
    print(f'  {str(cfg):42s} 백필 {tb["acc"]:5.1f}/{tb["prec"]:5.1f} → 그래프 {tg["acc"]:5.1f}/{tg["prec"]:5.1f}  ({tg["acc"] - tb["acc"]:+.1f} / {tg["prec"] - tb["prec"]:+.1f})')
    scores.append((tg['acc'] if tg['prec'] >= tb['prec'] - 1.0 else -1, cfg, tg['acc'] - tb['acc']))
best = max(scores, key=lambda x: x[0])
GCFG = best[1] if best[0] > 0 and best[2] > 0.5 else None
print('\n→ TUNE 으로 고른 그래프 설정:', GCFG or '없음 (0.5%p 넘게 오른 설정이 없음)')
if GCFG:
    print('\n[평가용 29개, new_soc — 이 숫자로 다시 고르지 않기]')
    RES_G = GR.eval_graph(OUT, 'new_soc', E.EVAL, TEST, windows=(25, 75, 250, None), cfg=GCFG)


# ===== 셀 3: 모델 준비 (GPU 런타임, c5_eval_gallery 셀 1 과 같음: SoccerNet 가중치 받기 · cm · REID) =====
_MARK = '# ===== ' + '셀 '                        # (이 파일도 같은 표시로 셀을 나누므로 문자열을 쪼개 둠)
_src = open('/content/wdp/c5/c5_eval_gallery.py').read().split(_MARK)[1]
exec('# ' + _src, globals())
import identity.engine as IE


# ===== 셀 4: B. 실시간 읽기 — TUNE 14 에서 고르기 (설정당 수십 초~수 분) =====
CANDS = {
    'base':            dict(BASE),
    'x':               dict(BASE, exclusive=True),
    'e5':              dict(BASE, every=5),
    'e5_x':            dict(BASE, every=5, exclusive=True),
    'e5_t0.8_x':       dict(BASE, every=5, thr=0.8, exclusive=True),
    'e3_t0.8_x':       dict(BASE, every=3, thr=0.8, exclusive=True),
    'e3_t1.0_x':       dict(BASE, every=3, thr=1.0, exclusive=True),
    'b1_x':            dict(BASE, bias1=0.61, exclusive=True),
    'e5_b1_x':         dict(BASE, every=5, bias1=0.61, exclusive=True),
}


def run_settings(cands, seqs, from_tag, base_tag='base'):
    res, cost = {}, {}
    for tag, cfg in cands.items():
        IE.STATS.clear()
        res[tag] = RP.replay_setting('R_' + from_tag + '_' + tag, seqs, TEST, WORK, OUT, cm, cfg, from_tag, verbose=False)
        st = dict(IE.STATS); cost[tag] = (st.get('read_frames', 0) / max(st.get('frames', 1), 1), st.get('read_crops', 0) / max(st.get('frames', 1), 1))
        t, ci = E.summarize(res[tag]); line = f'{tag:12s} 정확도 {t["acc"]:5.1f} [{ci["acc"][0]:4.1f},{ci["acc"][1]:4.1f}]  정밀도 {t["prec"]:5.1f} [{ci["prec"][0]:4.1f},{ci["prec"][1]:4.1f}]  이름뜸 {t["cov"]:5.1f}'
        line += f'  | PARSeq 부르는 프레임 {100 * cost[tag][0]:4.1f}%, 프레임당 크롭 {cost[tag][1]:.2f}'
        if tag != base_tag and base_tag in res:
            d, (lo, hi) = E.paired_diff(res[base_tag], res[tag], 'acc'); dp, (plo, phi) = E.paired_diff(res[base_tag], res[tag], 'prec')
            line += f'  | 정확도 {d:+.1f} [{lo:+.1f},{hi:+.1f}] 정밀도 {dp:+.1f} [{plo:+.1f},{phi:+.1f}]'
        print(line, flush=True)
    return res, cost


print('[TUNE 14, tune_new 추적 위 재생, SoccerNet 가중치]')
RES_T, COST_T = run_settings(CANDS, TUNE_SEQS, 'tune_new')
bt, _ = E.summarize(RES_T['base']); PICK = None; bacc = bt['acc'] + 0.5
for k, v in RES_T.items():
    t, _ = E.summarize(v)
    if k != 'base' and t['prec'] >= bt['prec'] - 1.0 and t['acc'] > bacc:
        PICK, bacc = k, t['acc']
print('\n→ TUNE 으로 고른 실시간 설정:', PICK or '없음')


# ===== 셀 5: B. 평가용 29개 확인 (셀 4 에서 고른 설정, 한 번) — 실시간 + 3초 지연 =====
if PICK:
    chk = {'base': dict(BASE), PICK: CANDS[PICK], 'base_bf75': dict(BASE, backfill=75), PICK + '_bf75': dict(CANDS[PICK], backfill=75)}
    RES_E, COST_E = run_settings(chk, E.EVAL, 'new')
    d, ci = E.paired_diff(RES_E['base_bf75'], RES_E[PICK + '_bf75'], 'acc')
    print(f'3초 지연에서: 정확도 {d:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]')
else:
    print('셀 4에서 고른 설정이 없어 평가용 29개는 돌리지 않음')
