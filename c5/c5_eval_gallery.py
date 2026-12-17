# C5 외형 갤러리 + 지연 표시 평가 (Colab GPU 런타임) — 11/13 노트북(Untitled23)의 설정을 그대로 이어 씀
#   가중치: SoccerNet 판독·PARSeq (gdown), 기본값 thr 0.6 · leg_th 0.5
#   추적 결과: c5_eval/new (평가용 29개), c5_eval/tune_new (TUNE 14개) — 새 C3(--reid-track) 위에서 돌린 것
# 규칙: 갤러리 값은 TUNE 에서만 고른다 → EVAL 은 셀 4 에서 한 번.
# 순서: 셀 1(준비) → 셀 2(지연 표시 표, 모델 안 씀) → 셀 3(TUNE 갤러리) → 셀 4(EVAL 확인)
#   처음 돌릴 때는 시퀀스 mp4 를 test.zip 에서 다시 만드느라 10~15분 더 걸린다 (/content/c5_work)

# ===== 셀 1: 준비 (토큰은 입력창에만) =====
import os, sys, subprocess, getpass, json, warnings
warnings.filterwarnings('ignore')
from google.colab import drive
if not os.path.isdir('/content/real_drive/MyDrive'):
    drive.mount('/content/real_drive')
BRANCH = globals().get('BRANCH', 'c5-improve')
if globals().get('UPDATE_REPO', False) or not os.path.exists('/content/wdp/c5/c5_eval_gallery.py'):   # 이미 받아 두었으면 토큰을 묻지 않음
    tok = getpass.getpass('GitHub 토큰: ')
    url = f'https://{tok}@github.com/shinytl02/who_dat_player.git'
    if not os.path.exists('/content/wdp/.git'):
        r = subprocess.run(['git', 'clone', '-q', '-b', BRANCH, url, '/content/wdp'], capture_output=True, text=True, cwd='/content')
    else:
        r = subprocess.run(f'cd /content/wdp && git fetch -q "{url}" {BRANCH}:refs/remotes/origin/{BRANCH} && git checkout -q -B {BRANCH} origin/{BRANCH}',
                           shell=True, capture_output=True, text=True)
    print((r.stderr or '').replace(tok, '***') if tok else (r.stderr or ''))
    del tok, url
print(subprocess.run('cd /content/wdp && git log --oneline -1', shell=True, capture_output=True, text=True).stdout)
subprocess.run('pip -q install gdown pytorch_lightning timm nltk', shell=True)
os.makedirs('/content/who_models', exist_ok=True)
for fid, name in (('1uRln22tlhneVt3P6MePmVxBWSLMsL3bm', 'parseq_soccernet.ckpt'), ('18HAuZbge3z8TSfRiX_FzsnKgiBs-RRNw', 'legibility_soccernet.pth')):
    if not os.path.exists(f'/content/who_models/{name}'):
        subprocess.run(['gdown', '-q', fid, '-O', f'/content/who_models/{name}'])
if not os.path.exists('/content/jersey-number-pipeline'):
    subprocess.run('git clone -q https://github.com/mkoshkina/jersey-number-pipeline /content/jersey-number-pipeline', shell=True)
for d in ('/content/wdp/c3', '/content/wdp/c5', '/content/wdp'):
    if d not in sys.path:
        sys.path.insert(0, d)
import importlib, c5_eval_snmot as E, c5_replay_identity as RP, identity.engine as IE
for m in (E, RP, IE):
    importlib.reload(m)
from identity import models as M
from c3_reid import ReIDEmbedder
R = '/content/real_drive/MyDrive'
OUT = f'{R}/rtdetr_models/c3_baseline/c5_eval'
TEST = f'{R}/SoccerNet/tracking/test.zip'
WORK = '/content/c5_work'
cm = RP.CachedModels(M.Models('/content/who_models/legibility_soccernet.pth', '/content/who_models/parseq_soccernet.ckpt', None,
                              '/content/jersey-number-pipeline/str/parseq'))
REID = ReIDEmbedder(f'{R}/weights_tunlin/reid_r18_v2.pt')
TUNE_SEQS = E.existing(E.TUNE, TEST)
print('모델 OK | 평가용', len(E.EVAL), 'TUNE', len(TUNE_SEQS), '| 추적 결과 있음:',
      os.path.exists(f'{OUT}/new/SNMOT-116/frames.jsonl'), os.path.exists(f'{OUT}/tune_new/{TUNE_SEQS[0]}/frames.jsonl'))
BASE = dict(thr=0.6, leg_th=0.5)                   # 지금 기본값 (SoccerNet 가중치)


# ===== 셀 2: 지연 표시 모드 표 (모델 안 씀, 1~2분) — 지금 기본값(new_soc 실행 결과)에 백필 =====
# 0 = 실시간, 25 = 1초 늦게, 75 = 3초, 250 = 10초, None = 클립이 끝난 뒤(오프라인)
print('[평가용 29개, 지금 기본값 thr 0.6 · leg 0.5, 지연 표시]')
BF = RP.eval_backfill('new_soc', E.EVAL, TEST, WORK, OUT, windows=(0, 25, 75, 250, None))
RP.eval_player_level('new_soc', E.EVAL, TEST, WORK, OUT)


# ===== 셀 3: TUNE 14개에서 외형 갤러리 값 고르기 (설정당 수 분) =====
G = dict(reid=REID, app_every=2)
CANDS = {
    'base': dict(BASE),
    'gal_t0.6': dict(BASE, gallery=True, gal_tau=0.6, **G),
    'gal_t0.7': dict(BASE, gallery=True, gal_tau=0.7, **G),
    'gal_t0.8': dict(BASE, gallery=True, gal_tau=0.8, **G),
    'gal_t0.7_m0.1': dict(BASE, gallery=True, gal_tau=0.7, gal_margin=0.1, **G),
}
resT = RP.sweep(CANDS, TUNE_SEQS, TEST, WORK, OUT, cm, from_tag='tune_new', base_tag='base')
# 고르는 규칙: 정밀도가 base 보다 1%p 넘게 떨어지지 않는 것 중 정확도가 가장 높은 것 (base 보다 0.5%p 넘게 높아야 채택)
bt, _ = E.summarize(resT['base']); PICK = None; best = bt['acc'] + 0.5
for k, v in resT.items():
    if k == 'base':
        continue
    t, _ = E.summarize(v)
    if t['prec'] >= bt['prec'] - 1.0 and t['acc'] > best:
        PICK, best = k, t['acc']
print('\n→ TUNE 으로 고른 설정:', PICK or '없음 (갤러리 채택 안 함)')


# ===== 셀 4: 평가용 29개 확인 (셀 3에서 고른 설정으로 한 번. 이 숫자로 다시 고르지 않기) =====
if PICK:
    resE = RP.sweep({'base': dict(BASE), PICK: CANDS[PICK], PICK + '_bf75': dict(CANDS[PICK], backfill=75), 'base_bf75': dict(BASE, backfill=75)},
                    E.EVAL, TEST, WORK, OUT, cm, from_tag='new', base_tag='base')
    d, ci = E.paired_diff(resE['base_bf75'], resE[PICK + '_bf75'], 'acc')
    print(f'3초 지연 표시에서도: 정확도 {d:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]')
else:
    print('셀 3에서 고른 설정이 없어 EVAL 은 돌리지 않음')
