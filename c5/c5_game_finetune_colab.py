# 게임 영상으로 등번호 읽기(PARSeq) 추가 학습 — Colab 셀 (함수는 c5/c5_game_finetune.py). 게임 데모 전용 (2026-11-16)
# 순서: final_measure 셀 1 (모델 · 경로 준비) → 셀 1 → 셀 2 (추적 + 시트, GPU 약 5분) → 시트를 보내고 LABELS 받기
#       → 셀 3 (학습, GPU 약 5분) → 셀 4 (학습한 모델 / 지금 모델로 전체 파이프라인 + 게임 스타일 영상, 약 10분)
# 실행: def cell(path, n): exec('# ' + open(path).read().split('# ===== ' + '셀 ')[n], globals())
#       GC = '/content/wdp/c5/c5_game_finetune_colab.py'; cell(GC, 1); cell(GC, 2) ...
import os, sys, json, subprocess
import numpy as np

# ===== 셀 1: 경로 (final_measure 셀 1 을 먼저 돌려 PERSON_W · BALL_W · REID_W · 신원 모델 환경변수를 준비) =====
import importlib
R = '/content/real_drive/MyDrive'
G = f'{R}/rtdetr_models/demo_real/game2'
NORM = f'{G}/game_25fps.mp4'                      # 셀(영상 변환)에서 만든 25fps 가로 영상
RUN = f'{G}/track_run'                            # 추적만 돌린 결과
FT_W = f'{G}/parseq_game_ft.pt'                   # 학습한 가중치 (게임 데모 전용)
for d in ('/content/wdp/c5', '/content/wdp'):
    if d not in sys.path:
        sys.path.insert(0, d)
import c5_game_finetune as GF
importlib.reload(GF)
print('영상:', NORM, os.path.exists(NORM))


# ===== 셀 2: 추적 → 트랙별 크롭 → 대조 시트 (GPU 약 5분) =====
if not os.path.exists(f'{RUN}/frames.jsonl'):
    r = subprocess.run([sys.executable, 'run_pipeline.py', '--video', NORM, '--out', RUN, '--person-weights', PERSON_W, '--ball-weights', BALL_W,
                        '--reid-weights', REID_W, '--no-video', '--no-identity', '--smooth-k', '0'], capture_output=True, text=True, cwd='/content/wdp')
    print((r.stdout or '')[-300:], (r.stderr or '')[-800:] if r.returncode else '')
from identity import models as IM
M5 = IM.from_env()
CROPS, META = GF.track_crops(NORM, f'{RUN}/frames.jsonl', step=3)
LEG = np.concatenate([M5.legibility(CROPS[i:i + 512]) for i in range(0, len(CROPS), 512)]) if len(CROPS) else np.zeros(0)
READ0, CONF0 = GF.read_with(M5.str, M5.tf, CROPS)
KEEP = LEG > 0.5
np.savez_compressed('/content/game_crops.npz', crops=CROPS, meta=np.array(META, dtype=object), leg=LEG, read0=np.array(READ0, dtype=object), conf0=CONF0)
TIDS = GF.make_sheets(CROPS, META, READ0, KEEP, f'{G}/sheets')
print(f'크롭 {len(CROPS)}장, 번호가 보이는 크롭 {int(KEEP.sum())}장, 시트에 실은 트랙 {len(TIDS)}개 → {G}/sheets/sheet_*.jpg')
from IPython.display import Image as _Img, display
for p in sorted(os.listdir(f'{G}/sheets')):
    print(p); display(_Img(f'{G}/sheets/{p}', width=1000))


# ===== 셀 3: 학습 (LABELS 를 채운 뒤, GPU 약 5분) =====
# LABELS = {트랙 번호: '등번호' | 'x'} — 시트를 보고 채운다. 'x' = 다른 선수가 섞였거나 번호가 안 보임 (학습에서 뺌)
LABELS = globals().get('LABELS') or {}
assert LABELS, 'LABELS 가 비어 있음 — 시트를 보고 채워서 LABELS = {...} 로 먼저 실행'
import copy, random, torch
from PIL import Image
from torchvision import transforms as T
TR, VA = GF.split_labeled(META, KEEP, LABELS, frac=0.7)
print(f'학습 크롭 {len(TR)} · 검증 크롭 {len(VA)} (트랙 라벨 {sum(1 for v in LABELS.values() if str(v).lower() != "x")}개)')


def val(model):
    model.eval(); lab, _ = GF.read_with(model, M5.tf, CROPS[[i for i, _ in VA]])
    ok = [a == b for a, b in zip(lab, [y for _, y in VA])]
    c18 = sum(1 for a, (_, y) in zip(lab, VA) if y == '18' and a == '10')
    return 100 * float(np.mean(ok)) if ok else float('nan'), c18


aug = T.Compose([T.ColorJitter(0.3, 0.3, 0.2), T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1))])
ft = copy.deepcopy(M5.str); ft.log = lambda *a, **k: None
EPOCHS, BS, LR = 8, 64, 1e-4
opt = torch.optim.AdamW(ft.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * ((len(TR) + BS - 1) // BS), pct_start=0.1)
a0, c0 = val(ft); best = (a0, copy.deepcopy(ft.state_dict()), 0)
print(f'학습 전 (지금 모델): 검증 읽기 정확도 {a0:.1f}%  · 18 을 10 으로 읽은 크롭 {c0}')
for ep in range(1, EPOCHS + 1):
    ft.train(); random.shuffle(TR); tot = n = 0
    for i in range(0, len(TR), BS):
        b = TR[i:i + BS]
        xb = torch.stack([M5.tf(aug(Image.fromarray(np.ascontiguousarray(CROPS[k][GF.TORSO[0], GF.TORSO[1]])))) for k, _ in b]).to(M5.dev)
        loss = ft.training_step((xb, [y for _, y in b]), 0)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ft.parameters(), 5.0); opt.step(); sched.step()
        tot += float(loss) * len(b); n += len(b)
    a, c = val(ft)
    print(f'에폭 {ep}  손실 {tot / max(n, 1):.3f}  검증 읽기 정확도 {a:.1f}%  · 18→10 {c}')
    if a > best[0]:
        best = (a, copy.deepcopy(ft.state_dict()), ep)
torch.save(best[1], FT_W)
print(f'\n가장 좋은 에폭 {best[2]} (검증 {best[0]:.1f}%, 학습 전 {a0:.1f}%) → {FT_W}  (게임 데모 전용)')


# ===== 셀 4: 학습한 모델로 게임 영상 전체 → 게임 스타일 영상 (GPU 약 5분) =====
# ROSTER: 등번호 → 게임 속 이름. 모르는 번호는 빼도 된다 (그 선수는 이름 없이 고리만)
ROSTER = globals().get('ROSTER') or {'teams': [
    {'team_id': 'LEJ', 'kit': {'outfield': {'primary_rgb': [245, 245, 245]}}, 'players': []},
    {'team_id': 'LIR', 'kit': {'outfield': {'primary_rgb': [200, 20, 40]}}, 'players': []}]}
json.dump(ROSTER, open(f'{G}/roster.json', 'w'), ensure_ascii=False, indent=1)
env = dict(os.environ, WHO_ROSTER=f'{G}/roster.json')
for tag, ftw in (('ft', FT_W), ('base', None)):                        # 학습한 모델 / 지금 모델 비교
    out = f'{G}/id_{tag}'; e = dict(env)
    if ftw:
        e['WHO_PARSEQ_FT'] = ftw
    else:
        e.pop('WHO_PARSEQ_FT', None)
    if not os.path.exists(f'{out}/identity_log.json'):
        r = subprocess.run([sys.executable, 'c5/c5_run_with_identity_log.py', '--video', NORM, '--out', out, '--person-weights', PERSON_W,
                            '--ball-weights', BALL_W, '--reid-weights', REID_W, '--no-video'], capture_output=True, text=True, cwd='/content/wdp', env=e)
        if r.returncode:
            print(tag, '실패', (r.stdout + r.stderr)[-1500:]); continue
    subprocess.run([sys.executable, 'c5/c5_render_names.py', '--video', NORM, '--run-dir', out, '--out', f'{G}/game_{tag}.mp4', '--window', '75',
                    '--style', 'game', '--number', '--ball-box', '--roster', f'{G}/roster.json', '--board', 'LEJ  LIR'], cwd='/content/wdp')
    print(tag, '→', f'{G}/game_{tag}.mp4')
