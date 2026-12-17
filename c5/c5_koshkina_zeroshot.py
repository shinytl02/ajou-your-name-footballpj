# 셀 10 — (Colab 에서 실제로 돌린 판) Koshkina et al. CVPRW 2024 파이프라인을 학습 없이 (하키 가중치 그대로)
#   판독 가능성(ResNet34) → 몸통 크롭 → PARSeq → 트랙 단위 합산
#   ⚠ 하키로만 학습된 가중치 → SoccerNet/GSR 경기와 겹칠 위험이 없다 (SoccerNet 미세조정본은 같은 경기에서 뽑혀 쓰지 않는다)
#   ⚠ 논문은 ViTPose 로 어깨~엉덩이를 잡는다. 여기서는 박스 비율 고정(높이 15~58%, 너비 15~85%)으로 대신한다
#   ⚠ 가중치 라이선스 CC BY-NC 3.0 (비상업) — 캡스톤 용도는 해당 없음, 보고서에 출처 표기
#   결과: 드라이브 c5_runs/c5_kosh_zeroshot.json  ·  예측 원본 c5_runs/c5_kosh_preds.npz
#   C5_학습_v2.ipynb 의 셀 1~3 을 돌린 상태(SE, RE, ROSTERS, GAME_OF, J, DRIVE, OUT)에서 실행한다
import subprocess, sys, os, json, time, numpy as np, torch
from collections import defaultdict
from PIL import Image

KD, REPO, dev = f'{DRIVE}/models_koshkina', '/content/jersey-number-pipeline', 'cuda'
if not os.path.isdir(REPO):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/mkoshkina/jersey-number-pipeline', REPO], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytorch-lightning', 'timm', 'nltk'], check=True)
for p in (f'{REPO}/str/parseq', REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

# ① 판독 가능성 — ResNet34, 출력 sigmoid 1개, 입력 전신 256×256 · ImageNet 정규화 (jersey_number_dataset 의 test 변환과 같게)
from networks import LegibilityClassifier34
leg = LegibilityClassifier34()
sd = torch.load(f'{KD}/legibility_resnet34_hockey.pth', map_location='cpu', weights_only=False)
leg.load_state_dict(sd); leg = leg.to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

@torch.no_grad()
def legibility(X, bs=512):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255.
        xb = torch.nn.functional.interpolate(xb, size=(256, 256), mode='bilinear', align_corners=False)
        out.append(leg((xb - MEAN) / STD).float().reshape(-1).cpu().numpy())
    return np.concatenate(out)

# ② PARSeq — 저자 코드는 Lightning 1.x 기준이다. Lightning 2.x 에서 사라진 이름을 채우고,
#    체크포인트는 Lightning 로더 대신 torch.load 로 직접 열어 가중치를 넣는다 (추론에는 학습용 코드가 필요 없다)
#    strhub.data.module 은 학습용 데이터 로더라 lmdb 가 필요해서 불러오지 않는다 — 변환은 get_transform(augment=False) 와 같게 직접 정의
from torchvision import transforms as T
import pytorch_lightning.utilities.types as _plt
for _n in ('EPOCH_OUTPUT', 'EVAL_DATALOADERS', 'TRAIN_DATALOADERS'):
    if not hasattr(_plt, _n):
        setattr(_plt, _n, list)
from strhub.models.parseq.system import PARSeq
ck = torch.load(f'{KD}/parseq_hockey.ckpt', map_location='cpu', weights_only=False)
hp = dict(ck['hyper_parameters'])
stp = PARSeq(**hp)
res = stp.load_state_dict(ck['state_dict'], strict=False)
print('PARSeq 가중치 — 빠진 키', len(res.missing_keys), '· 남는 키', len(res.unexpected_keys))
assert len(res.missing_keys) == 0, res.missing_keys[:5]
stp = stp.eval().to(dev)
IMG = tuple(int(v) for v in hp['img_size'])
tf = T.Compose([T.Resize(IMG, T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])
print('PARSeq img_size', IMG, '| max_label_length', hp.get('max_label_length'), '| charset', hp.get('charset_test'))

@torch.no_grad()
def read(Xt, bs=256):
    labels, probs = [], []
    for i in range(0, len(Xt), bs):
        xb = torch.stack([tf(Image.fromarray(x)) for x in Xt[i:i + bs]]).to(dev)
        p = stp(xb)[:, :3, :11].softmax(-1)                       # str.py 와 같게: 앞 3자리 × 11문자(숫자 10 + 끝)
        lab, cf = stp.tokenizer.decode(p)
        labels += lab
        probs += [float(np.prod(c.detach().cpu().numpy()[:-1])) if len(c) > 1 else 0.0 for c in cf]   # 끝 토큰 제외 곱
    return labels, np.array(probs)

TORSO = (slice(19, 75), slice(19, 109))                           # 128² 전신 크롭의 높이 15~58% · 너비 15~85%
def run(d, name):
    t0 = time.time()
    L = legibility(d['X']); idx = np.where(L > 0.5)[0]            # 논문 임계 0.5
    lab, pr = read(np.ascontiguousarray(d['X'][idx][:, TORSO[0], TORSO[1]]))
    print(f'{name}: 판독 가능 {len(idx)}/{len(L)} ({100 * len(idx) / len(L):.1f}%) · {time.time() - t0:.0f}s')
    return dict(L=L, idx=idx, lab=np.array(lab, dtype=object), pr=pr)

PS, PR = run(SE, 'select'), run(RE, 'report')

# ③ 크롭 단위
def crop_stats(d, P):
    y = d['y']; num = y != J.NV; leg_ = np.zeros(len(y), bool); leg_[P['idx']] = True
    ok = np.array([lab == str(int(y[i])) for lab, i in zip(P['lab'], P['idx'])])
    numl = num[P['idx']]
    return dict(legible_rate_number=round(100 * leg_[num].mean(), 1), legible_rate_nv=round(100 * leg_[~num].mean(), 1),
                str_acc_on_legible_number=round(100 * ok[numl].mean(), 1) if numl.any() else None,
                n_legible_number=int(numl.sum()))

# ④ 트랙 단위 — 논문 휴리스틱: 0.2 미만 버림 · 두 자리 0.61 / 한 자리 0.39 · 합 > 문턱(기본 1)이면 확정
def consolidate(d, P, roster_mask=True, online=True, thr=1.0):
    keys = defaultdict(list)
    for i in range(len(d['y'])):
        keys[(d['seq'][i], int(d['tid'][i]))].append(i)
    pos = {int(i): k for k, i in enumerate(P['idx'])}
    n_tr = n_anch = n_ok = n_fr = n_fr_named = n_fr_ok = 0
    for (s, t), ids in keys.items():
        ids = sorted(ids, key=lambda i: d['frame'][i])
        known = d['y'][ids] != J.NV
        if not known.any():
            continue
        gt = int(d['y'][ids][known][0]); tm = d['team'][ids[0]]
        if tm not in ('left', 'right'):
            continue
        allowed = ROSTERS[s][tm] if roster_mask else None
        n_tr += 1; n_fr += len(ids)
        W = defaultdict(float); anch = k_anch = None
        for k, i in enumerate(ids):
            j = pos.get(int(i))
            if j is not None and P['lab'][j].isdigit():
                v, p = int(P['lab'][j]), P['pr'][j]
                if 1 <= v <= 99 and p >= 0.2 and (allowed is None or v in allowed):
                    W[v] += p * (0.61 if v > 9 else 0.39)
            if online and anch is None and W:                     # 인과적: 문턱을 넘는 첫 프레임에서 확정, 되돌리지 않음
                b = max(W, key=W.get)
                if W[b] > thr:
                    anch, k_anch = b, k
        if not online and W:                                      # 논문 방식: 트랙 전체를 본 뒤 한 번 결정 (미래를 봄)
            b = max(W, key=W.get)
            if W[b] > thr:
                anch, k_anch = b, 0
        if anch is None:
            continue
        n_anch += 1; n_fr_named += len(ids) - k_anch
        if anch == gt:
            n_ok += 1; n_fr_ok += len(ids) - k_anch
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return dict(thr=thr, roster=roster_mask, online=online, tracks=n_tr, track_coverage=pct(n_anch, n_tr),
                track_precision=pct(n_ok, n_anch), track_acc=pct(n_ok, n_tr), frame_name_acc=pct(n_fr_ok, n_fr),
                frame_coverage=pct(n_fr_named, n_fr), wrong_anchor_rate=pct(n_anch - n_ok, n_anch))

# ⑤ 문턱은 선택 경기(game 11)에서 고르고 보고 경기에 고정 — τ 와 같은 절차
THRS = (0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
sel = [consolidate(SE, PS, thr=t) for t in THRS]
best = max(sel, key=lambda r: (r['frame_name_acc'] or -1, r['thr']))         # 동점이면 큰 문턱 (확신 없으면 ?)
THR = best['thr']
R = dict(
    crop_select=crop_stats(SE, PS), crop_report=crop_stats(RE, PR),
    select_sweep=sel, thr=THR,
    report_online_roster=consolidate(RE, PR, thr=THR),
    report_online_noroster=consolidate(RE, PR, roster_mask=False, thr=THR),
    report_offline_paper=consolidate(RE, PR, roster_mask=False, online=False, thr=1.0),
    report_by_game={},
    baseline_resnet18=dict(track_precision=47.99, track_acc=47.36, frame_name_acc=44.81, wrong_anchor_rate=52.01),
)
for g in ('4', '7'):                                              # 경기별 — 예측 인덱스를 경기 부분집합에 맞게 다시 매긴다
    m = np.array([GAME_OF[s] == g for s in RE['seq']]); old = np.where(m)[0]; new_of = {int(o): k for k, o in enumerate(old)}
    keep = [k for k, i in enumerate(PR['idx']) if int(i) in new_of]
    sub = {k: RE[k][m] for k in ('seq', 'tid', 'frame', 'team', 'y')}
    Psub = dict(idx=np.array([new_of[int(PR['idx'][k])] for k in keep]), lab=PR['lab'][keep], pr=PR['pr'][keep])
    R['report_by_game'][g] = consolidate(sub, Psub, thr=THR)

json.dump(R, open(f'{OUT}/c5_kosh_zeroshot.json', 'w'), ensure_ascii=False, indent=1, default=str)
np.savez(f'{OUT}/c5_kosh_preds.npz', **{f'{n}_{k}': (v.astype(str) if k == 'lab' else v) for n, P in (('select', PS), ('report', PR)) for k, v in P.items()})
print('크롭  ', R['crop_report'])
print('선택 경기 문턱 →', THR)
print('보고 경기 (인과·로스터)', R['report_online_roster'])
print('기준선 ResNet18      ', R['baseline_resnet18'])
print('끝 — 드라이브 c5_runs/c5_kosh_zeroshot.json 저장')
