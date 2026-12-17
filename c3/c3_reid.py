"""
C3 선수 외형 임베딩 + 겹친 뒤 번호 되돌리기 (2026-11-02)

왜 필요한가
  선수끼리 겹쳤다 풀리면 추적기가 두 선수의 번호를 서로 바꿔 버리는 일이 ID 바뀜의 약 70%를 차지한다.
  팀 색(같은 팀끼리 구분 불가)이나 움직임(붙어 다니는 선수 구분 불가)으로는 못 풀었고,
  선수 외형을 학습한 임베딩으로 풀었다. C3에서 검출기 말고 학습되는 유일한 부분.

구성
  - extract_crops(): SoccerNet zip에서 GT 박스로 선수 크롭(128x64)을 뽑아 npz로 저장 (학습/평가용)
  - train(): 크롭으로 ResNet18 임베딩 학습 (같은 시퀀스 안 선수끼리 구분: batch-hard triplet + 분류 손실)
  - ReIDEmbedder: 학습한 가중치로 박스마다 512차원 외형 벡터를 뽑음
  - AppearanceSwapper: 한 프레임씩 받는 스트리밍 번호 되돌리기 (인과적, 실시간 가능)
      · 두 번호의 박스가 겹쳤다(IoU>0.05) 풀리고 W=8프레임 지나면,
        '겹치기 전 150프레임의 안 겹친 외형 평균'과 '풀린 뒤 외형 평균'을 비교해
        서로 바꾼 쪽이 margin(0.25) 넘게 더 닮으면 두 번호의 출력을 맞바꾼다.
      · 판단한 프레임부터만 바꿈(이미 나간 프레임은 안 고침) -> 실시간에서 그대로 쓸 수 있는 점수.
      · 외형 벡터는 stride(2)프레임마다 한 번 뽑음.

기대 성능 (SoccerNet-Tracking test 49 시퀀스, 위치 재연결 결과 기준, 직접 짠 간이 IDF1, 상대 비교만 의미 있음)
  위치 재연결 IDF1 60.46 -> 이 방식(인과적) 62.57 (+2.1), 겹침 중간의 바뀐 시점까지 찾아 거슬러 고치면(오프라인) 62.99
  팀 색으로 되돌리기 62.26, 움직임으로 되돌리기 60.3대(효과 없음)
  임베딩 진단(test, 같은 프레임 선수 맞히기): 겹침+같은 팀 후보 68.8% (팀 색 27.3%, 찍기 16.2%)
  자세한 실험 기록은 프로젝트 문서 C3_10주차_*.md 참고.
  ※ 이 파일은 Colab 셀로 잰 실험 코드를 repo용으로 다시 정리한 것. 같은 숫자가 나오는지 evaluate_hota/idf1로 재확인할 것.
"""
import os, re, glob, random, time
from collections import defaultdict
import numpy as np
import cv2

CROP_W, CROP_H = 64, 128
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_crop(img, x, y, w, h):
    """BGR 화면에서 박스(x,y,w,h)를 잘라 128x64로 줄인다. 너무 작으면 None."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)


def iou_matrix(A, B):
    """A,B: [N,4],[M,4] (x,y,w,h) -> [N,M] IoU"""
    A, B = np.asarray(A, float).reshape(-1, 4), np.asarray(B, float).reshape(-1, 4)
    iw = np.clip(np.minimum((A[:, 0] + A[:, 2])[:, None], (B[:, 0] + B[:, 2])[None]) - np.maximum(A[:, 0][:, None], B[:, 0][None]), 0, None)
    ih = np.clip(np.minimum((A[:, 1] + A[:, 3])[:, None], (B[:, 1] + B[:, 3])[None]) - np.maximum(A[:, 1][:, None], B[:, 1][None]), 0, None)
    i = iw * ih
    u = (A[:, 2] * A[:, 3])[:, None] + (B[:, 2] * B[:, 3])[None] - i
    return i / np.maximum(u, 1e-9)


# ---------------------------------------------------------------------------------------------
# 번호 되돌리기 (torch 없이도 import/테스트 가능하도록 embedder는 객체로 받는다)
# ---------------------------------------------------------------------------------------------
class AppearanceSwapper:
    """step(f, img, items) -> 출력 id 리스트. items = [(track_id, x, y, w, h), ...] (재연결을 거친 id)
    embedder: embed(img, boxes) -> (벡터 [N,512] L2 정규화, 유효 여부 [N])를 돌려주는 객체 (ReIDEmbedder)"""

    def __init__(self, embedder, stride=2, W=8, margin=0.25, win=150, maxdur=90, overlap_iou=0.05, clean_iou=0.05):
        self.emb, self.stride, self.W, self.margin, self.win, self.maxdur = embedder, stride, W, margin, win, maxdur
        self.ov_iou, self.clean_iou = overlap_iou, clean_iou
        self.keep = win + maxdur + W + 40                  # 이보다 오래된 관측은 버림 (45분 영상에서 메모리 방지)
        self.m = {}                                        # 출력 번호 바꿈표: 트랙 t의 출력 id = m.get(t, t)
        self.obs = defaultdict(list)                       # t -> [(프레임, 벡터, 안 겹침 여부)]
        self.lastov = {}; self.pending = {}                # 쌍 -> 마지막 겹침 프레임 / 겹침이 시작되기 직전 프레임
        self.n_swaps = 0

    def _avg(self, t, f0, f1, need_clean):
        v = [e for f, e, c in self.obs.get(t, ()) if f0 <= f <= f1 and (c or not need_clean)]
        if len(v) < 2:
            return None
        g = np.mean(v, 0)
        n = np.linalg.norm(g)
        return g / n if n > 0 else None

    def step(self, f, img, items, active=True):
        tids = [int(it[0]) for it in items]
        n = len(tids)
        M = None
        if n >= 2:
            M = iou_matrix([it[1:5] for it in items], [it[1:5] for it in items])
            np.fill_diagonal(M, 0)
            for i, j in zip(*np.where(np.triu(M > self.ov_iou, 1))):
                key = (min(tids[i], tids[j]), max(tids[i], tids[j]))
                if key not in self.pending and (key not in self.lastov or f - self.lastov[key] > self.W):
                    self.pending[key] = f - 1
                self.lastov[key] = f
        if active and n and img is not None and (f - 1) % self.stride == 0:
            E, ok = self.emb.embed(img, [it[1:5] for it in items])
            clean = (M.max(1) < self.clean_iou) if M is not None else np.ones(n, bool)
            for k, t in enumerate(tids):
                if ok[k]:
                    lst = self.obs[t]
                    lst.append((f, E[k], bool(clean[k])))
                    if lst[0][0] < f - self.keep:
                        self.obs[t] = [o for o in lst if o[0] >= f - self.keep]
        for key in list(self.pending):
            t0 = self.pending[key]; last = self.lastov[key]
            if f - last < self.W:
                continue
            del self.pending[key]
            if f - last > self.W + 15 or last - t0 > self.maxdur:
                continue                                    # 너무 늦었거나 너무 오래 겹친 경우는 판단 안 함
            a, b = key; s0 = last + 1
            ga, gb = self._avg(a, t0 - self.win, t0, True), self._avg(b, t0 - self.win, t0, True)
            pa, pb = self._avg(a, s0, f, False), self._avg(b, s0, f, False)
            if any(v is None for v in (ga, gb, pa, pb)):
                continue
            if (ga @ pb + gb @ pa) - (ga @ pa + gb @ pb) > self.margin:
                ma, mb = self.m.get(a, a), self.m.get(b, b)
                self.m[a], self.m[b] = mb, ma
                self.n_swaps += 1
        if f % 500 == 0:                                    # 오래된 상태 정리
            for k in [k for k, v in self.lastov.items() if f - v > 500]:
                del self.lastov[k]
            for t in [t for t, v in self.obs.items() if not v or v[-1][0] < f - self.keep]:
                del self.obs[t]
        return [self.m.get(t, t) for t in tids]


# ---------------------------------------------------------------------------------------------
# 임베딩 모델 (torch 필요)
# ---------------------------------------------------------------------------------------------
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    return torch, nn, Fn


def build_net(ncls=0, pretrained=False):
    """ResNet18 -> (b) 512 -> BNNeck(bn) -> 평가용 특징. h(128, triplet용)와 cls(분류용)는 학습에만 쓴다."""
    torch, nn, Fn = _torch()
    import torchvision

    class ReIDNet(nn.Module):
        def __init__(s):
            super().__init__()
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            m.fc = nn.Identity(); s.b = m
            s.h = nn.Linear(512, 128); s.bn = nn.BatchNorm1d(512)
            s.cls = nn.Linear(512, ncls, bias=False) if ncls else None

        def forward(s, x):
            f = s.b(x)
            return Fn.normalize(s.h(f), dim=1), (s.cls(s.bn(f)) if s.cls is not None else None)

        def embed(s, x):
            return Fn.normalize(s.bn(s.b(x)), dim=1)
    return ReIDNet()


def prep(xb, aug=False):
    """xb: uint8 텐서 [B,128,64,3] (BGR) -> 정규화된 float 텐서 [B,3,128,64]. aug=True면 학습용 증강(뒤집기·이동·밝기·가림)."""
    torch, nn, Fn = _torch()
    dev = xb.device
    mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
    x = xb[..., [2, 1, 0]].permute(0, 3, 1, 2).float() / 255
    if aug:
        B, _, H, W = x.shape; r = lambda: torch.rand(B, device=dev)
        x = torch.where((r() < 0.5).view(-1, 1, 1, 1), x.flip(3), x)
        th = torch.zeros(B, 2, 3, device=dev); s = 1 + (r() - .5) * .2
        th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, 0, 2] = (r() - .5) * .16; th[:, 1, 2] = (r() - .5) * .16
        x = Fn.grid_sample(x, Fn.affine_grid(th, x.shape, align_corners=False), padding_mode='border', align_corners=False)
        x = x * (0.85 + 0.3 * torch.rand(B, 1, 1, 1, device=dev))
        eh = (r() * .4 + .2) * H; ew = (r() * .5 + .3) * W; y0 = r() * (H - eh); x0 = r() * (W - ew)          # 다른 선수에 가린 것처럼
        ys = torch.arange(H, device=dev).view(1, H, 1); xs = torch.arange(W, device=dev).view(1, 1, W)
        mk = (ys >= y0.view(-1, 1, 1)) & (ys < (y0 + eh).view(-1, 1, 1)) & (xs >= x0.view(-1, 1, 1)) & (xs < (x0 + ew).view(-1, 1, 1)) & (r() < 0.5).view(-1, 1, 1)
        x = torch.where(mk.unsqueeze(1), torch.rand(B, 3, 1, 1, device=dev).expand_as(x), x).clamp(0, 1)
    return (x - mean) / std


class ReIDEmbedder:
    """학습한 가중치(train()이 저장한 .pt)로 박스마다 외형 벡터(512, L2 정규화)를 뽑는다. 32비트 계산(16비트는 학습이 무너진 적 있어 안 씀)."""

    def __init__(self, weights, device=None):
        torch, _, _ = _torch()
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = build_net(0, False)
        sd = torch.load(weights, map_location='cpu')
        miss, _unexp = self.net.load_state_dict(sd, strict=False)       # 분류 머리(cls)는 쓰지 않으므로 없어도 됨
        bad = [k for k in miss if k.startswith(('b.', 'bn.'))]
        if bad:
            raise RuntimeError(f'가중치가 맞지 않음: {bad[:3]}')
        self.net.to(self.dev).eval()

    def embed(self, img, boxes):
        torch, _, _ = _torch()
        crops, idx = [], []
        for i, (x, y, w, h) in enumerate(boxes):
            c = make_crop(img, x, y, w, h)
            if c is not None:
                crops.append(c); idx.append(i)
        out = np.zeros((len(boxes), 512), np.float32); ok = np.zeros(len(boxes), bool)
        if crops:
            with torch.no_grad():
                x = prep(torch.from_numpy(np.stack(crops)).to(self.dev), False)
                out[idx] = self.net.embed(x).cpu().numpy(); ok[idx] = True
        return out, ok


# ---------------------------------------------------------------------------------------------
# 학습 데이터 만들기 / 학습 (Colab에서 한 것과 같은 설정)
# ---------------------------------------------------------------------------------------------
def _parse_info(txt):
    out = {}
    for line in txt.splitlines():
        if line.lower().startswith('trackletid_') and '=' in line:
            k, v = line.split('=', 1); low = v.lower()
            role = 'goalkeeper' if 'goalkeeper' in low else 'player' if 'player' in low else 'other'
            out[int(k.split('_')[1])] = (role, 0 if 'left' in low else 1 if 'right' in low else -1)
    return out


def extract_crops(zip_path, out_dir, tag, step):
    """SoccerNet-Tracking zip(train.zip/test.zip)에서 선수·골키퍼 GT 박스 크롭을 step프레임마다 뽑아 {out_dir}/{tag}_{시퀀스}.npz로 저장.
    저장 항목: crops[N,128,64,3], fr, tid, side(0 왼쪽/1 오른쪽/-1), gk, ov(같은 프레임 다른 GT와의 최대 IoU). 학습은 train 10프레임마다, 평가는 test 5프레임마다 썼다."""
    import zipfile
    os.makedirs(out_dir, exist_ok=True)
    z = zipfile.ZipFile(zip_path); imgs, gtf, gif = {}, {}, {}
    for n in z.namelist():
        m = re.search(r'(SNMOT-\d+)/img1/(\d+)\.jpg$', n)
        if m: imgs[(m.group(1), int(m.group(2)))] = n
        m = re.search(r'(SNMOT-\d+)/gt/gt\.txt$', n)
        if m: gtf[m.group(1)] = n
        m = re.search(r'(SNMOT-\d+)/gameinfo\.ini$', n)
        if m: gif[m.group(1)] = n
    for s in sorted(gtf):
        path = os.path.join(out_dir, f'{tag}_{s}.npz')
        if os.path.exists(path):
            continue
        info = _parse_info(z.read(gif[s]).decode('utf-8', 'ignore')); byf = defaultdict(list)
        for l in z.read(gtf[s]).decode().splitlines():
            r = l.split(',')
            if len(r) < 6: continue
            fr, tid = int(float(r[0])), int(float(r[1]))
            if tid in info and info[tid][0] in ('player', 'goalkeeper') and (fr - 1) % step == 0:
                byf[fr].append((tid, np.array(r[2:6], dtype=float)))
        C, F, T, SD, GK, OV = [], [], [], [], [], []
        for fr in sorted(byf):
            if (s, fr) not in imgs: continue
            img = cv2.imdecode(np.frombuffer(z.read(imgs[(s, fr)]), np.uint8), cv2.IMREAD_COLOR)
            boxes = np.array([b for _, b in byf[fr]]); M = iou_matrix(boxes, boxes); np.fill_diagonal(M, 0)
            for k, (tid, b) in enumerate(byf[fr]):
                c = make_crop(img, *b)
                if c is None: continue
                C.append(c); F.append(fr); T.append(tid); SD.append(info[tid][1]); GK.append(info[tid][0] == 'goalkeeper'); OV.append(float(M[k].max()) if len(boxes) > 1 else 0.0)
        np.savez(path, crops=np.array(C, np.uint8), fr=np.array(F), tid=np.array(T), side=np.array(SD), gk=np.array(GK), ov=np.array(OV))


def train(crop_dir, out_path, iters=8000, P=16, K=6, lr=2e-4, margin=0.3, ce_weight=0.5, seed=0, device='cuda'):
    """crop_dir/train_*.npz로 학습해 out_path에 저장. 같은 시퀀스 안 선수 P명 x 크롭 K장으로 배치를 만들어
    batch-hard triplet(margin) + 분류 손실(CE, label smoothing 0.1)을 쓴다. 32비트 계산 (16비트는 벡터가 뭉쳐 학습이 멈췄음).
    평가는 BNNeck 512차원 특징으로 한다 (triplet 항은 끝까지 margin 근처에 머물고 실제로는 분류 손실이 학습을 이끎)."""
    torch, nn, Fn = _torch()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    X, T, SQ = [], [], []
    for k, p in enumerate(sorted(glob.glob(os.path.join(crop_dir, 'train_*.npz')))):
        d = np.load(p); X.append(d['crops']); T.append(d['tid']); SQ.append(np.full(len(d['tid']), k))
    X, T, SQ = np.concatenate(X), np.concatenate(T), np.concatenate(SQ)
    _, lab = np.unique(SQ * 1000 + T, return_inverse=True)
    idx_by_lab = {l: np.where(lab == l)[0] for l in np.unique(lab)}; ids_by_seq = defaultdict(list)
    for l, ix in idx_by_lab.items():
        if len(ix) >= 4: ids_by_seq[SQ[ix[0]]].append(l)
    seqs = [s for s in ids_by_seq if len(ids_by_seq[s]) >= 6]
    net = build_net(int(lab.max()) + 1, pretrained=True).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters, pct_start=0.1)
    Xg = torch.from_numpy(X).to(device); labg = torch.from_numpy(lab).to(device); t0 = time.time()
    for it in range(iters):
        s = random.choice(seqs); ls = random.sample(ids_by_seq[s], min(P, len(ids_by_seq[s])))
        ix = torch.from_numpy(np.concatenate([np.random.choice(idx_by_lab[l], K, replace=len(idx_by_lab[l]) < K) for l in ls])).to(device)
        y = torch.from_numpy(np.repeat(np.arange(len(ls)), K)).to(device)
        e, logit = net(prep(Xg[ix], True))
        S = e @ e.T; same = y.view(-1, 1) == y.view(1, -1); eye = torch.eye(len(y), dtype=torch.bool, device=device)
        pos = S.masked_fill(~same | eye, 2).min(1).values; neg = S.masked_fill(same, -2).max(1).values
        tri = Fn.relu(neg - pos + margin).mean(); ce = Fn.cross_entropy(logit, labg[ix], label_smoothing=0.1)
        loss = tri + ce_weight * ce; opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 1000 == 0:
            print(it, 'triplet', round(tri.item(), 4), 'ce', round(ce.item(), 3), f'{time.time() - t0:.0f}s', flush=True)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save(net.state_dict(), out_path)
    return out_path
