# 셀 11 — PARSeq 를 GSR 학습 경기(game 2·3·5·6·8·9)의 '판독 가능' 크롭으로 미세조정
#   판독 필터가 번호가 안 보이는 크롭(약 77%)을 걸러 주므로, 트랙 번호를 그 크롭의 라벨로 써도 깨끗하다.
#   검증: 선택 경기(game 11) 판독 가능 크롭의 읽기 정확도 → 가장 좋은 에폭 보관
#   결과: 드라이브 c5_runs/c5_kosh_ft.json · 가중치 c5_runs/parseq_gsr_ft.pt
#   셀 10 을 먼저 돌린 상태(stp, tf, legibility, read, consolidate, crop_stats, TORSO, PS, PR)에서 실행한다
import copy, random, time, json, numpy as np, torch
from PIL import Image
from torchvision import transforms as T
for _v in ('stp', 'tf', 'legibility', 'read', 'consolidate', 'crop_stats', 'TORSO', 'PS', 'PR', 'THRS'):
    assert _v in globals(), f'셀 10 을 먼저 실행해야 한다 ({_v} 없음)'

# ① 학습 경기 크롭에 판독 필터 → 번호 라벨이 있는 판독 가능 크롭만
t0 = time.time()
L_tr = legibility(TR['X'])
tr_idx = np.where((L_tr > 0.5) & (TR['y'] != J.NV))[0]
tr_img = np.ascontiguousarray(TR['X'][tr_idx][:, TORSO[0], TORSO[1]])
tr_lab = [str(int(v)) for v in TR['y'][tr_idx]]
print(f'학습: 판독 가능 번호 크롭 {len(tr_idx)} / 번호 크롭 {int((TR["y"] != J.NV).sum())} ({time.time() - t0:.0f}s)')

va_mask = SE['y'][PS['idx']] != J.NV                      # 선택 경기 판독 가능 '번호' 크롭 (검증)
va_img = np.ascontiguousarray(SE['X'][PS['idx'][va_mask]][:, TORSO[0], TORSO[1]])
va_lab = [str(int(v)) for v in SE['y'][PS['idx'][va_mask]]]

def val_acc(model):
    model.eval()
    g = globals(); old = g['stp']; g['stp'] = model
    try:
        lab, _ = read(va_img)
    finally:
        g['stp'] = old
    return 100 * float(np.mean([a == b for a, b in zip(lab, va_lab)]))

# ② 미세조정 — 저자 코드의 training_step(순열 언어모델 손실)을 그대로 쓰고, Lightning 로깅만 끈다
aug = T.Compose([T.ColorJitter(0.3, 0.3, 0.2), T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1))])
ft = copy.deepcopy(stp).to(dev)
ft.log = lambda *a, **k: None
EPOCHS, BS, LR = 10, 128, 1e-4
opt = torch.optim.AdamW(ft.parameters(), lr=LR, weight_decay=1e-4)
steps = EPOCHS * ((len(tr_idx) + BS - 1) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
best_acc, best_state, log = val_acc(ft), None, []
print(f'에폭 0 (하키 가중치 그대로): 선택 경기 읽기 정확도 {best_acc:.1f}%')
best_state = copy.deepcopy(ft.state_dict())
order = list(range(len(tr_idx)))
for ep in range(1, EPOCHS + 1):
    ft.train(); random.shuffle(order); tot = n = 0
    for i in range(0, len(order), BS):
        b = order[i:i + BS]
        xb = torch.stack([tf(aug(Image.fromarray(tr_img[k]))) for k in b]).to(dev)
        loss = ft.training_step((xb, [tr_lab[k] for k in b]), 0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ft.parameters(), 5.0); opt.step(); sched.step()
        tot += float(loss) * len(b); n += len(b)
    acc = val_acc(ft); log.append(dict(epoch=ep, loss=round(tot / n, 4), val_read_acc=round(acc, 2)))
    print(f'에폭 {ep:2d}  손실 {tot / n:.3f}  선택 경기 읽기 정확도 {acc:.1f}%')
    if acc > best_acc:
        best_acc, best_state = acc, copy.deepcopy(ft.state_dict())
ft.load_state_dict(best_state); ft.eval()
torch.save(best_state, f'{OUT}/parseq_gsr_ft.pt')

# ③ 미세조정 모델로 선택·보고 경기를 다시 읽는다 (판독 필터 결과는 셀 10 그대로)
def reread(d, P, model):
    g = globals(); old = g['stp']; g['stp'] = model
    try:
        lab, pr = read(np.ascontiguousarray(d['X'][P['idx']][:, TORSO[0], TORSO[1]]))
    finally:
        g['stp'] = old
    return dict(L=P['L'], idx=P['idx'], lab=np.array(lab, dtype=object), pr=pr)
PS2, PR2 = reread(SE, PS, ft), reread(RE, PR, ft)

# ④ 평가 — 문턱은 선택 경기에서, 그리고 '정밀도 우선' 고정 문턱 1.0 도 같이 (학습 없이 vs 미세조정)
sel2 = [consolidate(SE, PS2, thr=t) for t in THRS]
best2 = max(sel2, key=lambda r: (r['frame_name_acc'] or -1, r['thr']))
R11 = dict(train_legible=int(len(tr_idx)), epochs=log, best_val_read_acc=round(best_acc, 2),
           crop_report_zeroshot=crop_stats(RE, PR), crop_report_ft=crop_stats(RE, PR2),
           select_sweep_ft=sel2, thr_ft=best2['thr'],
           report_ft_best=consolidate(RE, PR2, thr=best2['thr']),
           report_ft_thr1=consolidate(RE, PR2, thr=1.0),
           report_zeroshot_thr1=consolidate(RE, PR, thr=1.0),
           report_zeroshot_thr03=consolidate(RE, PR, thr=0.3),
           report_ft_offline_paper=consolidate(RE, PR2, roster_mask=False, online=False, thr=1.0))
json.dump(R11, open(f'{OUT}/c5_kosh_ft.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('끝 — 드라이브 c5_runs/c5_kosh_ft.json 저장')
