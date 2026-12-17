"""
C5 이름 정확도 — SoccerNet-Tracking 위에서 파이프라인(run_pipeline.py + identity)을 그대로 돌려 잰다 (Colab용).

왜: 민수의 11/12 숫자(개발용 34 · game 11)는 GSR 데이터이고 측정 스크립트가 저장소에 없다.
    C1~C3 를 잰 SoccerNet 평가용 29개(SNMOT-116~150, 6개 제외)와 같은 데이터에서 재면
    "추적이 좋아지면 이름도 좋아지나"를 한 줄로 이을 수 있다. (GSR 숫자와 직접 비교는 불가)

지표 (민수 정의와 같게)
  정확도 = 정답 선수가 나온 프레임 중 맞는 이름이 떠 있는 비율   (확정 전·모름·검출 못함 = 틀림)
  정밀도 = 이름을 띄운 프레임 중 맞은 비율
  정답   = gameinfo.ini 의 (팀, 등번호). 이름은 '팀#번호'(예: left#10)라서 같은 번호가 두 팀에 있어도 팀까지 맞아야 맞음.
  선수 짝짓기 = 정답 박스와 예측 박스 IoU >= 0.5, 한 프레임 안에서 헝가리안.
  신뢰구간 = 시퀀스 단위 부트스트랩 (프레임이 아니라 시퀀스를 뽑는다: 같은 시퀀스의 프레임은 독립이 아님)

로스터: 시퀀스마다 gameinfo 의 (팀, 등번호) 를 모아 WHO_ROSTER JSON 으로 만든다 (실제 시스템의 라인업 입력과 같은 역할).
        로스터에는 번호가 있는 선수·골키퍼만 들어간다. 번호가 안 적힌 선수는 평가에서 뺀다.
"""
import os, re, json, sys, subprocess, zipfile, time
import numpy as np

EVAL = [f'SNMOT-{n}' for n in range(116, 151) if n not in (118, 132, 140, 141, 142, 148)]
TUNE = [f'SNMOT-{n}' for n in range(187, 201)]       # 설정 고르기용 (EVAL 과 안 겹치는 test.zip 시퀀스). 값은 여기서 고르고 EVAL 로 확인


def existing(seqs, test_zip):
    """test.zip 에 gameinfo 가 있는 시퀀스만 남김"""
    names = zipfile.ZipFile(test_zip).namelist()
    return [s for s in seqs if any(f'/{s}/gameinfo.ini' in n for n in names)]


# ───────────────────────────────────────────── 정답 읽기
def parse_gameinfo(text):
    """{tracklet_id: (역할, 팀 or None, 번호 or None)}.  한 줄 예: trackletID_3= player team left;10"""
    out = {}
    for m in re.finditer(r'trackletID_(\d+)\s*=\s*([^;\r\n]*);\s*([^\r\n]*)', text):
        tid, desc, num = int(m.group(1)), m.group(2).strip().lower(), m.group(3).strip()
        role = desc.split()[0] if desc else ''
        team = 'left' if 'left' in desc else ('right' if 'right' in desc else None)
        out[tid] = (role, team, int(num) if num.isdigit() else None)
    return out


def named_tracklets(info):
    """번호가 있는 선수·골키퍼 → {tracklet_id: '팀#번호'}"""
    return {t: f'{tm}#{n}' for t, (role, tm, n) in info.items() if role in ('player', 'goalkeeper') and tm and n is not None}


def roster_json(names):
    teams = {}
    for nm in names.values():
        tm, n = nm.split('#'); teams.setdefault(tm, set()).add(int(n))
    return {'teams': [{'team_id': tm, 'players': [{'jersey': j, 'display_name': f'{tm}#{j}'} for j in sorted(js)]} for tm, js in sorted(teams.items())]}


def read_gt(gt_text, names):
    """{frame: [(x1, y1, x2, y2, 이름), ...]}  (이름이 있는 선수만)"""
    g = {}
    for line in gt_text.splitlines():
        p = line.strip().split(',')
        if len(p) < 6:
            continue
        t = int(float(p[1]))
        if t in names:
            x, y, w, h = map(float, p[2:6])
            g.setdefault(int(float(p[0])), []).append((x, y, x + w, y + h, names[t]))
    return g


# ───────────────────────────────────────────── 예측 읽기 / 점수
def iou_matrix(A, B):
    A = np.asarray(A, float).reshape(-1, 4); B = np.asarray(B, float).reshape(-1, 4)
    ix = np.maximum(0, np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]))
    iy = np.maximum(0, np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]))
    inter = ix * iy
    ua = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ub = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(ua[:, None] + ub[None, :] - inter, 1e-9)


def read_pred(path):
    """frames.jsonl(+ 같은 폴더의 identity_log.json) → {frame: [(x1, y1, x2, y2, 이름 or None, track_id), ...]}.
    run_pipeline.py 는 frames.jsonl 에 identity 를 쓰지 않으므로 이름은 c5_run_with_identity_log.py 가 남긴 identity_log.json 에서 읽는다.
    이름은 status == confirmed 일 때만."""
    lp = os.path.join(os.path.dirname(path), 'identity_log.json')
    log = json.load(open(lp, encoding='utf-8')) if os.path.exists(lp) else {}
    P = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line); fn = int(r['frame_num']); idn = log.get(str(fn)) or r.get('identity') or {}
        rows = []
        for t in r.get('tracks', []):
            d = idn.get(str(t['track_id'])) or idn.get(t['track_id']) or {}
            nm = d.get('player_name') if d.get('identity_status') == 'confirmed' else None
            rows.append((*t['bbox'], nm, t['track_id']))
        P[fn] = rows
    return P


def score_seq(gt, pred, iou_th=0.5):
    """한 시퀀스의 세기: n(정답 선수 프레임 수), named(이름이 떠 있음), correct(맞음), matched(박스가 짝지어짐)"""
    from scipy.optimize import linear_sum_assignment
    n = named = correct = matched = 0
    for f, G in gt.items():
        n += len(G)
        P = pred.get(f, [])
        if not P:
            continue
        M = iou_matrix([g[:4] for g in G], [p[:4] for p in P])
        gi, pi = linear_sum_assignment(-M)
        for a, b in zip(gi, pi):
            if M[a, b] < iou_th:
                continue
            matched += 1
            nm = P[b][4]
            if nm is not None:
                named += 1; correct += (nm == G[a][4])
    return dict(n=n, named=named, correct=correct, matched=matched)


def summarize(per_seq, B=2000, seed=0):
    """per_seq: {seq: score_seq 결과}. 합산 + 시퀀스 부트스트랩 95% 구간"""
    S = list(per_seq.values())
    def agg(rows):
        n = sum(r['n'] for r in rows); nm = sum(r['named'] for r in rows); c = sum(r['correct'] for r in rows); m = sum(r['matched'] for r in rows)
        return dict(acc=100 * c / max(n, 1), prec=100 * c / max(nm, 1), cov=100 * nm / max(n, 1), det=100 * m / max(n, 1), n=n)
    tot = agg(S); rng = np.random.RandomState(seed); bs = []
    for _ in range(B):
        bs.append(agg([S[i] for i in rng.randint(0, len(S), len(S))]))
    ci = {k: (float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))) for k in ('acc', 'prec', 'cov')}
    return tot, ci


def paired_diff(a, b, key='acc', B=2000, seed=0):
    """같은 시퀀스에서 b - a 의 시퀀스 부트스트랩 구간 (두 설정 비교용). a, b = {seq: score_seq}"""
    seqs = sorted(set(a) & set(b)); rng = np.random.RandomState(seed)
    def val(rows):
        n = sum(r['n'] for r in rows); nm = sum(r['named'] for r in rows); c = sum(r['correct'] for r in rows)
        return {'acc': 100 * c / max(n, 1), 'prec': 100 * c / max(nm, 1)}[key]
    d0 = val([b[s] for s in seqs]) - val([a[s] for s in seqs]); ds = []
    for _ in range(B):
        idx = [seqs[i] for i in rng.randint(0, len(seqs), len(seqs))]
        ds.append(val([b[s] for s in idx]) - val([a[s] for s in idx]))
    return d0, (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)))


# ───────────────────────────────────────────── Colab 실행부
def prepare_sequence(seq, test_zip, work, fps=25):
    """test.zip 의 시퀀스 → mp4 + gameinfo/gt 읽기. 반환 (mp4 경로, 이름 dict, gt dict, roster 경로)"""
    os.makedirs(work, exist_ok=True)
    Z = zipfile.ZipFile(test_zip); names_in_zip = Z.namelist()
    base = [n for n in names_in_zip if f'/{seq}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
    info = parse_gameinfo(Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore'))
    nm = named_tracklets(info)
    gt = read_gt(Z.read(base + '/gt/gt.txt').decode(), nm)
    rj = f'{work}/{seq}_roster.json'; json.dump(roster_json(nm), open(rj, 'w'), ensure_ascii=False)
    mp4 = f'{work}/{seq}.mp4'
    if not os.path.exists(mp4):
        img_dir = f'{work}/{seq}_img'; os.makedirs(img_dir, exist_ok=True)
        for n in names_in_zip:
            if f'/{seq}/img1/' in n and n.endswith('.jpg'):
                open(f'{img_dir}/{os.path.basename(n)}', 'wb').write(Z.read(n))
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{img_dir}/%06d.jpg',
                        '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', mp4], check=True)
    return mp4, nm, gt, rj


def run_one(repo, seq, mp4, roster, out, person_w, ball_w, reid_w, extra_args=(), env_extra=None):
    """run_pipeline.py 를 새 프로세스로 (시퀀스 사이에 추적·신원 상태가 섞이지 않게). 이미 있으면 건너뜀"""
    fj = f'{out}/frames.jsonl'
    if os.path.isfile(fj) and os.path.isfile(f'{out}/identity_log.json') and sum(1 for _ in open(fj)) >= 700:
        return fj
    env = dict(os.environ, WHO_ROSTER=roster, **(env_extra or {}))
    cmd = [sys.executable, f'{repo}/c5/c5_run_with_identity_log.py', '--video', mp4, '--person-weights', person_w, '--ball-weights', ball_w,
           '--reid-weights', reid_w, '--out', out, '--no-video', *extra_args]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=repo)
    if r.returncode != 0:
        raise RuntimeError((r.stdout + r.stderr)[-2500:])
    return fj


def evaluate_setting(tag, repo, seqs, test_zip, work, out_root, person_w, ball_w, reid_w, extra_args=(), env_extra=None):
    per = {}; t0 = time.time()
    for s in seqs:
        mp4, nm, gt, rj = prepare_sequence(s, test_zip, work)
        fj = run_one(repo, s, mp4, rj, f'{out_root}/{tag}/{s}', person_w, ball_w, reid_w, extra_args, env_extra)
        per[s] = score_seq(gt, read_pred(fj))
        r = per[s]; print(f'{tag} {s}: 정답 {r["n"]:5d}  검출짝 {100*r["matched"]/max(r["n"],1):5.1f}%  이름 {100*r["named"]/max(r["n"],1):5.1f}%  맞음 {100*r["correct"]/max(r["n"],1):5.1f}%  ({time.time()-t0:.0f}s)', flush=True)
    json.dump(per, open(f'{out_root}/{tag}_per_seq.json', 'w'))
    return per


# ───────────────────────────────────────────── 어디서 잃는지 쪼개기 (모델 불필요, 저장된 결과만 읽음)
def breakdown_seq(gt, pred, iou_th=0.5):
    """정답 선수 프레임 하나하나를 한 가지로 분류. 반환 Counter
      no_box        예측 박스가 안 짝지어짐 (검출·추적 못함)
      correct       맞는 이름
      wrong_team    같은 번호인데 다른 팀 이름 (팀 대응 실패)
      wrong_num     같은 팀인데 다른 번호 (오독 또는 번호 주인이 바뀜)
      wrong_other   다른 팀·다른 번호
      unnamed_late  이름은 없는데, 이 예측 트랙이 클립 안에서 나중에는 이름을 얻음 (확정이 늦음)
      unnamed_never 이름이 없고 클립 끝까지 이름을 못 얻는 트랙 (못 읽음/확정 못함)"""
    from collections import Counter
    from scipy.optimize import linear_sum_assignment
    ever = set()                                         # 한 번이라도 이름이 붙은 예측 트랙
    for rows in pred.values():
        for r in rows:
            if r[4] is not None:
                ever.add(r[5])
    C = Counter()
    for f, G in gt.items():
        P = pred.get(f, [])
        if not P:
            C['no_box'] += len(G); continue
        M = iou_matrix([g[:4] for g in G], [p[:4] for p in P])
        gi, pi = linear_sum_assignment(-M); hit = {}
        for a, b in zip(gi, pi):
            if M[a, b] >= iou_th:
                hit[a] = b
        for a, g in enumerate(G):
            if a not in hit:
                C['no_box'] += 1; continue
            p = P[hit[a]]; nm = p[4]
            if nm is None:
                C['unnamed_late' if p[5] in ever else 'unnamed_never'] += 1
            elif nm == g[4]:
                C['correct'] += 1
            else:
                gt_team, gt_num = g[4].split('#'); pt, pn = nm.split('#')
                C['wrong_team' if pn == gt_num else ('wrong_num' if pt == gt_team else 'wrong_other')] += 1
    return C


def breakdown_setting(tag, seqs, test_zip, out_root, work='/content/c5_work'):
    """이미 돌려 둔 out_root/tag/<시퀀스>/ 결과로 전체 분류 비율을 낸다 (모델 안 돌림)"""
    from collections import Counter
    tot = Counter(); Z = zipfile.ZipFile(test_zip); zn = Z.namelist()
    for s in seqs:
        fj = f'{out_root}/{tag}/{s}/frames.jsonl'
        if not os.path.exists(fj):
            continue
        base = [n for n in zn if f'/{s}/gameinfo.ini' in n][0].rsplit('/', 1)[0]
        nm = named_tracklets(parse_gameinfo(Z.read(base + '/gameinfo.ini').decode('utf-8', 'ignore')))
        tot.update(breakdown_seq(read_gt(Z.read(base + '/gt/gt.txt').decode(), nm), read_pred(fj)))
    n = sum(tot.values())
    order = ['correct', 'wrong_num', 'wrong_team', 'wrong_other', 'unnamed_late', 'unnamed_never', 'no_box']
    for k in order:
        print(f'  {k:14s}{tot[k]:8d}  {100 * tot[k] / max(n, 1):5.1f}%')
    return tot
