"""
C3 ID 재연결 (위치 기반, 인과적)
  규칙 (2026-10-14 문서 기준으로 재작성):
   - 새 트랙(처음 보는 raw id)의 첫 박스가, 최근 T프레임 이내에 끊긴 트랙의
     '마지막 위치 + 속도 × min(끊긴 프레임 수, 15)' 근처에 있으면 같은 ID로 연결
   - 게이트 반지름 = 끊긴 트랙의 박스 높이 × (a + 0.05 × 끊긴 프레임 수)
   - 색 조건은 쓰지 않음 (넣으면 오히려 나빠짐)
   - 새 트랙이 생기는 시점까지의 정보만 쓰므로 실시간 적용 가능. 검출 박스는 그대로, ID만 바꿈.
  운용값: T=90, a=1 (TUNE=SNMOT-187~200에서 선택)
  기대 성능(EVAL 35, 원본 구현): IDF1 57.56→60.30, IDSW 3202→2976 (−7.1%)
  사용 중인 id 보호(protect_live, 2026-11-02): 같은 프레임에서 새 트랙이 기존 선수보다 먼저 처리되면 기존 선수의 id를 가져가 버리는 문제를 막음.
    49 시퀀스, BoT-SORT 원본에서 시작, 간이 IDF1: BoT-SORT만 56.53, 이 재연결(다시 짠 버전) 59.46, + 보호 60.26 (ID 바뀜 4,377→4,261, 빼앗긴 횟수 542→267).
    amb_ratio(1등·2등 후보가 비슷하면 연결 안 함)는 1.5에서 오히려 나빠짐(58.86)이라 기본 끔.
  ※ 원본 코드가 남아 있지 않아 문서의 설명대로 다시 짠 버전. 속도 추정(최근 5프레임 평균) 등
    세부는 원본과 다를 수 있으므로 evaluate_hota로 위 수치를 재확인할 것.
"""
import numpy as np


class Relinker:
    """한 프레임씩 받는 스트리밍 버전. update(frame, raw_id, x, y, w, h) -> 최종 id (실시간 사용 가능)"""

    def __init__(self, T=90, a=1.0, max_gap_extrap=15, vel_win=5, point='center', protect_live=True, amb_ratio=None):
        self.T, self.a, self.mg, self.vw, self.point = T, a, max_gap_extrap, vel_win, point
        self.protect_live, self.amb_ratio = protect_live, amb_ratio     # protect_live: 이번 프레임에 이미 살아 있는 선수의 id는 새 트랙이 못 가져감 / amb_ratio: 1등과 2등 후보가 비슷하면(거리비 < amb_ratio) 이어붙이지 않음
        self.alias = {}; self.seen = set(); self.trk = {}
        self._live = set(); self.steals = 0
        self.next_id = 1_000_000_000      # 충돌 시 새로 줄 id (raw id = 번호+컷횟수×100000 와 안 겹치게 아주 큰 값에서 시작. 예전 100만은 컷 10번 뒤 raw id와 겹칠 수 있었음)

    def begin_frame(self, raws):
        """프레임의 raw id 목록을 먼저 알려 주면(protect_live), 이미 이어붙은 id를 가진 raw의 id를 '사용 중'으로 보호한다."""
        active = sorted({int(raw) for raw in raws})
        by_final = {}
        for raw in active:
            if raw in self.alias:
                by_final.setdefault(self.alias[raw], []).append(raw)
        self._live = set(by_final)
        for fid, aliases in by_final.items():
            if len(aliases) < 2:
                continue
            track = self.trk.get(fid)
            last_owner = track['owner'] if track is not None else None
            keeper = last_owner if last_owner in aliases else aliases[0]
            for raw in aliases:
                if raw != keeper:
                    self.alias[raw] = self.next_id
                    self.next_id += 1
                    self.steals += 1
                    self._live.add(self.alias[raw])

    def update(self, f, raw, x, y, w, h, ok=None):
        """ok(끊긴 트랙의 id) -> bool: 주면 False인 끊긴 트랙과는 이어붙이지 않는다 (예: 팀이 다르면 금지)"""
        f, raw = int(f), int(raw)
        cx, cy = x + w / 2, (y + h if self.point == 'foot' else y + h / 2)
        if raw not in self.seen:
            self.seen.add(raw)
            best, bd = None, 1.0; cands = []
            for fid in [k for k, t in self.trk.items() if f - t['last_f'] > self.T]:      # T프레임 넘게 끊긴 트랙은 더 못 쓰므로 지움(45분 영상에서 느려지는 것 방지)
                del self.trk[fid]
            for fid, t in self.trk.items():
                gap = f - t['last_f']
                if gap < 1 or gap > self.T:
                    continue
                if ok is not None and not ok(fid):
                    continue
                if self.protect_live and fid in self._live:
                    continue
                hist = t['hist'][-self.vw:]
                if len(hist) >= 2:
                    df = hist[-1][0] - hist[0][0]
                    v = ((hist[-1][1] - hist[0][1]) / df, (hist[-1][2] - hist[0][2]) / df) if df > 0 else (0.0, 0.0)
                else:
                    v = (0.0, 0.0)
                g = min(gap, self.mg)
                px, py = hist[-1][1] + v[0] * g, hist[-1][2] + v[1] * g
                r = t['h'] * (self.a + 0.05 * gap)
                d = np.hypot(cx - px, cy - py) / r if r > 0 else 9
                if d <= 1.0:
                    cands.append((d, fid))
                if d <= bd:
                    best, bd = fid, d
            if self.amb_ratio and best is not None and len(cands) > 1:
                second = min(d for d, fid in cands if fid != best)
                if second < self.amb_ratio * max(bd, 1e-9):             # 1등과 2등이 비슷하면 잘못 붙일 위험이 커서 이어붙이지 않음
                    best = None
            self.alias[raw] = best if best is not None else raw
        fid = self.alias[raw]
        t0 = self.trk.get(fid)
        if t0 is not None and t0['last_f'] == f and t0['owner'] != raw:
            # 같은 프레임에 다른 raw id가 이미 이 id를 쓰는 중 (끊겼던 원래 트랙이 돌아온 경우)
            fid = self.alias[raw] = self.next_id; self.next_id += 1; self.steals += 1
        t = self.trk.setdefault(fid, dict(last_f=f, hist=[], h=h, owner=raw))
        t['last_f'] = f; t['h'] = h; t['owner'] = raw; t['hist'].append((f, cx, cy))
        if len(t['hist']) > 30:
            t['hist'] = t['hist'][-30:]
        return fid


def relink(rows, T=90, a=1.0, max_gap_extrap=15, vel_win=5, point='center', protect_live=True, amb_ratio=None):
    """rows: array [frame, tid, x, y, w, h, ...] (MOT xywh). 반환: 같은 형식, tid만 바뀐 새 array
    point: 'center'(박스 중심) 또는 'foot'(아래쪽 중앙, 발 위치) — 위치 비교에 쓰는 점"""
    rows = np.asarray(rows, dtype=float)
    if len(rows) == 0:
        return rows.copy()
    order = np.argsort(rows[:, 0], kind='stable')
    out = rows.copy()
    rl = Relinker(T, a, max_gap_extrap, vel_win, point, protect_live, amb_ratio)
    rl.next_id = int(rows[:, 1].max()) + 1
    raws_of = {}
    if protect_live:
        for r in rows:
            raws_of.setdefault(int(r[0]), []).append(int(r[1]))
    cur = None
    for i in order:
        if protect_live and int(rows[i, 0]) != cur:
            cur = int(rows[i, 0]); rl.begin_frame(raws_of[cur])
        out[i, 1] = rl.update(rows[i, 0], rows[i, 1], *rows[i, 2:6])
    relink.last_steals = rl.steals                                      # 마지막 호출에서 '살아 있는 선수의 id를 다른 트랙이 먼저 가져간' 횟수
    return out


def relink_file(src_txt, dst_txt, **kw):
    """MOT txt(frame,id,x,y,w,h,conf,...) 파일 하나를 읽어 재연결해서 저장"""
    import os
    raw = [l.strip().split(',') for l in open(src_txt) if l.strip()]
    if not raw:
        open(dst_txt, 'w').close(); return
    arr = np.array([[float(v) for v in r] for r in raw])
    new = relink(arr, **kw)
    os.makedirs(os.path.dirname(dst_txt), exist_ok=True)
    with open(dst_txt, 'w') as f:
        for r in new:
            f.write(f'{int(r[0])},{int(r[1])},{r[2]:.6f},{r[3]:.6f},{r[4]:.6f},{r[5]:.6f},' + ','.join(f'{v:g}' for v in r[6:]) + '\n')
