"""
저장된 결과(frames.jsonl + identity_log.json)와 원본 영상으로, 이름을 '뒤늦게 채워서' 그린 영상(overlay)을 다시 만든다.

왜: run_pipeline.py 는 이름이 확정된 순간부터만 이름을 그린다 (실시간 표시). 확정은 늦게 오는 경우가 많아서
    같은 트랙의 앞 구간은 '?' 로 비어 있다. 한 번 확정된 트랙의 앞 구간에도 이름을 채우면 영상이 훨씬 읽기 쉽다
    (정확도 효과는 c5_replay_identity.backfill / 문서 참고). 이건 실시간이 아니라 '지연 허용' 방식이다.

    --window 0     백필 없음 (run_pipeline 과 같은 실시간 표시)
    --window 75    3초 지연 (25fps 기준 75프레임 앞까지 채움)
    --window 250   10초 지연
    --window all   영상 전체를 본 뒤 (오프라인)

    python c5/c5_render_names.py --video a.mp4 --run-dir out/ --out out/overlay_bf75.mp4 --window 75
옵션 --mark 를 주면 뒤늦게 채운 이름 끝에 '~' 를 붙여 실시간 이름과 구분해서 보여 준다.
공유 파일(run_pipeline.py, identity/)은 고치지 않는다. 그리는 함수는 run_pipeline.draw 를 그대로 쓴다.
"""
import os, sys, json, argparse

ROOT = os.environ.get('WHO_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


_PRE = ['Mar', 'Kel', 'Lun', 'Bor', 'Sav', 'Dre', 'Tal', 'Ost', 'Fen', 'Ric']
_SUF = ['ano', 'sen', 'ovic', 'ard', 'ini', 'berg', 'ez', 'ow', 'ley', 'ton']


def alias_map(spec):
    """--alias: 화면에 쓰는 이름만 바꾼다 (시스템이 알아낸 것은 그대로 '팀#등번호'). 채점 · 기록 파일은 안 바뀜
      ''          그대로 (left#10)
      'auto'      가상 이름 — 실제 이름이 없는 평가용 SoccerNet 클립을 보기 좋게. 같은 팀 · 같은 번호는 늘 같은 이름,
                  같은 팀 안에서는 번호마다 다른 이름 (음절을 붙여 만든 가상 성씨, 실존 선수 이름을 쓰지 않음)
      파일 경로   {"right#26": "Rossi", ...} JSON (없는 이름은 그대로)
    발표에서 가상 이름을 쓸 때는 '실제 이름이 없는 데이터라 팀#번호 대신 가상 이름을 붙였다'고 밝힐 것"""
    if not spec:
        return lambda nm: nm
    if spec == 'auto':
        def f(nm):
            try:
                tm, num = nm.split('#'); i = (int(num) * 37 + (0 if tm == 'left' else 50)) % 100
            except ValueError:
                return nm
            return _PRE[i // 10] + _SUF[i % 10]
        return f
    table = json.load(open(spec, encoding='utf-8'))
    return lambda nm: table.get(nm, nm)


def _jersey_lookup(roster):
    """원래 이름 → 등번호. '팀#번호' 꼴이면 거기서, 아니면 로스터 JSON(teams[].players[].jersey · display_name)에서"""
    table = {}
    if roster:
        for tm in json.load(open(roster, encoding='utf-8')).get('teams', []):
            for pl in tm.get('players', []):
                if pl.get('display_name') is not None and pl.get('jersey') is not None:
                    table[pl['display_name']] = int(pl['jersey'])

    def f(nm):
        if nm in table:
            return table[nm]
        if '#' in nm and nm.rsplit('#', 1)[1].isdigit():
            return int(nm.rsplit('#', 1)[1])
        return None
    return f


def build_identity(run_dir, window, mark=False, alias='', roster=''):
    """{frame: {track_id: {'player_name', 'identity_status', 'jersey'}}} — 백필 적용 후. alias: alias_map 참고, roster: 등번호 찾기용"""
    from c5_eval_snmot import read_pred
    from c5_replay_identity import backfill
    P = read_pred(os.path.join(run_dir, 'frames.jsonl'))
    B = P if window == 0 else backfill(P, window=None if window < 0 else window)
    out = {}; rename = alias_map(alias); jersey = _jersey_lookup(roster)
    for f, rows in B.items():
        d = {}
        for k, r in enumerate(rows):
            nm = None if r[4] is None else rename(r[4]); jn = None if r[4] is None else jersey(r[4])
            if nm is not None and mark and P[f][k][4] is None:
                nm = nm + '~'
            d[r[5]] = {'player_name': nm, 'identity_status': 'confirmed' if nm is not None else 'pending', 'jersey': jn}
        out[f] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--run-dir', required=True, help='frames.jsonl 과 identity_log.json 이 있는 폴더')
    ap.add_argument('--out', required=True)
    ap.add_argument('--window', default='75', help='0=백필 없음, 정수=그 프레임 수만큼 앞까지, all=전체')
    ap.add_argument('--mark', action='store_true', help='뒤늦게 채운 이름 끝에 ~ 표시')
    ap.add_argument('--number', action='store_true', help="game 스타일: 이름 앞에 등번호 (예: '#26 Kelovic'). 번호는 '팀#번호' 이름이나 --roster 에서")
    ap.add_argument('--roster', default='', help='--number 용 로스터 JSON (실제 경기 데모: 이름 → 등번호)')
    ap.add_argument('--ball-box', action='store_true', help='game 스타일: 공에 노란 상자 (화면에 표시하는 공만, shown=False 는 안 그림)')
    ap.add_argument('--alias', default='', help="화면 이름만 바꿈: 'auto' = 가상 이름 (실제 이름이 없는 평가용 클립용), JSON 파일 = {\"right#26\": \"Rossi\"}. 비우면 그대로")
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--board', default='', help="game 스타일 왼쪽 위 팀 이름 상자 (예: 'LIV  RMA'). 비우면 안 그림")
    ap.add_argument('--style', choices=['debug', 'demo', 'owner', 'game'], default='debug', help='debug = run_pipeline 과 같은 그림(#추적번호 이름|?), demo = 발표용: 이름만, 모르는 선수는 박스만, '
                    'owner = 문제 정의 그대로: 공 가진 선수의 이름만 (위쪽 자막 + 노란 박스), 다른 선수는 팀 색 박스만, '
                    'game = 축구 게임 화면처럼: 공 가진 선수 발밑 고리 + 머리 위 이름만, 다른 표시 없음 (발표용 최종 화면)')
    a = ap.parse_args()
    window = -1 if a.window == 'all' else int(a.window)
    import cv2
    from run_pipeline import draw
    ident = build_identity(a.run_dir, window, a.mark, a.alias, a.roster)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    vw = None
    n = 0
    for line in open(os.path.join(a.run_dir, 'frames.jsonl'), encoding='utf-8'):
        res = json.loads(line)
        ok, img = cap.read()
        if not ok:
            break
        res['identity'] = {int(k): v for k, v in ident.get(int(res['frame_num']), {}).items()}
        if vw is None:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (img.shape[1], img.shape[0]))
        label = 'realtime' if window == 0 else ('offline' if window < 0 else f'{window / fps:.0f}s delay')
        if a.style == 'debug':
            frame = _with_label(draw(img, res), f'names: {label}')
        elif a.style == 'owner':
            frame = draw_owner(img, res, label)
        elif a.style == 'game':
            frame = draw_game(img, res, a.board, number=a.number, ball_box=a.ball_box)
        else:
            frame = draw_demo(img, res, label)
        vw.write(frame)
        n += 1
        if a.max_frames and n >= a.max_frames:
            break
    if vw:
        vw.release()
    print(f'완료: {n} frames → {a.out}')


def draw_demo(img, res, mode=''):
    """발표용 그림: 팀 색 얇은 박스 + 이름(확정된 선수만), 공 소유자는 노란 굵은 박스, 공은 노란 원 (shown=False 면 안 그림)"""
    import cv2
    from run_pipeline import TEAM_BGR
    b = res.get('ball') or None
    owner = b.get('owner_track_id') if b else None
    H, W = img.shape[:2]; sc = max(0.55, W / 2600); th = max(1, int(round(W / 960)))
    for t in res.get('tracks', []):
        x1, y1, x2, y2 = map(int, t['bbox']); col = TEAM_BGR.get(t.get('team_color'), (110, 110, 110))
        own = t['track_id'] == owner
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255) if own else col, 3 * th if own else th)
        idn = res.get('identity', {}).get(t['track_id'], {})
        name = idn.get('player_name') if idn.get('identity_status') == 'confirmed' else None
        if name:
            (tw, tht), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
            cv2.rectangle(img, (x1, y1 - tht - 8), (x1 + tw + 6, y1), col, -1)
            cv2.putText(img, name, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2)
    if b and b.get('shown', True):
        cv2.circle(img, (int(b['cx']), int(b['cy'])), 14, (0, 255, 255), 2)
    if mode:
        cv2.putText(img, f'names: {mode}', (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def draw_owner(img, res, mode=''):
    """문제 정의 그대로의 화면 (11/16): 공 가진 선수의 이름만 보여 준다. misc/e2e_owner_name.py 가 채점하는 것이 이 화면이다.
    위쪽 가운데 자막 'BALL: 이름' (소유자는 있는데 이름이 아직 없으면 'BALL: ?', 소유자가 없으면 자막 없음),
    소유자는 노란 굵은 박스 + 이름, 다른 선수는 팀 색 얇은 박스만 (이름은 안에서 계속 읽지만 화면에는 안 띄움)"""
    import cv2
    from run_pipeline import TEAM_BGR
    b = res.get('ball') or None
    owner = b.get('owner_track_id') if b else None
    H, W = img.shape[:2]; sc = max(0.55, W / 2600); th = max(1, int(round(W / 960)))
    name = None
    for t in res.get('tracks', []):
        if t['track_id'] == owner:
            continue
        x1, y1, x2, y2 = map(int, t['bbox'])
        cv2.rectangle(img, (x1, y1), (x2, y2), TEAM_BGR.get(t.get('team_color'), (110, 110, 110)), th)
    for t in res.get('tracks', []):                     # 소유자는 맨 위에 그림
        if t['track_id'] != owner:
            continue
        x1, y1, x2, y2 = map(int, t['bbox'])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 3 * th)
        idn = res.get('identity', {}).get(t['track_id'], {})
        name = idn.get('player_name') if idn.get('identity_status') == 'confirmed' else None
        tag = name or '?'
        (tw, tht), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
        cv2.rectangle(img, (x1, y1 - tht - 8), (x1 + tw + 6, y1), (0, 200, 255), -1)
        cv2.putText(img, tag, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 2)
    if b and b.get('shown', True):
        cv2.circle(img, (int(b['cx']), int(b['cy'])), 14, (0, 255, 255), 2)
    if owner is not None:
        cap = f'BALL: {name or "?"}'; cs = sc * 1.8
        (tw, tht), _ = cv2.getTextSize(cap, cv2.FONT_HERSHEY_SIMPLEX, cs, 3)
        x0 = (W - tw) // 2; y0 = int(tht + 24)
        ov = img.copy(); cv2.rectangle(ov, (x0 - 16, 8), (x0 + tw + 16, y0 + 14), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
        cv2.putText(img, cap, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, cs, (0, 255, 255) if name else (200, 200, 200), 3)
    if mode:
        cv2.putText(img, f'names: {mode}', (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def _outlined(img, text, org, sc, th, color=(255, 255, 255)):
    import cv2
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, sc, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, sc, color, th, cv2.LINE_AA)


def draw_game(img, res, board='', number=False, ball_box=False):
    """발표용 최종 화면 (11/16, 사용자가 보여 준 축구 게임 화면을 참고): 공 가진 선수에게만 발밑 고리 + 머리 위 이름.
    다른 선수 · 공 · 번호 표시는 없다. 이름이 아직 없으면 고리만 (이름 대신 '?' 를 띄우지 않음 — 정직한 채점용 화면은 owner 스타일).
    board 를 주면 왼쪽 위에 팀 이름 상자 (점수 · 시간은 시스템이 모르므로 안 그림). 글자는 OpenCV 라 영문만
    number: 이름 앞에 등번호 ('#26 Kelovic'), ball_box: 화면에 표시하는 공에 노란 상자 (공 크기는 출력에 없어서 화면 폭 기준 고정 크기)"""
    import cv2
    b = res.get('ball') or None
    owner = b.get('owner_track_id') if b else None
    H, W = img.shape[:2]
    if board:
        sc = W / 1500; th = max(1, int(round(W / 900)))
        (tw, tht), _ = cv2.getTextSize(board, cv2.FONT_HERSHEY_DUPLEX, sc, th)
        x0, y0 = int(W * 0.025), int(H * 0.03)
        ov = img.copy(); cv2.rectangle(ov, (x0, y0), (x0 + tw + 24, y0 + tht + 20), (40, 30, 30), -1)
        cv2.addWeighted(ov, 0.7, img, 0.3, 0, img)
        cv2.putText(img, board, (x0 + 12, y0 + tht + 10), cv2.FONT_HERSHEY_DUPLEX, sc, (255, 255, 255), th, cv2.LINE_AA)
    for t in res.get('tracks', []):
        if t['track_id'] != owner:
            continue
        x1, y1, x2, y2 = map(int, t['bbox']); w, h = max(x2 - x1, 1), max(y2 - y1, 1); cx = (x1 + x2) // 2
        ring = (180, 230, 90)                                   # 민트색 (BGR)
        ax = (max(int(w * 0.9), 10), max(int(w * 0.32), 4)); lw = max(2, int(round(h / 40)))
        cv2.ellipse(img, (cx, y2), ax, 0, 0, 360, ring, lw, cv2.LINE_AA)
        idn = res.get('identity', {}).get(t['track_id'], {})
        name = idn.get('player_name') if idn.get('identity_status') == 'confirmed' else None
        if name and number and idn.get('jersey') is not None:
            name = f"#{idn['jersey']} {name}"
        if name:
            sc = max(0.45, min(1.2, h / 110)); th = max(1, int(round(sc * 1.6)))
            (tw, tht), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, sc, th)
            _outlined(img, name, (cx - tw // 2, y1 - int(h * 0.12)), sc, th)
    if ball_box and b and b.get('shown', True):
        r = max(7, int(W / 160)); bx, by = int(b['cx']), int(b['cy'])
        cv2.rectangle(img, (bx - r, by - r), (bx + r, by + r), (0, 0, 0), max(2, int(W / 640)) + 2, cv2.LINE_AA)
        cv2.rectangle(img, (bx - r, by - r), (bx + r, by + r), (0, 255, 255), max(2, int(W / 640)), cv2.LINE_AA)
    return img


def _with_label(img, text):
    import cv2
    cv2.putText(img, text, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return img


if __name__ == '__main__':
    main()
