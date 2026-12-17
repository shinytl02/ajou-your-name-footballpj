# Vision → Identity 인터페이스

프레임마다 JSON 한 줄. (민수 저장소 `docs/interface.md`와 동일 형식)

```json
{"frame_num": 123,
 "tracks": [{"track_id": 7, "bbox": [x1, y1, x2, y2], "team_color": "left", "confidence": 0.91}],
 "ball": {"cx": 640.0, "cy": 360.0, "conf": 0.8, "owner_track_id": 7}}
```
`ball`은 Vision 쪽이 추가하는 필드(없으면 null).
`--c4-ball internal`이면 화면에 공을 표시하지 않는 프레임에도 소유자를 알리려고 `ball`을 남기고 `"shown": false, "conf": 0.0`을 붙인다 (그 프레임에는 공 원을 그리지 않는다).
`--smooth-k k`(k > 0, 11/16부터 기본 3)이면 `tracks`의 `bbox`가 앞뒤 k프레임으로 다듬은 박스이고, 줄이 k프레임 늦게 써진다 (`frame_num`은 그대로). 신원(identify)은 다듬기 전 박스로 그 프레임에 이미 불린다.

# Identity → 오버레이
```json
{"track_id": 7, "player_name": "홍길동", "identity_status": "confirmed|uncertain|pending", "vote_count": 5}
```
- 모르면 이름 대신 "?" 표시 (틀린 이름보다 모름이 낫다).
