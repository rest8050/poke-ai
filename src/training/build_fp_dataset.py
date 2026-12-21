"""
Foul Play(탐색 봇) 대전 기록 → 증류 학습 데이터 (train_fp_distill.py 입력).

입력
  --decisions  Foul Play가 남긴 결정 JSONL (foul-play repo의 fp/decision_log.py, 환경변수 FP_DECISION_LOG)
               start(팀 전체) / decision(전체 탐색 분포) / end(승자) / protocol(자기 시점 공개 로그) 레코드
               (자가대전은 양쪽 컨테이너 dec 파일에 같은 배틀 태그가 나오므로 파일 단위로 구분해서 따로 처리 — 한쪽으로 덮이지 않음)
처리
  프로토콜을 Foul Play 쪽 시점으로 재생하되, 내 팀 정보는 사후 추정이 아니라 Foul Play가 실제로 쓴 팀(start 레코드)으로 채움
  → 실시간 인코더와 같은 완전한 내 팀 정보. 결정 지점(턴 시작/기절 후 교체)마다 Foul Play의 탐색 분포를 22칸 행동 분포로 변환
출력 npz: OBS_KEYS + action_mask + target(22) + value_target, teacher_value(탐색이 본 이 쪽 승률 0~1, 결정마다), lens(배틀별 길이), outcome
  배틀별: game(같은 판의 양쪽 시점이 같은 번호, 이 파일 안에서만 유일), opp_true [6,17](상대 팀의 실제 세트: 반대편 시점 첫 턴의 my_team_cat 11칸 + 실제 능력치 hp..spe),
  opp_true_ok(반대편 기록이 입력에 있었는가), enc_version(인코더 버전, tensor_encoder.ENC_VERSION)

재생 중 events.py 추적기가 예외를 내면 그 배틀은 이후 상태가 어긋나므로 버리고 통계에 세며, 버려진 배틀이 1%를 넘으면 빌드를 실패시킴

사용: python src/training/build_fp_dataset.py --decisions "data/fp_selfplay/ms050/dec_*.jsonl" --out data/fp_selfplay/ms050/fp_data.npz
"""
import sys
import os
_current_dir = os.path.dirname(os.path.abspath(__file__))
while _current_dir != os.path.dirname(_current_dir):
    if os.path.exists(os.path.join(_current_dir, "data", "vocab.json")):
        if _current_dir not in sys.path:
            sys.path.insert(0, _current_dir)
        break
    _current_dir = os.path.dirname(_current_dir)
import argparse
import glob
import gzip
import json
import multiprocessing as mp
from collections import Counter, defaultdict

import numpy as np
from poke_env.battle import Battle

import src.core.events as events
from src.core.tensor_encoder import ENC_VERSION, NUM_BASE_STATS
from src.core.events import to_id
from src.training.replay_dataset import MOVE_ID, OBS_KEYS, _LOGGER, _capture, _opp_actions, _preview_mon, legal_from_request

GAMMA = 0.995
KEEP_RATIO = 0.2     # 탐색 분포에서 최고 확률의 이 비율 이상만 목표로 (방문이 극히 적은 꼬리만 제거, 0이면 원본 분포 전체). tools/teacher_ceiling.py가 같은 값을 씀
MIN_MATCHED = 0.6    # 탐색 분포 중 우리 행동 칸에 매칭돼야 하는 최소 질량 비율
WORKERS = 8          # 배틀별 재생 병렬 프로세스 수
MAX_TRACKER_FAIL = 0.01   # 추적기 예외로 버린 배틀이 전체의 이 비율을 넘으면 빌드 실패


def load_jsonl(pattern):
    """pattern: 콤마로 여러 glob 패턴 지정 가능 (train_fp_distill.py --data와 동일한 규칙)"""
    paths = sorted({p for pat in pattern.split(",") for p in glob.glob(pat.strip()) + glob.glob(pat.strip() + ".gz")})   # 압축한 원본(.jsonl.gz)도 같은 패턴으로 읽음
    for path in paths:
        with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r["_src"] = path  # 자가대전은 양쪽 컨테이너가 같은 배틀 태그를 쓰므로 파일로 구분
                    yield r


def _num(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


STAT_KEYS = ["hp", "atk", "def", "spa", "spd", "spe"]


def team_info(team):
    """Foul Play 팀 dict(자기 팀, Showdown 형식 nature/evs/ivs 포함) → _preview_mon이 쓰는 dict.
    노력치/성격까지 넣어 종족값 대신 실제 능력치를 인코더에 줌 (내 팀만; export 생략 시 EV=0/IV=31이 Showdown 기본값)"""
    return {to_id(m["species"]): {
        "moves": [to_id(x) for x in m["moves"]], "item": to_id(m["item"]) or None,
        "ability": to_id(m["ability"]) or None, "tera": to_id(m["tera_type"]) or None,
        "nature": to_id(m.get("nature")) or "serious", "level": _num(m.get("level"), 100),
        "evs": [_num((m.get("evs") or {}).get(k), 0) for k in STAT_KEYS],
        "ivs": [_num((m.get("ivs") or {}).get(k), 31) for k in STAT_KEYS],
    } for m in team}


def _choice_index(choice, moves, team):
    """'기술' | '기술-tera' | 'switch 종' → 22칸 행동 인덱스 (매칭 안 되면 None)"""
    if choice.startswith("switch "):
        sp = to_id(choice[len("switch "):])
        k = next((k for k, s in enumerate(team) if s == sp), None)
        if k is None:       # 폼이 바뀐 이름(예: 오거폰 테라 폼 'ogerpontealtera')은 접두사로 매칭 (한 팀에 같은 종은 하나)
            k = next((k for k, s in enumerate(team) if s and (s.startswith(sp) or sp.startswith(s))), None)
        return None if k is None else 8 + k
    tera = choice.endswith("-tera")
    mid = to_id(choice.removesuffix("-tera").removesuffix("-mega"))
    return next((i + (4 if tera else 0) for i, m in enumerate(moves) if m == mid), None)


CONSTRAINT_ITEMS = {"choicescarf", "choiceband", "choicespecs", "assaultvest"}       # 기술 선택을 제한하는 도구
CONSTRAINT_EFFECTS = {"TAUNT", "ENCORE", "DISABLE", "TORMENT", "IMPRISON", "HEAL_BLOCK", "THROAT_CHOP", "LOCKED_MOVE"}


def legal_from_options(r, state):
    """결정 기록의 옵션 목록(Foul Play가 서버 요청에서 얻은 실제 합법 행동, 모든 세계의 합집합) -> (22칸 합법 마스크, 매칭 실패한 옵션 이름들).
    옵션이 없으면 (None, [])"""
    names = {o[0] for w in (r.get("worlds") or []) for o in w.get("o", [])}
    if not names:
        return None, []
    moves, team = [to_id(m) for m in state["moves"]], [to_id(x) for x in state["team_species"]]
    legal, bad = np.zeros(22, bool), []
    for n in sorted(names):
        i = _choice_index(n, moves, team)
        if i is None:
            bad.append(n)
        else:
            legal[i] = True
    return legal, bad


def to_target(state, policy, keep_ratio, choice=None):
    """[(선택, 가중치)] → (22칸 분포, 매칭된 질량 비율, 실제로 둔 수의 인덱스). 선택: '기술', '기술-tera', 'switch 종'.
    keep_ratio: 최고 가중치의 이 비율 이상만 남김. 기본 0.2 = 방문이 극히 적은 꼬리만 제거, 0이면 전체 탐색 분포 그대로
    (Foul Play가 실제로 두는 규칙은 0.75지만, 그대로 쓰면 지식이 아니라 그 선택 절차까지 모방하게 됨)
    choice: 그 턴에 Foul Play가 실제로 둔 수(정책 그라디언트용 action_taken) — 없으면 None 반환"""
    best = max(w for _, w in policy)
    policy = [(c, w) for c, w in policy if w >= keep_ratio * best]
    t = np.zeros(22, np.float32)
    moves, team = [to_id(m) for m in state["moves"]], [to_id(s) for s in state["team_species"]]
    total = sum(w for _, w in policy) or 1.0
    for c, w in policy:
        idx = _choice_index(c, moves, team)
        if idx is not None and state["mask"][idx]:
            t[idx] += w
    s = float(t.sum())
    action_idx = _choice_index(choice, moves, team) if choice is not None else None
    if action_idx is not None and not state["mask"][action_idx]:
        action_idx = None
    return (t / s if s > 0 else None), s / total, action_idx


def _apply_request(st, req, kind):
    """상태의 행동 마스크를 서버 요청 기반 순수 합법 마스크로 교체 (못 만들면 규칙 마스크 유지)"""
    ids = [to_id(x) for x in st["moves"]]
    m = legal_from_request(req, ids, st["team_species"], kind)
    if m is not None and m.any():
        st["mask"], st["mask_src"] = m, "request"
        if kind == "turn":      # PP가 바닥난 기술 슬롯 (마스크 점검에서 "제약 없는 상태"의 정당한 예외)
            empty = {to_id(x.get("id") or x.get("move")) for x in req["active"][0].get("moves", []) if x.get("pp", 1) == 0}
            st["pp_empty"] = np.array([i in empty for i in ids] + [False] * (4 - len(ids)))


def _own_request(s, side):
    """|request| 줄 -> 이 쪽(side)의 요청 dict. 깨진 줄이거나 상대 쪽 요청(다른 컨테이너 기록으로 대신 재생할 때)이면 None"""
    try:
        req = json.loads("|".join(s[2:]))
    except ValueError:
        return None
    return req if (req.get("side") or {}).get("id") in (None, side) else None


def _needs_switch(req):
    """강제 교체 요청인가 (기절 후, 피벗 기술, 탈출버튼 등. 상대만 교체할 때 오는 wait 요청은 아님)"""
    return any(req.get("forceSwitch") or []) and not req.get("wait")


def replay_states(protocol, side, name, team):
    """Foul Play 시점으로 재생해 결정 지점의 상태들 [(상태, 게임 턴, 종류 0=턴 1=강제 교체)] (재생 순서 = 실전에서 결정을 내리는 순서)
    강제 교체는 이 쪽의 forceSwitch 요청이 온 시점에 캡처: 기절 후 교체뿐 아니라 유턴·볼트체인지 같은 피벗 교체도 잡히고,
    양쪽이 동시에 쓰러진 턴에도 교체 줄들보다 앞이라 상대의 새 포켓몬이 아직 안 보임 (결정할 때 Foul Play가 아는 것과 같음).
    이 쪽 요청 기록이 없는 프로토콜은 예전 방식(기절 뒤 내 교체 줄에서 캡처, 피벗 교체는 못 잡음)으로 대신함"""
    lines = [l.split("|") for l in protocol if l.startswith("|") and l != "|"]
    lines = [s for s in lines if len(s) > 1]
    reqs = {i: _own_request(s, side) for i, s in enumerate(lines) if s[1] == "request"}
    by_request = any(r is not None for r in reqs.values())
    info = team_info(team)
    battle = Battle(f"fp-{side}", name, _LOGGER, gen=9)
    states, forced = [], False
    waiting, forced_rqid = None, None      # 서버 요청: 턴 결정의 요청은 |turn| 줄 바로 뒤에 오고, 강제 교체의 요청은 교체 줄들보다 먼저 옴
    for i, s in enumerate(lines):
        ev = s[1]
        if ev == "request":
            req = reqs[i]
            if req is None:
                continue
            if waiting is not None and req.get("active"):
                _apply_request(states[waiting][0], req, "turn")
                waiting = None
            elif _needs_switch(req) and (req.get("rqid") is None or req.get("rqid") != forced_rqid):      # 같은 요청을 다시 보낸 경우는 한 번만
                st = _capture(battle, "forced")
                _apply_request(st, req, "forced")
                act = battle.active_pokemon
                st["pivot"] = bool(act is not None and not act.fainted)       # 기절이 아닌 강제 교체 (피벗 기술, 탈출버튼 등)
                states.append((st, battle.turn, 1))
                forced_rqid = req.get("rqid")
            continue
        own = len(s) > 2 and s[2].startswith(side) and len(s[2]) > 2 and s[2][2] in "abc"
        if not by_request:          # 요청 기록이 없을 때만: 기절 뒤 내 교체 줄에서 캡처
            if own and ev == "switch" and forced:
                states.append((_capture(battle, "forced"), battle.turn, 1))
                forced = False
            elif own and ev == "faint":
                forced = True
        if ev == "poke" and len(s) > 3:
            if s[2] == side:
                battle._team[f"{side}: {s[3].split(',')[0]}"] = _preview_mon(s[3], info)
            else:
                battle._register_teampreview_pokemon(s[2], s[3])
            continue
        if ev in ("win", "tie"):
            break
        try:
            battle.parse_message(s)
        except NotImplementedError:
            pass
        except Exception:
            return None
        if ev == "turn":
            states.append((_capture(battle, "turn"), battle.turn, 0))
            waiting = len(states) - 1
    return states


def action_values(state, worlds):
    """탐색이 본 행동별 가치 -> (q_mean[22], q_vis[22]). 세계(상대 세트 표본)마다 기록된 [옵션, 방문 수, 누적 점수]를 22칸에 모아
    세계 가중치 p x 방문 수로 평균 낸 점수(0~1 승률 척도)와 방문 수 합. 방문이 없는 칸의 q_mean은 NaN"""
    moves, team = [to_id(m) for m in state["moves"]], [to_id(s) for s in state["team_species"]]
    num, den, vis = np.zeros(22), np.zeros(22), np.zeros(22)
    for w in worlds or []:
        p = float(w.get("p", 1.0))
        for name, v, s in w.get("o", []):
            i = _choice_index(name, moves, team)
            if i is not None and state["mask"][i]:
                num[i] += p * s
                den[i] += p * v
                vis[i] += v
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan).astype(np.float32), vis.astype(np.float32)


def _states(task):
    return replay_states(*task)


def _replay_counted(task):
    """replay_states + 이 배틀 재생 중 events.py 추적기가 낸 예외 수 (워커 프로세스 안에서 재야 하므로 결과에 같이 돌려줌)"""
    before = sum(events.REV_ERRORS.values())
    states = replay_states(*task)
    return states, sum(events.REV_ERRORS.values()) - before


def build(decisions, workers=1):
    decisions = list(decisions)  # 아래서 두 번(결정 집계 + 자기기록 프로토콜 추출) 훑음
    # (파일, 태그)로 묶음: 자가대전은 두 컨테이너가 같은 배틀 태그를 쓰므로 태그만으로 묶으면 서로 덮어씀
    by_tag = defaultdict(lambda: {"dec": []})
    for r in decisions:
        d = by_tag[(r["_src"], r["tag"])]
        if r["type"] == "decision":
            d["dec"].append(r)
        else:
            d[r["type"]] = r
    # 공개 프로토콜: FoulPlay 자신이 남긴 걸 씀. 태그만으로 묶음(양쪽 다 같은 공개 로그)
    prot_by_tag = {}
    for r in decisions:
        if r["type"] == "protocol":
            prot_by_tag.setdefault(r["tag"], r["lines"])

    stat = Counter()
    unmatched = defaultdict(lambda: [0, None])       # 22칸에 못 넣은 옵션 이름 -> [횟수, 첫 사례 (태그, 턴)]
    out, jobs = [], []
    for key, d in by_tag.items():
        tag = key[1]
        # 자기 컨테이너의 프로토콜을 우선 (자기 쪽 서버 요청 |request|가 들어 있어 순수 합법 마스크를 만들 수 있음), 없으면 같은 태그의 다른 컨테이너 기록
        protocol = d["protocol"]["lines"] if "protocol" in d else prot_by_tag.get(tag)
        if not protocol or "start" not in d or "end" not in d or d["end"]["winner"] is None:
            stat["배틀 제외(결정/종료/프로토콜 기록 없음)"] += 1
            continue
        user = d["start"]["user"]
        side = next((s[2] for s in (l.split("|") for l in protocol) if len(s) > 4 and s[1] == "player" and s[3] == user), None)
        if side is None:
            stat["배틀 제외(플레이어 못 찾음)"] += 1
            continue
        lines = [l.split("|") for l in protocol if l.startswith("|") and l != "|"]
        opp_map = _opp_actions([x for x in lines if len(x) > 1], "p2" if side == "p1" else "p1")        # 턴 -> (상대 선택 0 기술/1 교체/2 테라+기술/-1 행동 못 함, 기술)
        jobs.append((d, user, (protocol, side, user, d["start"]["team"]), opp_map, key))
    if workers > 1:  # 배틀별 재생은 서로 독립 → 프로세스 풀
        with mp.get_context("spawn").Pool(workers) as pool:
            all_states = pool.map(_replay_counted, [j[2] for j in jobs], chunksize=4)
    else:
        all_states = [_replay_counted(j[2]) for j in jobs]
    # 각 시점의 첫 턴 내 팀 [6,17] = my_team_cat 11칸 + 실제 능력치 hp..spe -> 반대편 시점의 '상대 실제 세트' (hidden_labels.true_sets와 같은 형식)
    own = {j[4]: np.concatenate([st[0][0]["obs"][0], np.round(st[0][0]["obs"][1][:, NUM_BASE_STATS] * 255)], -1).astype(np.int16) for j, (st, _) in zip(jobs, all_states) if st}
    game = {t: i for i, t in enumerate(dict.fromkeys(k[1] for k in by_tag))}
    for (d, user, _, opp_map, bkey), (states, n_err) in zip(jobs, all_states):      # bkey = (파일, 태그)
        if states is None:
            stat["배틀 제외(재생 실패)"] += 1
            continue
        if n_err:
            stat["배틀 제외(추적기 예외)"] += 1
            continue
        queues = defaultdict(list)          # (게임 턴, 종류) -> [(결정 지점 번호, 상태)] 재생 순서대로
        for pos, (st, turn, kind) in enumerate(states):
            queues[(turn, kind)].append((pos, st))
            stat["강제 교체 결정 지점 중 피벗(기절 아님)"] += bool(kind == 1 and st.get("pivot"))
        stat["결정 지점(재생 상태)"] += len(states)
        rows = []                           # 결정 지점 번호 순으로 정렬해 시퀀스를 만듦 (히스토리 순서 = 실전에서 결정하는 순서)
        for r in d["dec"]:
            key = (r["turn"], int(r["force_switch"]))
            if not queues[key]:
                stat["결정 제외(상태 못 찾음)"] += 1
                continue
            pos, st = queues[key].pop(0)
            from_req = st.get("mask_src") == "request"      # replay_states가 서버 요청에서 만든 순수 합법 마스크 (없으면 규칙 마스크)
            stat["마스크: 서버 요청 기반" if from_req else "마스크: 규칙 대체(요청 못 찾음)"] += 1
            opt, bad = legal_from_options(r, st)             # Foul Play가 고려한 옵션: 진단용 (마스크는 요청 기반)
            if opt is not None:
                for n in bad:
                    unmatched[n][0] += 1
                    unmatched[n][1] = unmatched[n][1] or (r["tag"], r["turn"])
                stat["옵션 중 22칸 매칭 실패가 있는 결정"] += bool(bad)
                if from_req:
                    stat["FP 옵션이 요청 합법 밖 행동을 포함한 결정"] += bool((opt & ~st["mask"]).any())
                    stat["요청상 합법인데 FP 옵션에 없는 행동이 있는 결정(FP 자체 가지치기)"] += bool((st["mask"] & ~opt).any())
            info = st["active_info"]
            if from_req and key[1] == 0 and info["first_turn"] and info["item"] not in CONSTRAINT_ITEMS and not (set(info["effects"]) & CONSTRAINT_EFFECTS) and info["n_moves"]:
                stat["제약 없는 상태(등장 직후 첫 턴, 비고정 도구, 도발·앵콜 등 없음)"] += 1
                pe = st.get("pp_empty", np.zeros(4, bool))
                if not (st["mask"][:4][:info["n_moves"]] | pe[:info["n_moves"]]).all():         # PP가 바닥난 기술은 정당하게 빠짐
                    stat["　그중 공개된 기술이 마스크에서 빠진 결정"] += 1
                    unmatched["[제약 없는 상태에서 기술 누락] " + ",".join(str(m) for m in st["moves"]) + " | 마스크 " + "".join("1" if x else "0" for x in st["mask"][:8])][0] += 1
            target, matched, action_idx = to_target(st, r["policy"], KEEP_RATIO, r.get("choice"))
            if target is None or matched < MIN_MATCHED:
                stat["결정 제외(행동 매칭 실패)"] += 1
                continue
            cls, mid = opp_map.get(r["turn"], (-1, "")) if key[1] == 0 else (-2, "")       # 강제 교체 상태에서는 상대가 행동하지 않음(-2)
            qm, qv = action_values(st, r.get("worlds"))
            rows.append({"pos": pos, "st": st, "target": target, "a": -1 if action_idx is None else action_idx, "tv": float(r["value"]),
                         "qm": qm, "qv": qv, "extra": (st["turn"], key[1], cls, MOVE_ID.get(mid, 0))})
            stat["결정 사용"] += 1
        if len(rows) < 2:
            continue
        rows.sort(key=lambda x: x["pos"])
        outcome = 1.0 if d["end"]["winner"] == user else -1.0
        T = len(rows)
        seq = {k: np.stack([x["st"]["obs"][i] for x in rows]) for i, k in enumerate(OBS_KEYS)}
        seq["action_mask"] = np.stack([x["st"]["mask"] for x in rows])
        seq["target"] = np.stack([x["target"] for x in rows])
        seq["action_taken"] = np.array([x["a"] for x in rows], np.int64)  # 정책 그라디언트용, -1=실제 선택 매칭 실패
        seq["value_target"] = (GAMMA ** np.arange(T - 1, -1, -1, dtype=np.float32)) * outcome - np.array([x["st"]["phi"] for x in rows], np.float32)
        seq["teacher_value"] = np.array([x["tv"] for x in rows], np.float32)
        seq["q_mean"], seq["q_vis"] = np.stack([x["qm"] for x in rows]), np.stack([x["qv"] for x in rows])     # 행동별 탐색 가치/방문 수 (regret 평가용, tools/regret_eval.py)
        seq["turn"], seq["kind"], seq["opp_action"], seq["opp_move"] = (np.array(c, dt) for c, dt in zip(zip(*[x["extra"] for x in rows]), (np.int16, np.int8, np.int8, np.int16)))     # 동역학/상대 행동 예측용: 게임 턴, 0 턴 결정/1 강제 교체, 그 턴 상대의 행동 종류, 상대가 쓴 기술(어휘 번호)
        # 히스토리 위치: 이 배틀의 결정 지점 중 몇 번째인가. 라벨이 없어 빠진 결정 지점(매칭 실패, 기록 없음)이 있어도 실전과 같은 번호가 됨
        seq["pos"] = np.array([x["pos"] for x in rows], np.int16)
        seq["outcome"] = outcome
        other = [v for k, v in own.items() if k[1] == bkey[1] and k[0] != bkey[0]]      # 같은 태그의 다른 컨테이너 기록 = 반대편 시점
        seq["game"], seq["opp_true_ok"] = game[bkey[1]], len(other) == 1
        seq["opp_true"] = other[0] if len(other) == 1 else np.zeros((6, 17), np.int16)
        stat["상대 실제 세트 있음"] += len(other) == 1
        out.append(seq)
        stat["배틀 사용"] += 1
    return out, stat, unmatched


def main(args):
    seqs, stat, unmatched = build(load_jsonl(args.decisions), WORKERS)
    if not seqs:
        raise SystemExit(f"❌ 만들어진 배틀이 없음: {dict(stat)}")
    if stat["배틀 제외(추적기 예외)"] > MAX_TRACKER_FAIL * (len(seqs) + stat["배틀 제외(추적기 예외)"]):
        raise SystemExit(f"❌ events.py 추적기 예외로 버린 배틀이 {stat['배틀 제외(추적기 예외)']}개(전체의 {MAX_TRACKER_FAIL:.0%} 초과): src/core/events.py 확인 {dict(stat)}")
    data = {k: np.concatenate([s[k] for s in seqs]) for k in OBS_KEYS + ["action_mask", "target", "value_target", "teacher_value", "action_taken", "q_mean", "q_vis", "turn", "kind", "opp_action", "opp_move", "pos"]}
    data["lens"] = np.array([len(s["action_mask"]) for s in seqs])
    data["outcome"] = np.array([s["outcome"] for s in seqs], np.float32)
    data["game"], data["opp_true_ok"] = np.array([s["game"] for s in seqs], np.int32), np.array([s["opp_true_ok"] for s in seqs], bool)
    data["opp_true"], data["enc_version"] = np.stack([s["opp_true"] for s in seqs]), np.int16(ENC_VERSION)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **data)
    ent = -(data["target"] * np.log(np.clip(data["target"], 1e-9, 1))).sum(-1)
    print(f"✅ {len(seqs)}판 / 결정 {int(data['lens'].sum())}개 → {args.out}")
    print(f"   events.py 추적기 예외로 버린 배틀 {stat['배틀 제외(추적기 예외)']}개")
    print(f"   Foul Play 승률(이 데이터) {np.mean(data['outcome'] > 0):.3f} | 교사 분포 평균 엔트로피 {ent.mean():.3f} | 최상위 행동 평균 확률 {data['target'].max(-1).mean():.3f}")
    print("   ", dict(stat))
    n_pts = stat["결정 지점(재생 상태)"] or 1
    print(f"   결정 지점 {stat['결정 지점(재생 상태)']}개 중 학습 행 {stat['결정 사용']}개 ({stat['결정 사용'] / n_pts:.1%}, 나머지는 히스토리 위치만 비워 둠), "
          f"그중 피벗 강제 교체 지점 {stat['강제 교체 결정 지점 중 피벗(기절 아님)']}개")
    n_mask = (stat["마스크: 서버 요청 기반"] + stat["마스크: 규칙 대체(요청 못 찾음)"]) or 1
    n_free = stat["제약 없는 상태(등장 직후 첫 턴, 비고정 도구, 도발·앵콜 등 없음)"]
    n_prune = stat["요청상 합법인데 FP 옵션에 없는 행동이 있는 결정(FP 자체 가지치기)"]
    print(f"   마스크 점검: 서버 요청 기반 {stat['마스크: 서버 요청 기반']}개 ({stat['마스크: 서버 요청 기반'] / n_mask:.1%}), 규칙 대체 {stat['마스크: 규칙 대체(요청 못 찾음)']}개")
    print(f"   옵션(Foul Play) 대비: 22칸 매칭 실패가 있는 결정 {stat['옵션 중 22칸 매칭 실패가 있는 결정']}개 ({stat['옵션 중 22칸 매칭 실패가 있는 결정'] / n_mask:.2%}), "
          f"요청 합법 밖 옵션 {stat['FP 옵션이 요청 합법 밖 행동을 포함한 결정']}개, FP 자체 가지치기 {n_prune}개 ({n_prune / n_mask:.1%})")
    print(f"   제약 없는 상태 {n_free}개 중 공개된 기술이 마스크에서 빠진 결정 {stat['　그중 공개된 기술이 마스크에서 빠진 결정']}개 ({stat['　그중 공개된 기술이 마스크에서 빠진 결정'] / max(n_free, 1):.2%})")
    log = os.path.splitext(args.out)[0] + "_unmatched.txt"          # 22칸에 못 넣은 옵션과 제약 없는 상태의 기술 누락 사례 (횟수 내림차순)
    with open(log, "w", encoding="utf-8") as f:
        for n, (c, ex) in sorted(unmatched.items(), key=lambda kv: -kv[1][0]):
            f.write(f"{c}"+chr(9)+f"{n}"+chr(9)+f"{ex}"+chr(10))
    print(f"   매칭 실패 옵션 {len(unmatched)}종 -> {log}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", required=True, help="Foul Play 결정 JSONL glob")
    ap.add_argument("--out", default="data/fp/fp_data.npz")
    main(ap.parse_args())
