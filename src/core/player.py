"""poke-env 플레이어: 22칸 행동 번호 -> poke-env 주문 (브리지도 decode_action을 씀).
LoggingPlayer는 정책을 argmax 또는 확률 샘플링으로 행동으로 바꾸고, 턴마다 합법 행동별 확률과 가치를 turn_logs에 남김
(tools/arena.py, record_games.py, record_vs_fp.py, team_screen.py가 씀)"""
from collections import defaultdict

import torch
from poke_env.player import Player

from src.core.rules import _id, eff_move, types
from src.core.tensor_encoder import BattleTensorEncoder


def decode_action(battle, idx):
    """22칸 행동 -> ("move", Move, z, tera) | ("switch", Pokemon) | None (실행 불가)"""
    active = battle.active_pokemon
    if idx < 8 and active:
        moves = list(active.moves.values())
        m = idx % 4
        if m < len(moves) and moves[m].id in {x.id for x in battle.available_moves}:
            gimmick = idx >= 4
            z = gimmick and battle.can_z_move and moves[m].id in {x.id for x in active.available_z_moves}
            tera = gimmick and not z and bool(getattr(battle, "can_tera", False))
            return ("move", moves[m], z, tera)
    elif 8 <= idx <= 13:
        team = list(battle.team.values())
        k = idx - 8
        if k < len(team) and team[k] in battle.available_switches:
            return ("switch", team[k])
    return None


def action_name(d):
    if d is None:
        return None
    if d[0] == "switch":
        return f"switch:{d[1].species}"
    _, move, z, tera = d
    return f"{move.id}{'+tera' if tera else ''}{'+z' if z else ''}"


def lead_score(battle, me, opps):
    """선두 점수 = 상대 팀 평균 (내 최고 공격 배율 - 상대 자속 최고 배율)"""
    if not opps:
        return 0.0
    my_types = types(me)
    attacks = [m for m in me.moves.values() if m.base_power]
    total = 0.0
    for o in opps:
        off = max([eff_move(battle, _id(m.type), o) * (1.5 if _id(m.type) in my_types else 1.0) for m in attacks] or [1.0])
        dfn = max([eff_move(battle, t, me) * 1.5 for t in types(o)] or [1.0])
        total += off - dfn
    return total / len(opps)


class LoggingPlayer(Player):
    def __init__(self, model, mode="sample", vocab_path: str = "data/vocab.json", **kwargs):
        """mode: argmax(가장 높은 확률) | sample(학습과 같은 확률 샘플링)"""
        super().__init__(**kwargs)
        self.model = model
        self.mode = mode
        self.encoder = BattleTensorEncoder(vocab_path=vocab_path)
        # ponytail: 끝난 배틀도 남음 (arena/team_screen은 _battle_finished_callback에서 정리)
        self.history = {}   # battle_tag -> 히스토리 상태
        self.turn_logs = defaultdict(list)

    def teampreview(self, battle):
        """상대 6마리 상대로 상성이 가장 좋은 포켓몬을 선두로, 나머지는 원래 순서"""
        team = list(battle.team.values())
        opps = list(battle.teampreview_opponent_team or [])
        lead = max(range(len(team)), key=lambda i: lead_score(battle, team[i], opps))
        for mon in team:
            mon._selected_in_teampreview = True
        return "/team " + "".join(str(i + 1) for i in [lead] + [i for i in range(len(team)) if i != lead])

    def order_for(self, battle, action_idx: int):
        """22칸 행동 -> 주문. 실행 불가면 None"""
        d = decode_action(battle, action_idx)
        if d is None:
            return None
        if d[0] == "switch":
            return self.create_order(d[1])
        _, move, z_move, tera = d
        # 기믹은 한 턴에 하나만: Z/테라(모델 선택) > 메가(즉시) > 다이맥스(즉시)
        mega = not z_move and not tera and battle.can_mega_evolve
        dynamax = not z_move and not tera and not mega and battle.can_dynamax
        return self.create_order(move, z_move=z_move, mega=mega, dynamax=dynamax, terastallize=tera)

    def choose_move(self, battle):
        tag = battle.battle_tag
        tensors = self.encoder.encode_battle(battle)
        mask = tensors[7][0]
        idx, probs, value, self.history[tag] = self.model.get_action(*tensors[:7], self.history.get(tag), tensors[7], tensors[8])
        probs = probs[0]
        if self.mode == "sample":
            idx = int(torch.multinomial(probs, 1).item())
        legal = [{"idx": i, "name": action_name(decode_action(battle, i)), "p": round(probs[i].item(), 4)}
                 for i in torch.nonzero(mask).flatten().tolist()]
        self.turn_logs[tag].append({
            "turn": battle.turn, "forced_switch": not bool(mask[:8].any()),
            "legal": sorted(legal, key=lambda e: -e["p"]),
            "chosen": {"idx": idx, "name": action_name(decode_action(battle, idx)), "p": next((e["p"] for e in legal if e["idx"] == idx), None)},
            "value": round(value, 4),
        })
        return self.order_for(battle, idx) or self.choose_random_move(battle)
