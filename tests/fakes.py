"""테스트용 가짜 입력: poke-env 객체 구조를 흉내낸 배틀(DummyBattle)과 무작위 모델 입력(random_obs)"""
from enum import Enum

import torch

from src.core.tensor_encoder import FIELD_DIM, NUM_DIM


class MockPokemonType(Enum):
    FIRE = "fire"
    WATER = "water"
    ELECTRIC = "electric"
    PSYCHIC = "psychic"

class MockStatus(Enum):
    BRN = "brn"
    PAR = "par"

class MockWeather(Enum):
    SUN = "sun"
    SUNNYDAY = "sunnyday"
    RAIN = "rain"


class DummyMove:
    def __init__(self, move_id, base_power=90, accuracy=1.0, current_pp=15, max_pp=15, move_type=None):
        self.id = move_id
        self.base_power = base_power
        self.accuracy = accuracy
        self.current_pp = current_pp
        self.max_pp = max_pp
        self.type = move_type  # 기술 타입 (Enum 또는 문자열)


class DummyPokemon:
    def __init__(self, species, item="leftovers", ability="blaze", type1=MockPokemonType.FIRE, type2=None, status=MockStatus.BRN, moves=None, hp=1.0):
        self.species = species
        self.item = item
        self.ability = ability
        self.type_1 = type1  # Enum 객체 전달!
        self.type_2 = type2
        self.status = status # Enum 객체 전달!
        self.current_hp_fraction = hp
        self.fainted = (hp <= 0)
        self.level = 100
        self.boosts = {"atk": 1, "spe": 2}
        self.is_terastallized = False
        self.moves = {m.id: m for m in (moves or [DummyMove("thunderbolt"), DummyMove("flamethrower")])}


class DummyBattle:
    def __init__(self):
        # Enum 객체 및 "FIRE (pokemon type) object" 문자열 모사 포켓몬 생성
        p1 = DummyPokemon("pikachu", item="lightball", type1=MockPokemonType.ELECTRIC, moves=[DummyMove("thunderbolt", 90, 1.0, 15, move_type=MockPokemonType.ELECTRIC), DummyMove("quickattack", 40, 1.0, 30, move_type="normal")])
        p2 = DummyPokemon("charizard", item="heatrock", type1="FIRE (pokemon type) object", status="BRN (status) object", moves=[DummyMove("flamethrower", 90, 1.0, 15, move_type=MockPokemonType.FIRE)])
        p3 = DummyPokemon("unknown_custom_mon", type1=MockPokemonType.WATER, hp=0.0) # 사전에 없는 포켓몬!
        
        self.active_pokemon = p1
        self.team = {"pikachu": p1, "charizard": p2, "unknown_custom_mon": p3}
        
        opp1 = DummyPokemon("mewtwo", type1=MockPokemonType.PSYCHIC, moves=[DummyMove("psystrike", 100, 1.0, 10, move_type=MockPokemonType.PSYCHIC)])
        self.opponent_active_pokemon = opp1
        self.opponent_team = {"mewtwo": opp1}
        
        self.available_moves = [p1.moves["thunderbolt"]]
        self.available_switches = [p2]
        self.can_terastallize = True
        
        self.turn = 12
        # poke-env 규약: 값 = 시작 턴. 쾌청 8턴 시작 → 8-(12-8)=4턴 남음 (0.5), 트릭룸 8턴 시작 → 5-4=1턴 (0.2)
        self.weather = {MockWeather.SUNNYDAY: 8}
        self.fields = {"trickroom": 8}
        self.side_conditions = {"tailwind": 10, "reflect": 9}


def random_obs(n, gen):
    my_cat = torch.randint(1, 8, (n, 6, 11), generator=gen)
    opp_cat = torch.randint(1, 8, (n, 6, 11), generator=gen)
    my_num = torch.rand(n, 6, NUM_DIM, generator=gen); my_num[:, :, 0] = 0; my_num[:, 0, 0] = 1; my_num[:, :, 1] = 0
    opp_num = torch.rand(n, 6, NUM_DIM, generator=gen); opp_num[:, :, 0] = 0; opp_num[:, 1, 0] = 1; opp_num[:, :, 1] = 0
    my_mv, opp_mv = torch.rand(n, 6, 4, 46, generator=gen), torch.rand(n, 6, 4, 46, generator=gen)
    opp_num[:, 4:, 11:19] = 0
    opp_mv[:, 4:] = 0
    opp_mv[:, :4, 2:] = 0
    return [my_cat, my_num, my_mv, opp_cat, opp_num, opp_mv, torch.rand(n, FIELD_DIM, generator=gen)]
