"""정책/가치 네트워크 (엔티티 토큰 모델, cfg의 "model": "v8"). arch: {"model": "v8", "my_pos": false}. 변경 이력은 git log 참조."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import json

import numpy as np

from src.core.matchup import SPE_BUCKETS, Matchup
from src.core.tensor_encoder import (CAT_ABILITY, CAT_ITEM, CAT_MOVES, CAT_SPECIES, CAT_STATUS, CAT_TERA_TYPE, CAT_TYPE1, CAT_TYPE2,
                                     EFFECT_DIM, EFFECT_START, FIELD_DIM, MOVE_BASE, MOVE_EFFECTS, MOVE_NUM_DIM, NUM_ACTIVE, NUM_BASE_HP,
                                     NUM_BATTLE_DIM, NUM_DIM, NUM_PREVIEW_ONLY, NUM_SPECIES_COLUMNS, extract_move_features, load_vocab, move_effect_features, unk_id, _move_obj)


def load_vocab_sizes(vocab_path: str = "data/vocab.json") -> dict[str, int]:
    v = load_vocab(vocab_path)
    return {"num_moves": len(v["move"]) + 50, "num_items": len(v["item"]) + 50, "num_abilities": len(v["ability"]) + 50,
            "num_types": len(v["type"]) + 10, "num_statuses": len(v["status"]) + 8}


class MoveEncoderBlock(nn.Module):
    """기술 임베딩 48 + 기술 수치 MOVE_NUM_DIM -> 48 (GELU MLP)"""
    def __init__(self, move_dim: int = 48, move_num_dim: int = MOVE_NUM_DIM):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(move_dim + move_num_dim, 64), nn.GELU(), nn.Linear(64, move_dim))

    def forward(self, move_embs, move_numerics):
        return self.fc(torch.cat([move_embs, move_numerics], dim=-1))


# 히스토리 트랜스포머의 턴 위치 임베딩 크기 (그 이상 긴 배틀은 마지막 위치로 고정)
MAX_TURNS = 256

class PokemonEmbeddingLayer(nn.Module):
    """포켓몬 토큰용 임베딩 표: 종족값 7개(hp/atk/def/spa/spd/spe/weight 정규화) 투영 + 기술/도구/특성/타입/상태 ID 임베딩.
    도구/특성/기술은 설명문 기반 고정 특징 표(tools/build_entity_features.py)의 투영을 더해 미등장 개체도 표현 (투영은 0으로 시작)"""
    def __init__(self, vocab_path: str = "data/vocab.json", feature_path: str = "data/entity_features.npz",
                 species_dim=64, move_dim=48, item_dim=32, ability_dim=32, type_dim=16, status_dim=8):
        super().__init__()
        sizes = load_vocab_sizes(vocab_path)
        self.species_proj = nn.Sequential( nn.Linear(7, species_dim),
                                           nn.LayerNorm(species_dim), 
                                           nn.GELU() )
        
        self.move_embed = nn.Embedding(sizes["num_moves"], move_dim, padding_idx=0)
        self.item_embed = nn.Embedding(sizes["num_items"], item_dim, padding_idx=0)
        self.ability_embed = nn.Embedding(sizes["num_abilities"], ability_dim, padding_idx=0)
        self.type_embed = nn.Embedding(sizes["num_types"], type_dim, padding_idx=0)
        self.status_embed = nn.Embedding(sizes["num_statuses"], status_dim, padding_idx=0)

        self.move_encoder = MoveEncoderBlock(move_dim=move_dim)
        
        # 상대의 아직 안 드러난 도구/특성 칸의 id (= <unk> + 1): 세트 추정 기대 임베딩으로 바꿀 대상
        self.hidden_ids = {"item": unk_id("item", vocab_path) + 1, "ability": unk_id("ability", vocab_path) + 1}
        
        z = np.load(feature_path)
        for kind, dim in (("item", item_dim), ("ability", ability_dim), ("move", move_dim)):
            f = torch.from_numpy(z[f"{kind}_feat"]).float()
            assert f.size(0) == getattr(self, f"{kind}_embed").num_embeddings, f"{kind} 특징 표 크기가 vocab과 다름 → 표를 다시 생성"
            self.register_buffer(f"{kind}_feat", f, persistent=False)
            proj = nn.Linear(f.size(1), dim)
            nn.init.zeros_(proj.weight); nn.init.zeros_(proj.bias)
            setattr(self, f"{kind}_proj", proj)

    def _table(self, kind):
        """임베딩 표 전체 [V, D] = embed.weight + proj(feat)"""
        return getattr(self, f"{kind}_embed").weight + getattr(self, f"{kind}_proj")(getattr(self, f"{kind}_feat"))

    def _emb(self, kind, ids):
        return getattr(self, f"{kind}_embed")(ids) + getattr(self, f"{kind}_proj")(getattr(self, f"{kind}_feat")[ids])


# ===== belief: 상대 세트 추정 모듈: 상대 포켓몬의 숨겨진 기술/도구/특성을 예측. 종 ID는 여기에서만 쓰임. =====
def build_move_feature_table(vocab_path="data/vocab.json"):
    """기술 id -> 수치 특징 행 [V, MOVE_NUM_DIM]: 인코더가 공개된 기술에 넣는 값과 같음 (상대에 따라 달라지는 상성 배율·선공 우열 열은 0).
    _top_guess가 숨은 기술 후보의 수치로 씀. 엔진 데이터에서 한 번 계산(0.1초)해 버퍼로 둠"""
    move_ids = load_vocab(vocab_path)["move"]                      # {기술 이름: id}
    move_features = torch.zeros(move_ids["<unk>"] + 2, MOVE_NUM_DIM)   # <unk>, 아직 안 드러남(<unk>+1) 행까지
    for name, move_id in move_ids.items():
        if name.startswith("<"):                                    # <unk> 같은 특수 항목을 건너뜀
            continue
        move = _move_obj(name)
        if move is None:                                            # 엔진 데이터에 없는 기술은 0으로 둠
            continue
        move_features[move_id, MOVE_BASE] = torch.tensor(extract_move_features(move, None))
        move_features[move_id, MOVE_EFFECTS] = torch.tensor(move_effect_features(name))
    return move_features


STAT_SCALE = 0.1      # stat 출력 1 = 능력치 약 10% 차이 (성격 +-10%, 노력치 0~252 약 -10~-25%)


class SetBelief(nn.Module):
    """상대 포켓몬의 숨은 세트(기술/도구/특성/능력치)를 추정. 자기만의 임베딩을 써서 본체와 따로 사전학습/저장/고정할 수 있음.
    입력: opp_cat [B,6,CAT_DIM], opp_num [B,6,NUM_DIM]
    출력: "move"/"item"/"ability" 로짓 [B,6,V], "spe" 스피드 구간 로짓 [B,6,SPE_BUCKETS],
          "stat" [B,6,6]: 능력치 배율 = exp(STAT_SCALE x stat), 순서 hp/atk/def/spa/spd/spe, 기준은 252노력치/무보정
    팀 데이터 사전학습은 배틀 상황 수치를 배우지 못하고(항상 기본값), stat의 정답은 실제 세트를 아는 데이터에만 있음"""

    def __init__(self, vocab_path="data/vocab.json", species_dim=32, hidden=256, species_dropout=0.3):
        super().__init__()
        vocab = load_vocab(vocab_path)
        stat_dim, type_dim, item_dim, ability_dim, move_dim = 32, 16, 32, 32, 48
        self.unk_species = vocab["species"]["<unk>"]
        self.unk_move = vocab["move"]["<unk>"]
        self.species_dropout = species_dropout
        self.cfg = dict(species_dim=species_dim, hidden=hidden, species_dropout=species_dropout)
        self.species_emb = nn.Embedding(max(vocab["species"].values()) + 3, species_dim)
        nn.init.normal_(self.species_emb.weight, std=0.1)
        self.stat_proj = nn.Sequential( nn.Linear(7, stat_dim),
                                        nn.GELU())
        self.type_emb = nn.Embedding(vocab["type"]["<unk>"] + 2, type_dim)
        self.item_emb = nn.Embedding(vocab["item"]["<unk>"] + 2, item_dim)
        self.ability_emb = nn.Embedding(vocab["ability"]["<unk>"] + 2, ability_dim)
        self.move_emb = nn.Embedding(vocab["move"]["<unk>"] + 2, move_dim)
        
        self.num_dim = NUM_DIM                                       # 입력 수치 폭 (사전학습 체크포인트 이름 belief_<폭>.pt)
        context_dim = NUM_BATTLE_DIM                                 # 배틀 상황 수치 (종에서 정해지는 열은 stat_proj로)
        # forward의 torch.cat 순서와 같음: 종, 종족값, 타입 3개(1·2·테라), 도구, 특성, 공개 기술 합, 공개 기술 수, 배틀 상황
        in_dim = species_dim + stat_dim + 3 * type_dim + item_dim + ability_dim + move_dim + 1 + context_dim
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.move = nn.Linear(hidden, vocab["move"]["<unk>"] + 2)    # id 0..unk+1
        self.item = nn.Linear(hidden, vocab["item"]["<unk>"] + 2)
        self.ability = nn.Linear(hidden, vocab["ability"]["<unk>"] + 2)
        self.stat = nn.Linear(hidden, 6)
        self.spe = nn.Linear(hidden, SPE_BUCKETS)                    # 스피드 세트 구간 로짓 (matchup.speed_bucket_ratio 순서). 정답은 배틀 데이터의 상대 실제 스피드 (hidden_labels)
        self.register_buffer("spe_on", torch.zeros(()))              # 1 = spe 헤드를 학습함 (학습기가 켬). 0인 옛 체크포인트는 예전처럼 stat의 스피드 배율 하나로 계산

    def forward(self, opp_cat: torch.Tensor, opp_num: torch.Tensor) -> dict[str, torch.Tensor]:
        """B = 배치 크기(한 번에 계산하는 결정 수), 6 = 상대 포켓몬 6마리.
        opp_cat [B,6,CAT_DIM]: 종/도구/기술 등의 vocab 번호, opp_num [B,6,NUM_DIM]: HP/랭크/종족값 등의 수치"""
        species_ids = opp_cat[..., CAT_SPECIES]                             # [B,6]
        item_ids = opp_cat[..., CAT_ITEM]                                   # [B,6]
        ability_ids = opp_cat[..., CAT_ABILITY]                             # [B,6]
        move_ids = opp_cat[..., CAT_MOVES]                                  # [B,6,4]
        type_ids = opp_cat[..., [CAT_TYPE1, CAT_TYPE2, CAT_TERA_TYPE]]      # [B,6,3]

        if self.training and self.species_dropout > 0:          # 처음 보는 종도 공개 정보/종족값만으로 예측하도록 종을 가림
            hide = torch.rand(species_ids.shape, device=species_ids.device) < self.species_dropout
            species_ids = torch.where(hide, torch.full_like(species_ids, self.unk_species), species_ids)

        revealed = (move_ids >= 1) & (move_ids < self.unk_move)             # [B,6,4] 공개된 기술 (0 빈칸, unk/숨김 제외)
        revealed_moves = (self.move_emb(move_ids) * revealed[..., None]).sum(2)      # [B,6,48] 공개된 기술 임베딩의 합
        revealed_count = revealed.sum(-1, keepdim=True).float() / 4.0       # [B,6,1]

        features = torch.cat([self.species_emb(species_ids),
                              self.stat_proj(opp_num[..., NUM_SPECIES_COLUMNS]),
                              self.type_emb(type_ids).flatten(-2),          # 타입 3개를 이어 붙임 [B,6,3,16] -> [B,6,48]
                              self.item_emb(item_ids),
                              self.ability_emb(ability_ids),
                              revealed_moves,
                              revealed_count,
                              opp_num[..., :NUM_SPECIES_COLUMNS.start],     # 배틀 상황 수치 (종에서 정해지는 열의 앞과 뒤)
                              opp_num[..., NUM_SPECIES_COLUMNS.stop:]], -1)
        hidden_state = self.net(features)                                   # [B,6,hidden]
        return {"move": self.move(hidden_state), "item": self.item(hidden_state), "ability": self.ability(hidden_state),
                "stat": self.stat(hidden_state), "spe": self.spe(hidden_state)}


N_TOK = 64            # 포켓몬 12 + 기술 48 + 필드 3 + CLS 1
# 토큰 배치: 포켓몬 0~11 (내 0~5, 상대 6~11), 기술 12~59 (포켓몬마다 4칸: 내 12~35, 상대 36~59), 필드 60~62, CLS 63
MON_TOKENS, MY_MON_TOKENS, OPP_MON_TOKENS = slice(0, 12), slice(0, 6), slice(6, 12)
MOVE_TOKENS, MY_MOVE_TOKENS, OPP_MOVE_TOKENS = slice(12, 60), slice(12, 36), slice(36, 60)
CLS_TOKEN = 63
# 행동 22칸 (player.decode_action과 같은 배치): 기술 0~3, 테라 기술 4~7, 교체 8~13, 14~21은 쓰지 않음(항상 막힘)
MOVE_ACTIONS, TERA_ACTIONS, SWITCH_ACTIONS = slice(0, 4), slice(4, 8), slice(8, 14)
MV_EXTRA = 4            # 기술 토큰 추가 수치: 배율, 데미지, KO + 선공 기대값 fm
K_GUESS = 12          # 마리당 후보 기술 수 (숨은 기술 재현율, 나중에 드러난 기술 기준: 상위 4 0.73 / 8 0.94 / 12 0.98. 실제 세트 기준(v9, 활성, 습득 기술 표 적용): 0.70 / 0.91 / 0.97)
PLAUSIBLE = 0.15      # 이 이상의 세트 포함 확률이면 "그럴듯한" 후보
MULT_RANGE = (0.6, 1.25)
LEG_G = 8 + 6 + 3 + 2    # 합법 비트 8(기술 4 + 테라 4) + 플래그 6 + 사용 가능한 기술만의 공격 요약 3 + 고정으로 잃은 화력 2
MON_X = 7 + 2 + 6 + 1    # 포켓몬 토큰 추가 수치: 매치업 요약 7 + 숨은 기술 위협 2 + 상대 능력치 예측 6 + 진입 피해 비율 1
CAND_N = 9 + 2 + 1 + 3   # 교체 후보 특징: 요약 9 + 상대 활성의 숨은 기술 위협 2 + 진입 피해 비율 1 + 위협 효과 3
G_DIM = LEG_G + EFFECT_DIM + 1   # 전역 요약: 합법성 요약 + 양쪽 활성의 효과 열 + 재생력 회복량


class PairGLU(nn.Module):
    """기술 토큰 48개 x 포켓몬 토큰 12개의 모든 쌍에 대해 게이트(GLU)로 "이 기술이 저 포켓몬에게 얼마나 중요한가"를 계산.
    결과는 두 곳에 쓰임: 기술<->포켓몬 어텐션 편향(헤드별), 기술 토큰에 더할 값(포켓몬 쪽으로 모은 합).
    쌍의 관계 rel: 0 = 기술의 주인, 1 = 같은 편 다른 포켓몬, 2 = 상대 편. 출력층은 0으로 시작(처음엔 영향 없음)"""
    def __init__(self, token_dim, pair_dim, n_heads):
        super().__init__()
        # 모듈 이름(ln, v, g, rel, to_bias, to_tok)은 체크포인트 키라서 재학습 때 바꿈
        self.ln = nn.LayerNorm(token_dim)                               # 입력 정규화
        self.v = nn.Linear(token_dim, pair_dim)                         # 기술 토큰 -> 쌍의 값
        self.g = nn.Linear(token_dim, pair_dim)                         # 포켓몬 토큰 -> 쌍의 게이트
        self.rel = nn.Embedding(3, pair_dim)                            # 관계(주인/같은 편/상대 편) -> 게이트에 더함
        self.to_bias = nn.Linear(pair_dim, n_heads)                     # 쌍 특징 -> 헤드별 어텐션 편향
        self.to_tok = nn.Linear(pair_dim, token_dim)                    # 쌍 특징 -> 기술 토큰에 더할 값
        for output_layer in (self.to_bias, self.to_tok):
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)
        move_owner = torch.arange(48) // 4                              # 기술 토큰의 주인 포켓몬 (내 0..5, 상대 6..11)
        mon = torch.arange(12)
        is_owner = move_owner[:, None] == mon[None]
        same_side = move_owner[:, None] // 6 == mon[None] // 6
        self.register_buffer("relation", torch.where(is_owner, 0, torch.where(same_side, 1, 2)), persistent=False)   # [48 기술, 12 포켓몬]

    def forward(self, tokens, mon_pad):
        """tokens [B,64,d] 해당 층 입력, mon_pad [B,12] 빈 포켓몬 칸. 반환 (편향 [B,H,64,64] 전체 크기, 기술 토큰에 더할 값 [B,48,d])"""
        normed = self.ln(tokens)
        value = self.v(normed[:, MOVE_TOKENS])[:, :, None]                                  # [B,48,1,k]
        gate = self.g(normed[:, MON_TOKENS])[:, None] + self.rel(self.relation)[None]       # [B,48,12,k]
        pair = value * torch.sigmoid(gate)                                                   # [B,48,12,k] 기술 x 포켓몬 쌍 특징
        move_mon_bias = self.to_bias(pair).permute(0, 3, 1, 2)                               # [B,H,48,12]
        bias = F.pad(move_mon_bias, (0, N_TOK - MON_TOKENS.stop, MOVE_TOKENS.start, N_TOK - MOVE_TOKENS.stop))    # 행 = 기술 토큰, 열 = 포켓몬 토큰
        mon_present = (~mon_pad).to(pair.dtype)[:, None, :, None]
        move_update = self.to_tok((pair * mon_present).sum(2) / 12.0)                       # 포켓몬 12칸에 걸친 합 / 12 (빈 칸은 0으로 더함)
        return bias + bias.transpose(2, 3), move_update

def _max_over_moves(x):    # [..., 4(기술), 4(채널)] 중 앞 3채널(배율, 데미지, KO)을 기술 4개에 걸쳐 최댓값 → [..., 3]
    return x[..., :3].amax(-2)


class EntityPokemonNet(nn.Module):
    ACTION_DIM = 22

    def __init__(self, vocab_path: str = "data/vocab.json", my_pos: bool = True, d_model: int = 256, n_layers: int = 6, n_heads: int = 8,
                 ff_mult: int = 4, dropout: float = 0.0, history_dim: int = 256, hist_layers: int = 2, latent_dim: int = 256,
                 head_width: int = 192,
                 species_dim: int = 32, belief_hidden: int = 256, belief_species_dropout: float = 0.3,
                 mon_moves: bool = False, pair_glu: int = 0, pair_mode: str = "glu"):
        super().__init__()
        # 3차원 어텐션 마스크(헤드별 편향)는 추론용 빠른 커널에서 학습 경로와 값이 달라짐(CLS 기준 2e-3) → 학습과 같은 일반 경로만 쓰도록 끔.
        # PyTorch 전역 설정이라 이 모델을 만들면 프로세스 전체에 적용됨
        torch.backends.mha.set_fastpath_enabled(False)
        self.cfg = dict(model="v8", d_model=d_model, n_layers=n_layers, n_heads=n_heads, ff_mult=ff_mult, dropout=dropout,
                        history_dim=history_dim, hist_layers=hist_layers, latent_dim=latent_dim, head_width=head_width,
                        species_dim=species_dim, belief_hidden=belief_hidden, belief_species_dropout=belief_species_dropout, my_pos=my_pos)
        self.mon_moves = mon_moves
        self.pair_k = pair_glu
        assert pair_mode == "glu", "pair_mode는 glu만 지원 (bilin/add는 효과 없어 제거)"
        if pair_glu:                  # 기술 x 포켓몬 쌍 모듈(이 파일의 PairGLU, 층마다 하나): 켰을 때만 cfg에 기록
            self.cfg["pair_glu"], self.cfg["pair_mode"] = pair_glu, pair_mode
            self.pair = nn.ModuleList([PairGLU(d_model, pair_glu, n_heads) for _ in range(n_layers)])
        d = self.d = d_model
        self.n_heads = n_heads
        self.latent_dim = latent_dim
        pos = torch.ones(12) if my_pos else torch.tensor([0.0] * 6 + [1.0] * 6)       # 내 쪽 슬롯/기술 칸 순서는 임의(팀 export 순서)라서 끌 수 있음. 상대 쪽 순서는 공개된 순서라 정보가 있어 유지
        self.register_buffer("pos_gate", pos, persistent=False)
        self.embeddings = E = PokemonEmbeddingLayer(vocab_path=vocab_path, feature_path="data/entity_features.npz")
        move_dim = E.move_embed.embedding_dim
        if mon_moves:                 # 포켓몬 토큰에 자기 기술 가방(공개된 기술 임베딩 합 + 숨은 칸은 세트 추정 기대값)을 직접 입력. 켰을 때만 cfg에 기록
            self.cfg["mon_moves"] = True
            self.bag_proj = nn.Linear(move_dim, d_model)
        self.matchup = Matchup(vocab_path)
        self.belief = SetBelief(vocab_path, species_dim, belief_hidden, belief_species_dropout)
        self.register_buffer("move_feature_table", build_move_feature_table(vocab_path), persistent=False)
        self.unk_move = nn.Parameter(torch.zeros(d))                        # 미공개 기술 칸 표시
        self.hid_proj = nn.Linear(1 + MOVE_NUM_DIM + move_dim, d)           # 후보 기술 혼합(확률 합, 수치, 임베딩) -> 상대 포켓몬 토큰
        # 포켓몬 토큰 입력 (_encode_turn의 parts 순서): 종족값 투영 + 도구 + 특성 + 타입 3개(1·2·테라) + 상태 + 배틀 수치(종족값 7열 제외)
        mon_base_dim = (E.species_proj[0].out_features + E.item_embed.embedding_dim + E.ability_embed.embedding_dim
                        + 3 * E.type_embed.embedding_dim + E.status_embed.embedding_dim + NUM_BATTLE_DIM)
        self.mon_proj = nn.Sequential(nn.Linear(mon_base_dim + MON_X + 1 + 1, d), nn.LayerNorm(d))      # + 매치업 추가 수치 + 공개된 기술 수 + 교체 가능 플래그
        # 기술 토큰 입력 (mv_in 순서): 기술 인코더 출력 + 원래 임베딩 + 기술 수치 + 매치업 추가 수치 + 사용 가능 플래그
        self.move_proj = nn.Sequential(nn.Linear(move_dim + move_dim + MOVE_NUM_DIM + MV_EXTRA + 1, d), nn.LayerNorm(d))
        self.field_proj = nn.Sequential(nn.Linear(FIELD_DIM, d), nn.GELU(), nn.Linear(d, 3 * d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.role_emb, self.side_emb, self.slot_emb = nn.Embedding(4, d), nn.Embedding(2, d), nn.Embedding(6, d)
        self.mslot_emb, self.act_emb, self.fld_emb = nn.Embedding(4, d), nn.Embedding(2, d), nn.Embedding(3, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, n_heads, d * ff_mult, dropout=dropout, activation="gelu",
                                                                batch_first=True, norm_first=True) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        # 층별 어텐션 편향: 입력 4채널(배율, 데미지, KO, 공격기) -> 헤드별 값 / 숨은 기술 위협 2채널 -> 헤드별 값. 작게 시작
        self.bias_def = nn.ModuleList([nn.Linear(4, n_heads) for _ in range(n_layers)])
        self.bias_off = nn.ModuleList([nn.Linear(4, n_heads) for _ in range(n_layers)])
        self.bias_hid = nn.ModuleList([nn.Linear(2, n_heads) for _ in range(n_layers)])
        for lin in list(self.bias_def) + list(self.bias_off) + list(self.bias_hid):
            nn.init.normal_(lin.weight, std=0.5)
            nn.init.zeros_(lin.bias)
        self.turn_proj = nn.Linear(3 * d + FIELD_DIM, history_dim)
        self.turn_pos = nn.Embedding(MAX_TURNS, history_dim)
        hl = nn.TransformerEncoderLayer(history_dim, 4, history_dim * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.history_seq = nn.TransformerEncoder(hl, hist_layers, enable_nested_tensor=False)
        self.history_out = nn.Linear(history_dim, history_dim)
        fuse_in = history_dim + G_DIM + 3 * d
        self.fusion = nn.Sequential(nn.Linear(fuse_in, latent_dim * 2), nn.LayerNorm(latent_dim * 2), nn.GELU(), nn.Dropout(0.1),
                                    nn.Linear(latent_dim * 2, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.move_score = nn.Sequential(nn.Linear(latent_dim + 2 * d, head_width), nn.GELU(), nn.Linear(head_width, 2))
        self.switch_score = nn.Sequential(nn.Linear(latent_dim + d + CAND_N + G_DIM + 1, head_width), nn.GELU(), nn.Linear(head_width, 1))
        self.type_head = nn.Sequential(nn.Linear(latent_dim + CAND_N + 2 + G_DIM, head_width), nn.GELU(), nn.Linear(head_width, 2))
        is_switch = torch.zeros(self.ACTION_DIM, dtype=torch.bool)
        is_switch[SWITCH_ACTIONS] = True
        self.register_buffer("is_switch", is_switch, persistent=False)
        self.value_head = nn.Sequential(nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def _history(self, turn_seq):
        B, T = turn_seq.size(0), turn_seq.size(1)
        pos = torch.arange(T, device=turn_seq.device).clamp(max=MAX_TURNS - 1)
        x = self.turn_proj(turn_seq) + self.turn_pos(pos)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=turn_seq.device), diagonal=1)
        return self.history_out(self.history_seq(x, mask=causal))

    @staticmethod
    def _turn_vec(enc):
        return torch.cat([enc["cls"], enc["active_mon"], enc["opp_active_mon"], enc["field"]], -1)

    def _bias(self, D, O, H, layer):
        """어텐션 편향 [B,H,64,64]: 내 포켓몬<->상대 기술 토큰(36..59), 상대 포켓몬<->내 기술 토큰(12..35), 내 포켓몬<->상대 포켓몬(숨은 기술 위협)"""
        B, NH = D.size(0), self.n_heads
        fd = self.bias_def[layer](D).permute(0, 3, 1, 2)                       # [B,H,6,24]
        fo = self.bias_off[layer](O).permute(0, 3, 1, 2)
        b = D.new_zeros(B, NH, N_TOK, N_TOK)
        b[:, :, MY_MON_TOKENS, OPP_MOVE_TOKENS] = fd
        b[:, :, OPP_MOVE_TOKENS, MY_MON_TOKENS] = fd.transpose(2, 3)
        b[:, :, OPP_MON_TOKENS, MY_MOVE_TOKENS] = fo
        b[:, :, MY_MOVE_TOKENS, OPP_MON_TOKENS] = fo.transpose(2, 3)
        fh = self.bias_hid[layer](H).permute(0, 3, 1, 2)                       # [B,heads,6(내),6(상대)]
        b[:, :, MY_MON_TOKENS, OPP_MON_TOKENS] = fh
        b[:, :, OPP_MON_TOKENS, MY_MON_TOKENS] = fh.transpose(2, 3)
        return b

    def _top_guess(self, logits, opp_cat, opp_mv, opp_num):
        """세트 추정의 기술 확률 -> 마리당 상위 K 후보. idx/w [B,6,K] (w = 세트 포함 확률 근사, 미공개 칸이 없으면 0), pseudo [B,6,K,46] (기울기 없음)"""
        with torch.no_grad():
            lg = logits["move"].detach().float()
            V = lg.size(-1)
            unk = self.belief.move.out_features - 2
            cur = opp_cat[..., CAT_MOVES].long()
            known = torch.zeros_like(lg, dtype=torch.bool)
            known.scatter_(2, torch.where((cur >= 1) & (cur < unk), cur, torch.zeros_like(cur)).clamp(0, V - 1), True)
            bad = torch.zeros(V, dtype=torch.bool, device=lg.device)
            bad[0], bad[unk:] = True, True
            can = self.matchup.sp_mv[opp_cat[..., CAT_SPECIES].clamp(0, self.matchup.sp_mv.size(0) - 1)]          # 종이 배울 수 있는 기술만 후보 (표가 빈 종은 제한 없음)
            prob = torch.softmax(lg.masked_fill(known | bad | (~can & can.any(-1, keepdim=True)), -1e4), -1)
            present = opp_num[..., NUM_BASE_HP] > 0
            n_unrev = ((opp_mv.abs().sum(-1) == 0) & present[..., None]).sum(-1, keepdim=True).float()      # [B,6,1]
            topv, idx = prob.topk(K_GUESS, -1)
            w = (topv * n_unrev).clamp(max=1.0)                                      # 미공개 칸이 n개면 각 기술이 세트에 있을 확률 ~ n x 확률
            pseudo = self.move_feature_table[idx] * (w > 0)[..., None]
        return {"idx": idx, "w": w, "pseudo": pseudo}

    @staticmethod
    def _legal_summary(leg, off_act, n_rev):
        """leg [B,22] (0/1), off_act [B,4,4] 활성 포켓몬의 기술 4칸 x (배율, 데미지, KO, 공격기) vs 상대 활성, n_rev [B] 공개된 활성 기술 수 -> [B, LEG_G]. 교체는 칸별 비트가 아니라 개수만 (슬롯 순서 통로 제거)"""
        mv = leg[:, MOVE_ACTIONS]
        n_normal, n_attack, n_sw = mv.sum(1), (mv * off_act[..., 3]).sum(1), leg[:, SWITCH_ACTIONS].sum(1)
        one_move = ((n_normal == 1) & (n_rev >= 2)).float()
        lock = (n_rev - n_normal).clamp_min(0) / 4.0                                     # 기술이 몇 개 막혀 있나 (고정·도발·PP 소진 등)
        full = off_act[..., :3].amax(1)
        legal_off = torch.where(mv[..., None] > 0, off_act[..., :3], torch.full_like(off_act[..., :3], -1.0)).amax(1).clamp_min(0)
        lost = torch.stack([(full[:, 1] - legal_off[:, 1]).clamp_min(0), (full[:, 2] - legal_off[:, 2]).clamp_min(0)], -1)
        return torch.cat([leg[:, MOVE_ACTIONS], leg[:, TERA_ACTIONS], torch.stack([n_normal / 4.0, n_attack / 4.0, n_sw / 5.0, leg[:, TERA_ACTIONS].amax(1), one_move, lock], -1), legal_off, lost], -1)

    @staticmethod
    def _prob(ids, logits, allow=None):
        """상대 특성/도구 분포 [B,6,V]: 공개된 값은 원핫, 아니면 세트 추정 softmax (빈칸/<unk>/숨김 제외). ids [B,6], logits [B,6,V] (V = <unk>+2)
        allow [B,6,V] bool: 숨은 값의 후보를 이것으로 제한 (한 칸도 True가 없는 줄은 제한하지 않음)"""
        lg = logits.detach().float().clone()
        unk = lg.size(-1) - 2
        lg[..., 0] = -1e9
        lg[..., unk:] = -1e9
        if allow is not None:
            lg = lg.masked_fill(~allow & allow.any(-1, keepdim=True), -1e9)
        known = (ids >= 0) & (ids < unk)                    # 0 = 없다고 확인됨(소모/탁쳐서떨구기)도 확정: 원핫(0)이라 어떤 도구 확률도 0 (예전에는 추정 확률이 남아 스카프 확률이 붙었음)
        return torch.where(known[..., None], F.one_hot(ids.clamp(0, lg.size(-1) - 1), lg.size(-1)).float(), torch.softmax(lg, -1))

    def _expected_emb(self, kind, ids, q, B):
        """포켓몬 토큰 12개의 특성/도구 임베딩 [B*12, D]. 상대 쪽(뒤 6마리)에서 숨겨진 값(<unk>+1)만 분포 q [B,6,V]의 기대 임베딩 q @ 표로 바꾸고, 나머지는 원래 임베딩.
        표는 embed.weight + proj(feat)"""
        E = self.embeddings
        e = E._emb(kind, ids).view(B, 12, -1)
        w = E._table(kind)
        hidden = (ids.view(B, 12)[:, 6:] == E.hidden_ids[kind])[..., None]
        expected = (q @ w[: q.size(-1)].to(q.dtype)).to(e.dtype)
        return torch.cat([e[:, :6], torch.where(hidden, expected, e[:, 6:])], 1).view(B * 12, -1)

    def _matchup_feats(self, my_cat, my_num, my_mv, opp_cat, opp_num, opp_mv, guess, mult, stat, field_vec, q_opp, p_scarf, p_item, p_spe=None, p_order=None):
        B, K = my_cat.size(0), K_GUESS
        ar = torch.arange(B, device=my_cat.device)
        with torch.no_grad():
            M = self.matchup(my_cat, my_num, my_mv, opp_cat, opp_num, opp_mv, field_vec, q_opp, p_scarf, mult, opp_item_p=p_item, opp_spe_p=p_spe, opp_order_p=p_order)
            D, O, ent, entry_opp = M["def"], M["off"], M["entry_frac"], M["entry_opp"]    # 공개된 기술만 [B,6,24,4]
            Dp = self.matchup._pair(opp_cat, opp_num, guess["pseudo"], False, q_opp, my_cat, my_num, True, self.matchup._onehot(my_cat),
                                    att_mult=mult, entry=ent, cand_f=(entry_opp[..., 0], entry_opp[..., 1]), mid=guess["idx"], field=field_vec, att_item_p=p_item)     # [B,6(내),6K,4]
            w = guess["w"][:, None]                                                # [B,1,6(상대 o),K]
            dmg, ko = Dp[..., 1].view(B, 6, 6, K), Dp[..., 2].view(B, 6, 6, K)     # 후보별 데미지 비율/확정 KO [B,6(내 i),6(상대 o),K]
            H = torch.stack([1 - (1 - w * ko).prod(-1), (dmg * (w >= PLAUSIBLE)).amax(-1)], -1)   # [B,6,6,2] P_KO, 그럴듯한 최대 데미지
        act_m, act_o = my_num[:, :, NUM_ACTIVE].argmax(1), opp_num[:, :, NUM_ACTIVE].argmax(1)
        DS, OS = D.view(B, 6, 6, 4, 4), O.view(B, 6, 6, 4, 4)
        def_opp_act = DS[ar, :, act_o]                                             # [B,6(i),4,4] 상대 활성의 공개 기술이 내 포켓몬 i에게
        off_vs_opp_act = OS[ar, act_o]                                             # [B,6(i),4,4] 내 포켓몬 i의 기술이 상대 활성에게
        thr_on_my_act = DS[ar, act_m]                                              # [B,6(o),4,4] 상대 포켓몬 o의 공개 기술이 내 활성에게
        my_act_on_opp = OS[ar, :, act_m]                                           # [B,6(o),4,4] 내 활성 기술이 상대 포켓몬 o에게
        h_my, h_opp = H[ar, :, act_o], H[ar, act_m]                                # 상대 활성의 숨은 기술 -> 내 i / 상대 o의 숨은 기술 -> 내 활성 [B,6,6]
        mon_extra = torch.cat([
            torch.cat([_max_over_moves(def_opp_act), _max_over_moves(off_vs_opp_act), M["spd_my"][..., None], h_my, torch.zeros_like(stat)], -1),
            torch.cat([_max_over_moves(thr_on_my_act), _max_over_moves(my_act_on_opp), M["spd_opp"][..., None], h_opp, stat], -1)], 1)          # [B,12,15]
        mv_extra = torch.cat([off_vs_opp_act[..., :3], thr_on_my_act[..., :3]], 1)                                      # [B,12,4,3]
        mv_extra = torch.cat([mv_extra, torch.cat([M["fm_my"], M["fm_opp"]], 1)[..., None]], -1)                       # [B,12,4,4] + 선공 기대값
        bench_thr = DS[..., :3].amax((2, 3))[..., 1:]                                                                   # 후보 i가 상대 전체의 공개 기술에 맞는 최대 데미지/KO
        cand = torch.cat([_max_over_moves(def_opp_act), _max_over_moves(off_vs_opp_act), M["spd_my"][..., None], bench_thr, h_my], -1)         # [B,6,11]
        mon_extra = torch.cat([mon_extra, torch.cat([ent, torch.zeros_like(ent)], 1)[..., None]], -1)      # 진입 피해 비율 (상대 쪽 0)
        cand = torch.cat([cand, ent[..., None], entry_opp], -1)                                                         # [B,6,15]
        return D, O, H, mon_extra, mv_extra, cand, ar, act_m, M["exit_heal"]

    def _encode_turn(self, my_team_cat, my_team_num, my_move_num, opp_team_cat, opp_team_num, opp_move_num, field_vec, legal=None):
        if field_vec.size(-1) != self.field_proj[0].in_features:
            raise ValueError(f"field_vec 폭 {field_vec.size(-1)} != 모델 {self.field_proj[0].in_features}: 데이터를 현재 인코더로 다시 빌드")
        B, dev, d = my_team_cat.size(0), my_team_cat.device, self.d
        cat = torch.cat([my_team_cat[..., :CAT_SPECIES], opp_team_cat[..., :CAT_SPECIES]], 1).reshape(B * 12, CAT_SPECIES)
        num = torch.cat([my_team_num, opp_team_num], 1).reshape(B * 12, -1)
        mvn = torch.cat([my_move_num, opp_move_num], 1).reshape(B * 12, 4, -1)
        E = self.embeddings
        belief_logits = self.belief(opp_team_cat, opp_team_num)
        # 숨은 특성의 후보: 종이 가질 수 있는 특성만, 이미 등장한 포켓몬(수치 18번 '프리뷰로만 보임'이 0)은 등장 알림 특성 제외 (알림이 떴다면 공개됐을 것)
        # ponytail: 화학변화가스가 깔린 동안 등장해 알림이 막힌 경우는 구분하지 않음. 문제가 되면 추적기에서 따로 표시
        M_ = self.matchup
        ab_allow = M_.sp_ab[opp_team_cat[..., CAT_SPECIES].clamp(0, M_.sp_ab.size(0) - 1)] & ~(M_.ab_announce & (opp_team_num[..., NUM_PREVIEW_ONLY, None] < 0.5))
        q_opp, q_item = self._prob(opp_team_cat[..., CAT_ABILITY], belief_logits["ability"], ab_allow), self._prob(opp_team_cat[..., CAT_ITEM], belief_logits["item"])
        p_scarf = q_item[..., self.matchup.scarf]
        p_order = q_item[..., self.matchup.order_items]      # [B,6,4] 상대의 선제공격손톱/후공열매/뒤처지는꼬리/만복향로 확률
        p_spe = torch.softmax(belief_logits["spe"].detach().float(), -1) if self.belief.spe_on > 0 else None      # [B,6,5] 상대 스피드 세트 구간 확률
        p_item = q_item[..., self.matchup.prob_items]      # [B,6,7] 상대의 구애머리띠/안경/생명의구슬/돌격조끼/진화의휘석/기합의띠/두꺼운부츠 확률 -> 데미지 계산의 기대 배율 (숨은 도구에만 쓰임)
        parts = [E.species_proj(num[:, NUM_SPECIES_COLUMNS]), self._expected_emb("item", cat[:, CAT_ITEM], q_item, B), self._expected_emb("ability", cat[:, CAT_ABILITY], q_opp, B),
                 E.type_embed(cat[:, CAT_TYPE1]), E.type_embed(cat[:, CAT_TYPE2]), E.status_embed(cat[:, CAT_STATUS]), E.type_embed(cat[:, CAT_TERA_TYPE]), num[:, :NUM_SPECIES_COLUMNS.start], num[:, NUM_SPECIES_COLUMNS.stop:]]
        raw = E._emb("move", cat[:, CAT_MOVES])
        revealed = (mvn.abs().sum(-1) > 0)
        n_rev = revealed.float().sum(-1, keepdim=True) / 4.0
        stat = belief_logits["stat"].detach().float()
        mult = torch.exp(STAT_SCALE * stat).clamp(*MULT_RANGE)
        guess = self._top_guess(belief_logits, opp_team_cat, opp_move_num, opp_team_num)
        D, O, H, mon_extra, mv_extra, cand, ar, act_m, exit_heal = self._matchup_feats(my_team_cat, my_team_num, my_move_num, opp_team_cat, opp_team_num,
                                                                             opp_move_num, guess, mult, stat, field_vec, q_opp, p_scarf, p_item, p_spe, p_order)
        opp_act = opp_team_num[:, :, NUM_ACTIVE].argmax(1)
        # ---- 합법성: 토큰 플래그 + 요약 ----
        leg = torch.ones(B, 22, device=dev) if legal is None else legal.float()
        is_act = torch.zeros(B, 6, dtype=torch.bool, device=dev)
        is_act[ar, act_m] = True
        mon_flag = torch.ones(B, 12, device=dev)
        mon_flag[:, :6] = torch.where(is_act, torch.ones_like(leg[:, SWITCH_ACTIONS]), leg[:, SWITCH_ACTIONS])          # 활성은 해당 없음(1), 나머지는 교체 가능 여부
        mv_flag = torch.ones(B, 12, 4, device=dev)
        mv_flag[ar, act_m] = leg[:, MOVE_ACTIONS]                                                              # 내 활성 포켓몬의 기술 4칸만 합법성이 의미 있음
        off_act = O.view(B, 6, 6, 4, 4)[ar, opp_act][ar, act_m]                                      # [B,4,4] 내 활성의 기술 4칸이 상대 활성에게
        n_rev_act = (my_move_num[ar, act_m].abs().sum(-1) > 0).sum(-1).float()
        leg_g = torch.cat([self._legal_summary(leg, off_act, n_rev_act), field_vec[:, EFFECT_START:EFFECT_START + EFFECT_DIM], exit_heal[:, None]], -1)      # 합법성 요약 + 양쪽 활성의 효과 열 + 재생력 회복량
        mon_in = torch.cat(parts + [mon_extra.reshape(B * 12, MON_X), n_rev, mon_flag.reshape(B * 12, 1)], -1)
        mv_in = torch.cat([E.move_encoder(raw, mvn), raw, mvn, mv_extra.reshape(B * 12, 4, MV_EXTRA), mv_flag.reshape(B * 12, 4, 1)], -1)
        side = torch.arange(12, device=dev) // 6
        slot = torch.arange(12, device=dev) % 6
        active = (num[:, NUM_ACTIVE] > 0.5).long().view(B, 12)
        base = self.side_emb(side)[None] + self.slot_emb(slot)[None] * self.pos_gate[None, :, None] + self.act_emb(active)
        g = torch.cat([guess["w"].sum(-1, keepdim=True), (guess["w"][..., None] * guess["pseudo"]).sum(2),
                       (guess["w"][..., None] * E._emb("move", guess["idx"]).detach()).sum(2)], -1)
        mon = self.mon_proj(mon_in).view(B, 12, d) + base + self.role_emb.weight[0]
        mon = mon + torch.cat([torch.zeros_like(mon[:, :6]), self.hid_proj(g)], 1)
        if self.mon_moves:      # 기술 가방: 양쪽 같은 경로. 내 쪽은 전부 공개라 숨은 항이 0, 상대는 공개되면 실제 임베딩이 들어가고 숨은 칸 기대값은 그만큼 줄어듦
            bag = (raw * revealed[..., None]).sum(1).view(B, 12, -1)
            bag = bag + torch.cat([torch.zeros_like(bag[:, :6]), g[..., 1 + MOVE_NUM_DIM:].to(bag.dtype)], 1)     # g의 임베딩 부분
            mon = mon + self.bag_proj(bag)
        mv = self.move_proj(mv_in).view(B, 12, 4, d) + base[:, :, None] + self.mslot_emb.weight[None, None] * self.pos_gate[None, :, None, None] + self.role_emb.weight[1]
        fld = self.field_proj(field_vec).view(B, 3, d) + self.fld_emb.weight[None] + self.role_emb.weight[2]
        cls = self.cls.expand(B, 1, d) + self.role_emb.weight[3]
        x = torch.cat([mon, mv.reshape(B, 48, d), fld, cls], 1)
        mon_pad = (num[:, NUM_BASE_HP] == 0).view(B, 12)
        unrevealed = ~revealed.view(B, 12, 4) & ~mon_pad[:, :, None]
        x = torch.cat([x[:, MON_TOKENS], x[:, MOVE_TOKENS] + unrevealed.reshape(B, 48, 1) * self.unk_move, x[:, MOVE_TOKENS.stop:]], 1)
        pad = torch.cat([mon_pad, mon_pad[:, :, None].expand(B, 12, 4).reshape(B, 48), mon_pad.new_zeros(B, 4)], 1)
        pad_f = torch.zeros(B, 1, 1, N_TOK, device=dev, dtype=x.dtype).masked_fill(pad[:, None, None, :], float("-inf"))
        for li, layer in enumerate(self.layers):
            bias = self._bias(D, O, H, li).to(x.dtype)
            if self.pair_k:
                pb, pt = self.pair[li](x, mon_pad)
                bias = bias + pb.to(x.dtype)
                x = torch.cat([x[:, MON_TOKENS], x[:, MOVE_TOKENS] + pt.to(x.dtype), x[:, MOVE_TOKENS.stop:]], 1)
            mask = (bias + pad_f).reshape(B * self.n_heads, N_TOK, N_TOK)
            x = layer(x, src_mask=mask)
        out = self.norm(x)
        my_mon = out[:, MY_MON_TOKENS]
        return {"cls": out[:, CLS_TOKEN], "my_mon": my_mon, "active_mon": my_mon[ar, act_m], "opp_active_mon": out[:, OPP_MON_TOKENS][ar, opp_act],
                "active_mv": out[:, MY_MOVE_TOKENS].view(B, 6, 4, d)[ar, act_m], "belief_logits": belief_logits, "cand": cand,
                "field": field_vec, "act_m": act_m, "leg_g": leg_g, "leg_sw": leg[:, SWITCH_ACTIONS]}

    def _heads(self, enc, history, action_mask=None):
        B = history.size(0)
        lg = enc["leg_g"].to(history.dtype)
        latent = self.fusion(torch.cat([enc["cls"], history, lg, enc["active_mon"], enc["opp_active_mon"]], -1))
        cand = enc["cand"]
        ok = action_mask[:, SWITCH_ACTIONS] if action_mask is not None else torch.ones(B, 6, dtype=torch.bool, device=latent.device)
        act_feat = cand[torch.arange(B, device=latent.device), enc["act_m"]]
        best_off = torch.where(ok, cand[..., 4], torch.full_like(cand[..., 4], -1.0)).amax(1, keepdim=True).clamp_min(0)
        min_thr = torch.where(ok, cand[..., 7], torch.full_like(cand[..., 7], 9.0)).amin(1, keepdim=True)
        min_thr = torch.where(ok.any(1, keepdim=True), min_thr, torch.zeros_like(min_thr))
        mv_in = torch.cat([latent[:, None].expand(-1, 4, -1), enc["active_mv"], enc["active_mon"][:, None].expand(-1, 4, -1)], -1)
        sw_in = torch.cat([latent[:, None].expand(-1, 6, -1), enc["my_mon"], cand, lg[:, None].expand(-1, 6, -1), enc["leg_sw"][..., None].to(lg.dtype)], -1)
        mv, sw = self.move_score(mv_in), self.switch_score(sw_in).squeeze(-1)
        detail = torch.cat([mv[..., 0], mv[..., 1], sw, latent.new_full((B, self.ACTION_DIM - SWITCH_ACTIONS.stop), -1e9)], 1)    # 행동 순서: 기술, 테라 기술, 교체, 안 쓰는 칸
        type_logits = self.type_head(torch.cat([latent, act_feat, best_off, min_thr, lg], -1))
        if action_mask is not None:
            detail = detail.masked_fill(~action_mask, -1e9)
            no_move = ~(action_mask & ~self.is_switch).any(dim=1)
            no_switch = ~(action_mask & self.is_switch).any(dim=1)
            type_logits = type_logits.masked_fill(torch.stack([no_move, no_switch], dim=1), -1e9)
        lp_type = F.log_softmax(type_logits, -1)
        lp_move = F.log_softmax(detail.masked_fill(self.is_switch, -1e9), -1)
        lp_switch = F.log_softmax(detail.masked_fill(~self.is_switch, -1e9), -1)
        policy_logits = torch.where(self.is_switch, lp_type[:, 1:2] + lp_switch, lp_type[:, 0:1] + lp_move)
        bl = enc["belief_logits"]
        return {"policy_logits": policy_logits, "latent": latent, "value": self.value_head(latent),
                "hid_move": bl["move"], "hid_item": bl["item"], "hid_ability": bl["ability"], "hid_stat": bl["stat"], "hid_spe": bl["spe"]}

    def forward(self, my_team_cat, my_team_num, my_move_num, opp_team_cat, opp_team_num, opp_move_num, field_vec,
                history_state=None, action_mask=None, legal_mask=None):
        enc = self._encode_turn(my_team_cat, my_team_num, my_move_num, opp_team_cat, opp_team_num, opp_move_num, field_vec,
                                legal=legal_mask if legal_mask is not None else action_mask)
        cur = self._turn_vec(enc).unsqueeze(1)
        seq = cur if history_state is None else torch.cat([history_state.to(cur.dtype), cur], dim=1)
        out = self._heads(enc, self._history(seq)[:, -1], action_mask)
        out["history_state"] = seq
        return out

    def forward_sequences(self, obs, seq_index, time_index, n_seq, action_mask=None, legal_mask=None):
        enc = self._encode_turn(*obs, legal=legal_mask if legal_mask is not None else action_mask)
        tv = self._turn_vec(enc)
        T = int(time_index.max().item()) + 1
        turn_seq = tv.new_zeros(n_seq, T, tv.size(-1))
        turn_seq[seq_index, time_index] = tv
        return self._heads(enc, self._history(turn_seq)[seq_index, time_index], action_mask)

    def get_action(self, my_team_cat, my_team_num, my_move_num, opp_team_cat, opp_team_num, opp_move_num,
                   field_vec, history_state=None, action_mask=None, legal_mask=None):
        """legal_mask: 서버 요청 기반 순수 합법 마스크 (입력 특징용), action_mask는 로짓 마스킹용"""
        self.eval()
        with torch.no_grad():
            res = self.forward(my_team_cat, my_team_num, my_move_num, opp_team_cat, opp_team_num, opp_move_num,
                               field_vec, history_state, action_mask, legal_mask)
            probs = F.softmax(res["policy_logits"], dim=-1)
        return probs.argmax(-1).item(), probs, res["value"].item(), res["history_state"]


def build_model(cfg: dict) -> nn.Module:
    """구조 인자로 모델 생성: model 키가 v8인 엔티티 토큰 모델."""
    cfg = dict(cfg)
    kind = cfg.pop("model", None)
    if kind == "v8":
        return EntityPokemonNet(**cfg)
    raise ValueError(f"지원하지 않는 구조: {kind} (v1/v6/v9 구조는 제거됨)")


def save_ckpt(model: nn.Module, path: str):
    """가중치 저장 + 구조 인자를 <path>.cfg.json에 기록 (기본 구조 모델도 기록해 둠)"""
    torch.save(model.state_dict(), path)
    with open(path + ".cfg.json", "w", encoding="utf-8") as f:
        json.dump(getattr(model, "cfg", {}), f)


def model_from_ckpt(path: str, map_location="cpu") -> nn.Module:
    """<path>.cfg.json의 구조로 모델을 만들어 가중치 로드. 나중에 추가된 헤드(스피드 등)가 없는 옛 체크포인트는 그 부분만 초기값(꺼진 상태).
    모양이 다른 키는 load_state_dict가, 모델에 없는 키(다른 브랜치 체크포인트 등)는 여기서 에러"""
    model = build_model(json.load(open(path + ".cfg.json", encoding="utf-8")))
    _, unexpected = model.load_state_dict(torch.load(path, map_location=map_location), strict=False)
    if unexpected:
        raise ValueError(f"{path}: 이 코드의 모델에 없는 키 {len(unexpected)}개 (다른 브랜치 체크포인트?) {unexpected[:3]}")
    return model
