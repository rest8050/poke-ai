# 표준 학습 데이터 목록 (쉼표 구분). 학습 스크립트는 이 파일을 source해서 TRAIN_DATA를 쓸 것.
# (2026-11-27) ENC_VERSION 3으로 재빌드한 27개 파일 (logs/rebuild_enc2.sh, 공유 저장소 poke-ai/data/enc2). 평가 파일(d7_ho, d6_ho, dg5)은 data/enc2/eval.
# enc1/npz는 삭제됨 (enc1/eval은 main_e1 평가용으로 남음). 새 수집분/DAgger는 data/enc2/npz에 넣으면 자동 포함 (구 v1 데이터는 data/base_v1에 격리)
E2=C:/Users/lsh/Desktop/orcl_server/poke-ai/data/enc2
TRAIN_DATA=$(ls $E2/npz/*.npz | paste -sd, -)
