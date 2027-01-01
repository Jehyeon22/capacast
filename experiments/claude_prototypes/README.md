# Claude가 만든 실험용 시험 코드 (2026-12-26~27)

사용자가 직접 칠 코드가 아니라, 다음 단계를 정하기 전에 Claude가 미리 돌려 본 실험 코드다.
노트북(`notebooks/`)에 들어가는 본 코드와 구분하기 위해 따로 둔다.

## 실험: Bitbrains Rnd 데이터를 학습에 추가하면 L1·L2·L3가 좋아지는가

| 파일 | 하는 일 |
|---|---|
| `infer_cores.py` | Rnd 사본에 없는 코어 수를 CPU 사용량(MHz) ÷ 사용률(%)로 추정 (fastStorage에서 99.4% 정확) |
| `build_ds.py` | fastStorage + Rnd로 "최근 168시간 → 24시간 뒤" 줄을 만들어 `data/derived/`에 저장 |
| `exp_common.py` | 기간 나누기, 크기 보정, 채점 함수 |
| `exp_lgb.py` | L1 LightGBM (Bitbrains만 / + Rnd) |
| `build_ds_azure.py` | fastStorage + Azure VM 2017 무작위 2,000대로 줄을 만들어 `data/derived/dsaz_*`에 저장 |
| `exp_nn.py` | L2 MLP, L3 LSTM. 사용법: `exp_nn.py L2 fs 0,1,2` / `exp_nn.py L3 fs+rnd 0 12` |

실행 (프로젝트 폴더에서, CPU만 사용):
```bash
uv run python experiments/claude_prototypes/build_ds.py
uv run python experiments/claude_prototypes/exp_lgb.py
uv run python experiments/claude_prototypes/exp_nn.py L2 fs 0,1,2
```
torch와 lightgbm을 한 프로그램에서 같이 불러오면 맥에서 충돌(코드 139)이 나서 파일을 나눴다.

## 데이터
- Bitbrains Rnd 500대, 2013년 7월, 1시간 단위
- 받은 곳: https://huggingface.co/datasets/Salesforce/GiftEval/tree/main/bitbrains_rnd/H (공식 TU Delft 사이트가 응답하지 않아 사본 사용)
- 저장 위치: `data/bitbrains_rnd_gifteval/H/` (git에 넣지 않음)
- 원본 정리(중복 시각, 코어 0 기록 제거)가 안 된 1시간 평균 사본이다. 할당 메모리 값은 없다.

## 결과 (검증 09-01~05 분위수 점수, `results/experiment_extra_data_valid.csv`)
| 모델 | Bitbrains만 | + Rnd |
|---|---|---|
| L1 LightGBM | 0.0678 | 0.0663 (적중률 80%) |
| L2 MLP (시드 3개 평균) | 0.0693 | 0.0738 |
| L3 LSTM | 0.0767 (시드 1개) | 0.0811 (시드 3개, 최대 30회: 0.0858/0.0754/0.0822) |

여기의 L1은 L2·L3와 같은 줄(앞 191시간 기록이 있는 줄)만 써서, 점수표의 L1 최종(0.0663, 44만 줄)과 학습 줄이 다르다.

## 실험 2: Azure VM 2017을 학습에 추가 (2026-12-27)
- 받은 곳: https://huggingface.co/datasets/Salesforce/cloudops_tsf (`azure_vm_traces_2017/train_test.zip`, 1.4GB, VM 17,568대, 2016-11-15~12-15, 5분 단위)
- 저장 위치: `data/azure_vm_2017/` (git에 넣지 않음)
- 열 의미(값 분포로 확인): `target` = CPU 평균 사용률(%), `feat_static_real` = [코어 수, 메모리 GB, 배포 크기로 추정], `past_feat_dynamic_real` = [최소, 최대 사용률]
- 바꾼 방법: 필요 vCPU = 사용률 ÷ 100 × 코어 수, 5분 값을 1시간 평균. 30일을 꽉 채운 VM 중 무작위 2,000대(시드 0)
- 실행: `uv run python experiments/claude_prototypes/build_ds_azure.py 2000` 다음 `DS=dsaz uv run python experiments/claude_prototypes/exp_lgb.py` (exp_nn.py도 같은 방식, 두 번째 인자 `fs+rnd`가 "추가 데이터 포함"을 뜻함)

| 모델 | Bitbrains만 | + Azure 2,000대 |
|---|---|---|
| L1 LightGBM | 0.0678 | 0.0701 |
| L2 MLP (시드 3개 평균) | 0.0693 | 0.0773 |

둘 다 나빠짐. Azure VM은 평균 0.17코어(Bitbrains 0.33)이고 1코어 VM이 절반 이상이라 성격이 달라서로 추정.

## 실험 3: 학습 손실에 VM 크기 가중치 (2026-12-27)
- 이유: 학습은 VM 평균으로 나눈 값으로 해서 모든 VM이 같은 무게인데, 채점은 vCPU 단위라 바쁜 VM이 점수 대부분을 차지함
- 방법: 각 줄의 손실에 `sc ** WPOW`를 곱함 (`sc` = VM의 학습 기간 평균). WPOW=1이면 원래 vCPU 단위로 학습하는 것과 같음. 기본값 0 = 가중치 없음
- 실행: `WPOW=0.5 uv run python experiments/claude_prototypes/exp_lgb.py`, `WPOW=1 uv run python experiments/claude_prototypes/exp_nn.py L2 fs 0,1,2 30`
- 결과 (`results/experiment_loss_weight_valid.csv`):

| 모델 | 데이터 | 0 | 0.5 | 1 |
|---|---|---|---|---|
| L1 LightGBM | Bitbrains만 | **0.0678** | 0.0697 | 0.0790 |
| L1 LightGBM | + Rnd | **0.0663** | 0.0693 | 0.0763 |
| L2 MLP (시드 3개) | Bitbrains만 | **0.0693** | 0.0815 | 0.0845 |
| L2 MLP (시드 3개) | + Rnd | **0.0738** | 0.0821 | 0.0840 |

모두 나빠짐. 평균 오차(p50)는 좋아졌지만(L1 0.2297 → 0.2178) p10/p90 범위가 나빠짐. 가설(미확인): 사실상 바쁜 VM 수십 대만 보고 배워서 나머지 VM의 범위가 틀어짐

## 실험 4: 1시간 안 최댓값·흔들림 입력 (2026-12-27)
- 이유: 5분 원본을 1시간 평균으로만 줄여서 짧게 튀는 정보가 사라짐
- 데이터: `uv run python experiments/claude_prototypes/build_intrahour.py` → `data/derived/ds_intra.npy` (줄 수 x 48: 최근 24시간의 1시간 최댓값 24개 + 표준편차 24개, 마지막 칸이 예측 시점 24시간 전). Rnd 줄은 NaN (원본이 1시간 단위)
- 실행: `INTRA=1 uv run python experiments/claude_prototypes/exp_lgb.py` (Bitbrains만 돌림), `INTRA=1 uv run python experiments/claude_prototypes/exp_nn.py L2 fs 0,1,2 30`
- 결과 (`results/experiment_intrahour_valid.csv`): L1 0.0678 → 0.0677 (적중률 72.5% → 73.0%, 평균 오차 0.2297 → 0.2342), L2 0.0693 → 0.0697. 효과 없음
- 해석: 맞히는 값이 1시간 평균이라 그 안의 5분 튐은 채점에 안 들어감. L1의 max_24와 겹치는 정보도 많음

## 실험 5: L2 학습 기간 늘리기 (2026-12-27)
- 문제: L2는 191시간 전까지 기록이 필요해서 학습 줄이 08-20부터만 만들어짐 (원본은 08-12부터)
- 데이터: `uv run python experiments/claude_prototypes/build_ds_long.py 48` → `data/derived/dsl_*` (앞 48시간 기록만 있으면 줄로 씀, 빈 칸은 NaN). 학습 줄 20.4만 → 32.5만, 검증 줄은 같음
- exp_nn.py는 빈 칸이 있으면 그 줄의 평균으로 채우고 "기록 있는 비율" 칸을 추가함 (빈 칸 없는 ds에서는 동작 같음)
- 실행: `DS=dsl uv run python experiments/claude_prototypes/exp_lgb.py`, `DS=dsl uv run python experiments/claude_prototypes/exp_nn.py L2 fs 0,1,2,3,4 30`
- 결과: L1 0.0678 → 0.0676, L2 시드 5개 평균 0.0696 → 0.0777 (시드 하나가 0.0670이었지만 예외)

## 실험 6: L2 앙상블 (2026-12-27)
- exp_nn.py에 시드가 2개 이상이면 시드별 p10/p50/p90 예측을 평균 내 채점하는 `ENSEMBLE` 줄을 추가
- 결과 (`results/experiment_l2_ensemble_valid.csv`): 기존 데이터 0.0696 → **0.0687** (적중률 80.0%), 기간 늘림 0.0777 → 0.0741
- L2 최고지만 같은 줄의 L1(0.0678)보다 나쁨
