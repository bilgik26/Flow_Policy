# LIBERO 検証まとめ（ManiFlow/data/outputs）

`ManiFlow/data/outputs` の LIBERO 実行を時系列で整理したもの（2026-10-30 時点）。
学習設定はチェックポイント内の `cfg` から、学習中ロールアウトの推移は `wandb/run-*/*.wandb` から、事後評価は `eval_results/*/metrics_*.json` から取得した。
`.hydra/overrides.yaml` は事後評価の実行で上書きされているので、学習設定の参照には使えない。

## 共通設定

- ManiFlow image policy（`TimmObsEncoder`、R3M）。2026.08.21 の実行のみ Qwen3.5-0.8B エンコーダ
- horizon=10、n_obs_steps=2、n_action_steps=8、lr=2e-4、batch=128、seed=42、DALI ローダ、consistency loss なし
- 事後評価は flow steps=10、50 episodes/task

## 実行一覧

| 日付 | Suite | 主な条件 | エポック | 学習中ロールアウト SR | 事後評価（50 ep/task） |
|---|---|---|---|---|---|
| — (`libero_smoketest`) | libero_test | 動作確認 | 2 | — | 0.00（task 0、3 ep、100 step） |
| 07.23 | spatial | ベースライン（SRA なし、言語なし） | 1000 を設定、500 まで記録 | ep30 以降ほぼ 1.00（task 0,1 のみ） | ep50 全体 **0.848**／ep500 の task 7,9: 0.38, 0.60 |
| 07.25 | spatial | SRA（初期実装、block_out_s=3） | 100 | ep50 1.00 | ep50 全体 **0.852** |
| 07.26 | spatial | SRA（mask_ratio=1.0、teacher_t=sra、sml1） | 100 | ep50 1.00 | ep50 全体 **0.844** |
| 07.27 | all4 | ベースライン、**言語なし** | 500 を設定、120 で停止 | 約 0.60（goal ≈ 0.0–0.15） | — |
| 07.31 | all4 | ベースライン、**言語あり** | 100 | 0.81 → 0.91–0.96 | ep99: goal **0.890**、10 **0.804** |
| 08.01 | all4 | 言語 + SRA（mask 1.0、DTS/AS なし） | 101 | 最大 0.925、ep100 0.863 | ep100: goal **0.848**、10 **0.768** |
| 08.02 | all4 | 言語 + SRA（mask 0.25、DTS + AS + teacher_mask） | 101 | ep100 0.900 | ep100: goal **0.870**、10 **0.742** |
| 08.03 | all4 | 言語 + SRA（mask 1.0）+ **weight schedule** | 101 | ep100 0.925 | ep100: goal **0.904**、10 **0.782** |
| 08.08 | all4（seen/unseen split） | 言語あり、SRA なし | 101 | seen 0.90–0.95、unseen ≈ 0 | — |
| 08.21 | all4（seen/unseen split） | **Qwen3.5-0.8B エンコーダ**（埋め込みキャッシュ）、言語なし、EMA decay schedule | 51 | seen 0.71（ep50）、unseen 0 | — |
| 08.28 | all4（seen/unseen split） | 言語 + SRA（block_out_t=7、teacher_horizon_shift=1）、action_patch_size=1、EMA 固定 0.999 | 101 | seen **0.988**（ep100）、unseen 0.013 | — |

略語：SRA = self-representation alignment loss、DTS = `sra_dual_time_scheduling`、AS = `sra_attention_separation`。

### 学習中ロールアウトの条件

- 07.23–07.26（spatial）：task 0,1 × 10 ep。サチりやすく、比較には事後評価を使う
- 07.27–08.03（all4）：各 suite の task 0,1 × 10 ep（計 80 ep）。`test_mean_score` は 4 suite の平均
- 08.08 以降（seen/unseen split）：各 suite 10 task のうち 2 task を学習から除外（`task_split_seed=0`）。学習済みタスクから 2 task（seen）と除外した 2 task（unseen）を、それぞれ 10 ep でロールアウトする。`test_mean_score` は seen と unseen を合わせた平均なので、07.31 以前の値（≈0.9）とは比べられない

| suite | unseen（学習から除外） | seen 評価 |
|---|---|---|
| spatial | 5, 7 | 0, 1 |
| object | 5, 7 | 0, 9 |
| goal | 3, 7 | 2, 6 |
| 10 | 2, 3 | 5, 7 |

## 事後評価のタスク別 SR

### libero_spatial（ep50）

| 実行 | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 | 平均 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 07.23 ベースライン | .96 | .94 | 1.0 | 1.0 | .94 | .88 | .94 | **.24** | .94 | .64 | .848 |
| 07.25 SRA 初期 | .96 | .98 | 1.0 | .98 | .84 | .84 | .96 | **.36** | .92 | .68 | .852 |
| 07.26 SRA | 1.0 | .92 | .98 | 1.0 | .86 | .84 | 1.0 | **.30** | .90 | .64 | .844 |

### libero_goal / libero_10（all4 学習、ep99–100）

| 実行 | goal | goal で低いタスク | 10 | 10 で低いタスク |
|---|---|---|---|---|
| 07.31 ベースライン + 言語 | .890 | t0 .66、t3 .78 | .804 | t8 .48、t0 .72 |
| 08.01 SRA | .848 | t9 .68、t1 .70、t6 .72 | .768 | t8 .18、t2 .64 |
| 08.02 SRA + DTS/AS | .870 | t9 .68、t3 .70 | .742 | t8 .18、t0 .64 |
| 08.03 SRA + weight schedule | **.904** | t3 .78 | .782 | t8 .16、t3 .70 |

## 所見

1. **言語条件付けは all4 で必須。** 言語なし（07.27）では libero_goal が ≈0（同じシーンで指示だけが違うため）。言語ありにすると（07.31）学習中 SR が 0.60 から 0.91–0.96 に上がった
2. **SRA の効果は、今のところ誤差の範囲。** spatial は 0.844–0.852 で差がない。all4 の goal では weight schedule 版（08.03）だけがベースラインをわずかに上回った（+1.4pt）。libero_10 は SRA を入れた 3 条件すべてでベースラインを下回った（−2.2 〜 −6.2pt）。どれも seed は 1 つだけで、50 ep/task × 10 task の二項誤差は約 ±1.5–2pt
3. **libero_10 の task 8 が SRA で崩れる。** ベースライン 0.48 に対し SRA 系は 0.16–0.18。libero_10 の差の大部分はこのタスクで説明できる
4. **spatial の task 7 と 9 が一貫して弱い**（0.24–0.36、0.64–0.68）。ep500 まで学習しても 0.38、0.60 にとどまり、学習量では解決しない
5. **未学習タスクへの汎化はほぼゼロ。** seen/unseen split の 3 実行すべてで unseen SR は 0–0.05。08.28（SRA + 時間シフト teacher）は seen 0.988 まで上がったが、unseen は改善しなかった
6. **Qwen3.5-0.8B エンコーダ（08.21）は R3M より明確に弱い。** ep50 の seen SR は 0.71 で、R3M（08.08）の同じ時点の 0.95 を下回る。ただし言語条件付けと EMA の設定も異なるので、エンコーダ単独の比較ではない
7. 07.23 のチェックポイント名 `test_mean_score=1.0000` などは学習中ロールアウト（2 task）の値で、suite 全体の性能ではない

## 未実施・注意点

- seed は全実行で 42 のみ。SRA の差を主張するには複数 seed が必要
- all4 の事後評価は goal と 10 だけで、spatial と object は未評価
- 08.08 / 08.21 / 08.28 は事後評価（50 ep）を実施していない
- 07.27 は 500 epoch の設定で 120 epoch 付近で止まっている。07.23 も 1000 epoch の設定で wandb の記録は 500 まで
