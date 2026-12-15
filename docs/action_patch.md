# Action Patchify: DiTXのaction-horizonトークンをpatch化する

このドキュメントは、`DiTX`（`ManiFlowTransformerImagePolicy` が使うflow-matchingトランスフォーマー本体、`maniflow/model/diffusion/ditx.py`）に追加した `patch_size`（policy側の設定名は `action_patch_size`）についてまとめたものです。生のaction系列 `(B, T, D)` を `p` ステップずつまとめて `(B, T/p, D)` 相当の粒度のトークン列としてトランスフォーマーに入力できるようにする機能で、ViTの画像パッチ化のaction-horizon版です。

`use_sra=false` / `use_sra=true & sra_mask_ratio>=1`（マスキングなしの素のSRA） / `use_sra=true & sra_mask_ratio<1`（[SRA/DTS/AS](sra_dts_as.md) のマスク付き経路）の3パターンで、patchifyが実際にどう作用するかを数式付きで整理します。

## 0. 記号

| 記号 | 意味 |
|---|---|
| `B` | バッチサイズ |
| `T` | action horizon（`policy.horizon`、LIBEROでは既定10） |
| `D` | action次元（`action_dim`） |
| `p` | `action_patch_size`（既定1 = patchifyなし） |
| `N` | patch数 = `T / p`（`DiTX.__init__` で `T % p == 0` をassert） |
| `H` | トランスフォーマーの隠れ次元（`n_emb`） |
| `g` | SRA/DTSのノイズレベルグループ数（`len(normalize_mask_ratios(sra_mask_ratio))`） |

`p = 1` のとき常に `N = T` となり、以下の式はすべて変更前の（patchifyなしの）挙動に厳密に一致します——このドキュメントの変更は既存configのデフォルト挙動を一切変えません。

## 1. Patchify / un-patchify 自体（`DiTX.forward` 内、use_sra の値によらず共通）

`DiTX.forward` に渡される `sample`（flowの `x_t` など、実際のaction空間のテンソル）は常に生解像度 `(B, T, D)` です。まずこれを非重複の `p` ステップ窓でreshapeします（`sample.reshape(B, N, p*D)`、ViTの `Conv2d(stride=patch_size)` の1次元・非畳み込み版に相当）:

```
x'[b, i, :] = concat( x[b, i*p], x[b, i*p+1], ..., x[b, i*p+p-1] )   for i = 0, ..., N-1
```

これを線形層 `W_emb ∈ R^{H×(pD)}` で埋め込み、patch位置埋め込み `pos_i ∈ R^H` を足す:

```
z[b, i, :] = W_emb x'[b, i, :] + b_emb + pos_i        z ∈ R^{B×N×H}
```

トランスフォーマーの `n_layer` 個のブロックは、以降 `T` 個ではなく `N` 個のトークン `z` に対して自己注意・cross注意を行います（`ditx_block.py` 自体はトークン数に依存しない実装なので変更不要）。

最終層で `p*D` 次元に射影してから、逆reshapeで生解像度に戻します:

```
y'[b, i, :] = FinalLayer(z[b, i, :]) ∈ R^{pD}
y[b, i*p+k, :] = y'[b, i, kD:(k+1)D]   for k = 0, ..., p-1      y ∈ R^{B×T×D}
```

つまり `DiTX.forward` の入出力contract（`(B,T,input_dim) -> (B,T,output_dim)`）はpatchifyの有無によらず不変で、内部のトークン数だけが `T` から `N=T/p` に減ります。self-attentionのコストは `O(T^2)` から `O(N^2) = O((T/p)^2)` に下がります。

## 2. `use_sra=false`

`timestep`/`target_t` はサンプルごとのスカラー `(B,)` として渡され、全トークンに一様ブロードキャストされます:

```
t_emb[b] = MLP(sinusoidal(t[b]))
time_c[b, i, :] = Adaptor(t_emb[b], target_t_emb[b])   for i = 0, ..., N-1  （全 i で同じ値）
```

グループ分割・attention separationは一切関与しません。patchifyは1節の埋め込み/出力ヘッドの変更のみで完結し、`compute_loss` 側（`get_flow_velocity`/`get_consistency_velocity`）はそもそも `sample`/`v_target` を `(B,T,D)` のまま扱うので**無変更**です。

## 3. `use_sra=true` かつ `sra_mask_ratio` が単一グループに正規化される場合（既定 `1.0`。「素のSRA」、`sra_num_mask_groups == 1`）

`compute_loss` の `sra_active_mask = use_sra and sra_num_mask_groups > 1` が `False` になるため、студент側のflow forwardは2節と全く同じ経路（スカラー `timestep`/`target_t`、`group_ids=None`）を通ります。

追加されるのはteacher（EMA）のforward計算とalignment lossだけです。studentの中間ブロック出力 `h_student` とteacherの中間ブロック出力 `h_teacher` は、どちらも同じ `DiTX`（`patch_size=p` で共通）を通るため、両方とも **patch解像度** になります:

```
h_student, h_teacher ∈ R^{B × N × H}          (N = T/p)
```

alignment loss（`_sra_align_loss`、smooth-L1/L2/L1/cos）はこの `N` トークン軸上で計算されます。`sra_teacher_horizon_shift = s` を指定した場合:

```
L_sra = Loss( h_student[:, 0:N-s, :],  h_teacher[:, s:N, :] )
```

このため `__init__` の入力検証も `0 <= s < T` ではなく `0 <= s < N = T // action_patch_size` に変更しました（`num_action_patches` としてpolicyに保持）。`p=1` なら `N=T` なので既存の境界チェックと完全に一致します。

## 4. `use_sra=true` かつ `sra_mask_ratio < 1`（`sra_num_mask_groups > 1`。SRA/DTS/ASのマスク付き経路）

ここが今回作り込んだ部分です。`sra_active_mask=True` になり、`_build_sra_dts_mix`/`_compute_sra_teacher_repr` が主となるflow forwardの入力そのものを複数ノイズレベル混合系列に置き換えます（[sra_dts_as.md](sra_dts_as.md) 参照）。

**課題**: グループ割り当て（どのノイズレベルを使うか）はもともと生タイムステップ単位 `γ_raw ∈ {1,...,g}^{B×T}` で作られていました。一方DiTXがpatchifyされていると、1つのpatchトークンは `p` 個の生タイムステップをまとめて1本のベクトルに埋め込んでしまうため、**1つのpatchの中で異なるグループ（＝異なるノイズレベル）が混在すると、そのトークンが「どのノイズレベルなのか」を条件付けできず、per-token timestep/attention separation maskのトークン数（`N`）ともサイズが合わずクラッシュします**。

**解決（案A）**: グループ割り当てを最初から **patch解像度** `γ ∈ {1,...,g}^{B×N}` で作り、action空間（生解像度）の混合にだけ `p` 回複製して使う、という2段構えにしました。

### 4.1 グループ割り当て

```
γ[b, i]      ~ build_group_mask(ratios, N)          (B, N)   i = 0, ..., N-1
γ_raw[b, j]  = γ[b, floor(j/p)]                       (B, T)   j = 0, ..., T-1   （repeat_interleave）
```

`γ_raw` は構造的に「patch境界をまたいでグループが変わらない」ことが保証されます（`γ` から複製しているだけなので）。

### 4.2 グループごとのタイムステップ（Dual-Time Scheduling）

グループ `k = 1,...,g` ごとに独立（`sra_dual_time_scheduling=true`時）あるいは共有の `t^{(k)} ∈ R^B` をサンプル。

### 4.3 混合action（x空間、生解像度 `T`）

```
x_t^{(k)}[b, j, :] = (1 - t^{(k)}_b) * x0[b,j,:] + t^{(k)}_b * x1[b,j,:]     (linear_interpolate)
x_t_mixed[b, j, :] = x_t^{(γ_raw[b,j])}[b, j, :]
```

`x_t_mixed` は `DiTX.forward` に `sample=` としてそのまま渡り、1節のpatchify（`(B,T,D) -> (B,N,pD)`）を内部で受けます。`γ_raw` の構成により、各patchの `p` 個の生ステップは必ず同一グループ由来なので、1トークンの中で異なるノイズレベルが混ざることはありません。

### 4.4 混合conditioning（patch解像度 `N`）

```
t_mixed[b, i]        = t^{(γ[b,i])}_b
target_t_mixed[b, i] = target_t^{(γ[b,i])}_b        (flow分岐では常に0)
```

どちらも `(B, N)` で、`DiTX.forward` の `timestep.dim()==2` 分岐にそのまま入り、patch化後のトークン数 `N` と一致します（旧実装は `(B, T)` を渡していたため、`p>1` だとここで `N` と `T` が食い違いクラッシュしていました）。

### 4.5 Attention Separation（patch解像度 `N`）

`group_ids=γ`（patch解像度）を `DiTX.forward` に渡すと、`build_attention_separation_mask` が

```
M[b, i, j] = 1 (遮断)  iff  γ[b,i] != γ[b,j]         M ∈ {0,1}^{B×N×N}
```

を作り、self-attentionで異なるグループのpatchトークン同士が互いを見られないようにします（vis/lang contextへのcross-attentionは対象外、[sra_dts_as.md](sra_dts_as.md) と同じ）。

### 4.6 Teacher（EMA）側

`_compute_sra_teacher_repr` も同じ2段構え（x空間の混合には `γ_raw`、conditioning/`group_ids` には `γ`）です。`sra_teacher_t` の3モードすべて（`self_flow`/`same`/`sra`）で対応済み:

- `self_flow`: `t_teacher` はグループ間 `max` を取った単一スカラーを全 `N` トークンに一様展開するだけ（`γ`/`γ_raw` に依存しない）ので `.expand(-1, N)` に変更するだけで足ります。`x_t_teacher` の混合（`teacher_branch` と `x_1` の合成）には `γ_raw` を使用。
- `same`: student と全く同じ `x_t_mixed`/`t_mixed` を再利用するのでそのまま。
- `sra`: グループごとに独立した揺らぎ `t^{(k)} + U(0, sra_t_max)` を足してから、`x` 空間の混合は `γ_raw`、`t_teacher` の混合は `γ` で行う。

teacherの中間表現 `h_teacher` も結局 `(B, N, H)` になり、studentの `h_student`（4.5節までの経路で得られる、同じく `(B,N,H)`）とalignment lossで直接比較できます。3節の `sra_teacher_horizon_shift` の扱い（`0 <= s < N`）もここに共通して適用されます。

### 4.7 まとめの対応表

| テンソル | 解像度 | 理由 |
|---|---|---|
| `sample`（`x_t_mixed`, `x_t_teacher`） | 生解像度 `T` | 実際のaction空間のテンソル。`DiTX.forward` が内部でpatchifyする |
| `γ_raw`（x空間の混合専用） | 生解像度 `T` | `x` 系列を混合するために `γ` を複製しただけ |
| `timestep`/`target_t`（`t_mixed`, `t_teacher` 等） | patch解像度 `N` | `DiTX` の per-token conditioning はpatch後のトークン数に一致させる必要がある |
| `group_ids`（attention separation用） | patch解像度 `N` | attention maskのサイズは `N×N` |
| 中間表現 `h_student`/`h_teacher` | patch解像度 `N` | トランスフォーマーが実際に処理するトークン数そのもの |

### 4.8 意味的な注意

`p > 1` にすると、1つの「ノイズレベルの単位」が生タイムステップ1つ分ではなく、連続する `p` ステップのpatch単位になります。`p` を大きくするほど、1系列内でのノイズレベルの切り替わりは粗く（ブロック的に）なります。これはSiT-SRA_DTS_ASの元設計（画像パッチ単位でグルーピングし、生ピクセル単位ではグルーピングしない）とむしろ整合的な挙動です。

## 5. 設定・実行例

```yaml
# maniflow_image_timm_policy_libero.yaml
policy:
  action_patch_size: 1   # 1,2,5,10 のいずれか（horizon=10の約数）
```

```bash
# patchifyのみ（use_sra=false、既定）
bash scripts/train_eval_libero.sh 0,1,2,3 42 libero_all4_dali_main train libero_all4 \
    policy.action_patch_size=2

# 素のSRA + patchify
bash scripts/train_eval_libero.sh 0 42 sra_patch_run train libero_spatial \
    policy.use_sra=true policy.sra_mask_ratio=1.0 policy.action_patch_size=2

# SRA/DTS/AS（マスク付き）+ patchify
bash scripts/train_eval_libero.sh 0 42 sra_dts_patch_run train libero_spatial \
    policy.use_sra=true policy.action_patch_size=2
    # sra_mask_ratio はconfigの既定 0.25 のまま
```

## 6. 検証内容

- `DiTX` 単体: `patch_size ∈ {1,2,5,10}`（`horizon=10`）でforward出力shapeが常に `(B,T,D)` に戻ること、勾配が有限に流れること、`horizon % patch_size != 0` で `AssertionError` になることを確認。
- `ManiFlowTransformerImagePolicy._build_sra_dts_mix` / `_compute_sra_teacher_repr` / `_sra_align_loss`: `action_patch_size ∈ {1,2,5}` × `sra_mask_ratio ∈ {1.0, 0.25}` × `sra_teacher_t ∈ {self_flow, same, sra}`（マスクありのときのみ3モード）の全組み合わせで、`t_mixed`/`target_t_mixed`/`group_ids` が期待通り `(B, N)`、`group_ids_raw`/`x_t_mixed` が `(B, T)` になること、モデルforward・teacher forward・alignment lossまで一気通貫でエラーなく実行でき、勾配が有限であることを確認。
- `sra_teacher_horizon_shift` の境界（`0 <= s < N`）が `action_patch_size` に応じて正しく計算されることを確認（例: `T=10, p=2` なら `N=5` なので有効範囲は `[0,5)`）。
- `p=1` のとき、上記すべての経路がpatchify追加前のテンソル形状・分岐と完全に一致すること（`N=T` になるため、コード上も同一分岐を通る）。
