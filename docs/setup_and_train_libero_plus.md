# Flow_Policy × LIBERO-plus セットアップ・学習・評価ガイド（libero_plus_robustness 法）

> **対象:** LIBERO の学習・評価には現在 2 つの方法がある。
>
> - **`seen_unseen` 法**（既存, `task=libero_all4`）: 各 suite の LIBERO タスクの一部を
>   学習から完全に除外し、それらを "unseen"、学習に使ったタスクの一部を "seen" として
>   ライブでロールアウト評価する。手順は [`docs/setup_and_train_libero.md`](./setup_and_train_libero.md)、
>   実行は `scripts/train_eval_libero.sh` / `scripts/eval_checkpoint_libero.sh`（`.venv-libero`）。
> - **`libero_plus_robustness` 法**（本ドキュメント, `task=libero_all4_plus`）: LIBERO の
>   デモデータを **100% 学習に使い**（held-out タスクなし、val_loss なし）、代わりに
>   ロールアウトのたびに [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus)
>   （7 摂動カテゴリ × 数百〜数千の摂動バリアントを持つ LIBERO の drop-in 置き換え）で
>   摂動ロバスト性を測る。摂動カテゴリ（Camera Viewpoints, Robot Initial States,
>   Language Instructions, Light Conditions, Background Textures, Sensor Noise,
>   Objects Layout）ごとに、4 suite（spatial/object/goal/10）をプールした中から
>   固定シードで 10 エピソードをサンプリングし（学習が進んでも毎回同じバリアントが
>   選ばれる）、1 エピソードずつロールアウト（LIBERO-plus 自身のプロトコル通り、
>   バリアント 1 つ = 完全に指定された 1 トライアル）して
>   `mean_<category>_success_rates` を報告する。実行は
>   `scripts/train_eval_libero_plus.sh` / `scripts/eval_checkpoint_libero_plus.sh`
>   （**別 venv `.venv-libero-plus`** が必要 — 理由は次項）。

## なぜ別 venv が必要か

LIBERO-plus は vanilla LIBERO と**同じパッケージ名** `libero`（同じ import path
`libero.libero`）の drop-in 置き換えであり、1 つの venv には同時にインストールできない。
`seen_unseen` 法のロールアウト（`LiberoRunner`, `LiberoImageDataset` の
`val_tasks_per_suite>0` 分岐）は vanilla LIBERO（各 suite ~10 タスク、task_id が
"seen"/"unseen" タスクの識別子として使われる）を前提にしているため、
`.venv-libero` を LIBERO-plus に置き換えると壊れる。よって
`.venv-libero`（seen_unseen 法, vanilla LIBERO, robosuite==1.4.1）とは別に、
`.venv-libero-plus`（libero_plus_robustness 法, LIBERO-plus, robosuite==1.4.0 —
LIBERO-plus 自身の `requirements.txt` が指定するバージョン）を作成する。

`~/.libero-plus/config.yaml`（`LIBERO_CONFIG_PATH` で明示的に切り替え）に
LIBERO-plus の `benchmark_root`/`bddl_files`/`assets` 等を書き、vanilla 側の
`~/.libero/config.yaml`（`.venv-libero` が読む）とは完全に分離してある
（両 venv は同じ `$HOME` を共有するため、分離しないと衝突する）。

> **ハマりどころ:** 既存 `.venv-libero` を `rsync` でまるごとコピーして
> `.venv-libero-plus` を作る場合、`bin/activate` や `bin/pip` などの
> コンソールスクリプトは venv 作成時の**絶対パスがハードコードされている**ため、
> コピーしただけでは中身が古い venv (`.venv-libero`) を指したままになる
> （`source .venv-libero-plus/bin/activate` しても実際には `.venv-libero` が
> activate されてしまう）。`.venv-libero-plus/bin/*` と `pyvenv.cfg` 内の
> 絶対パス文字列を新しいパスに書き換える必要がある（本サーバーでは
> `/home/bilgehan.sakai/Flow_Policy/.venv-libero` と
> `/storage/home/bilgehan.sakai/Flow_Policy/.venv-libero` の 2 通りの表記が
> 混在している点に注意 — bind mount で両方とも同じ実体を指す）。

## セットアップ手順（本サーバーで実行済み、2026-09-06）

### 1. venv の複製とパス修正

```bash
cd /storage/home/bilgehan.sakai/Flow_Policy
rsync -a .venv-libero/ .venv-libero-plus/

# bin/* と pyvenv.cfg 内の絶対パスを書き換える（上記の「ハマりどころ」参照）。
# "-plus" が既に付いている箇所を二重に付けないよう、否定先読みで1回だけ置換する。
OLD="/home/bilgehan.sakai/Flow_Policy/.venv-libero"
grep -rlZ -F "$OLD" .venv-libero-plus/bin .venv-libero-plus/pyvenv.cfg \
  | xargs -0 -r perl -pi -e "s{\Q$OLD\E(?!-plus)}{$OLD-plus}g"
```

### 2. LIBERO-plus のクローン・インストール（ホスト上、コンテナ内）

```bash
cd /storage/home/bilgehan.sakai
git clone https://github.com/sylvestf/LIBERO-plus.git

export CODEBASE_DIR="/home/bilgehan.sakai"
SIF="$CODEBASE_DIR/singularity/sif/flow_policy_robocasa.sif"
singularity exec --nv \
    --bind "$CODEBASE_DIR:/home/bilgehan.sakai" \
    --bind "/storage/home/bilgehan.sakai:/storage/home/bilgehan.sakai" \
    --bind "$HOME/.cache:/root/.cache" \
    "$SIF" \
    bash -c "
        PY=/storage/home/bilgehan.sakai/Flow_Policy/.venv-libero-plus/bin/python
        \$PY -m pip uninstall -y libero
        \$PY -m pip install 'robosuite==1.4.0'
        \$PY -m pip install --config-settings editable_mode=compat \
            -e /storage/home/bilgehan.sakai/LIBERO-plus
        \$PY -m pip install bddl easydict cloudpickle gym 'imageio[ffmpeg]' wand scikit-image decord
    "
```

> **重要:** venv 内の `pip`/`uv` コマンドを `source activate` 後にそのまま呼ぶと、
> （特に `uv pip` は uv 自身のプロジェクトルート判定を優先するため）意図しない
> venv に対して実行されることがある。インストール作業は必ず venv の
> **絶対パスの python バイナリ**（`.venv-libero-plus/bin/python -m pip ...`）を
> 直接呼び出すこと。

### 2-1. ImageMagick (`wand`) — root なしでの対処

LIBERO-plus の `libero/libero/envs/env_wrapper.py` はモーションブラー系の
Sensor Noise 摂動用に `wand`（ImageMagick バインディング）を**モジュール読み込み時に
無条件 import** している。つまり Sensor Noise 以外のカテゴリでも
`OffScreenRenderEnv`（`LiberoEnv` が内部で使う）を import した時点で
`libMagickWand` 共有ライブラリが必要になる。README の `apt install
libmagickwand-dev` は非 root のコンテナ内では実行できないため、
user-space の micromamba で代替する:

```bash
/home/bilgehan.sakai/.local/bin/micromamba create -y -n libmagickwand -c conda-forge imagemagick
```

学習・評価スクリプトは起動時にこの env の lib を
`MAGICK_HOME`/`LD_LIBRARY_PATH` として渡す
（`scripts/train_eval_libero_plus.sh` / `scripts/eval_checkpoint_libero_plus.sh`
に実装済み）。単体で確認する場合:

```bash
MAGICK_ENV="/storage/home/bilgehan.sakai/.local/share/mamba/envs/libmagickwand"
MAGICK_HOME="$MAGICK_ENV" LD_LIBRARY_PATH="$MAGICK_ENV/lib" python -c "import libero.libero"
```

### 3. `torch.load(weights_only=False)` パッチ（vanilla LIBERO と同じ理由）

```bash
sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' \
    /storage/home/bilgehan.sakai/LIBERO-plus/libero/libero/benchmark/__init__.py
```

### 4. LIBERO-plus 設定ファイルの事前作成

```bash
LIBERO_PLUS_PKG="/storage/home/bilgehan.sakai/LIBERO-plus/libero/libero"
mkdir -p ~/.libero-plus
cat > ~/.libero-plus/config.yaml <<EOF
benchmark_root: ${LIBERO_PLUS_PKG}
bddl_files: ${LIBERO_PLUS_PKG}/bddl_files
init_states: ${LIBERO_PLUS_PKG}/init_files
datasets: ${LIBERO_PLUS_PKG}/datasets
assets: ${LIBERO_PLUS_PKG}/assets
EOF
```

### 5. アセットのダウンロード・展開

[HuggingFace の `Sylvest/LIBERO-plus`](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main)
から `assets.zip`（~6.4GB、新規オブジェクト/テクスチャ数百点）を取得し、
zip 内のネストされたパスから `assets/` を `LIBERO-plus/libero/libero/assets/` に展開する。

```bash
curl -L -o assets.zip \
    "https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip"
unzip -q assets.zip -d extracted
# zip 内は
# inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets/...
# のようにネストされている
mv extracted/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets \
    /storage/home/bilgehan.sakai/LIBERO-plus/libero/libero/assets
```

### 6. 動作確認

```bash
export CODEBASE_DIR="/home/bilgehan.sakai"
SIF="$CODEBASE_DIR/singularity/sif/flow_policy_robocasa.sif"
singularity exec --nv \
    --bind "$CODEBASE_DIR:/home/bilgehan.sakai" \
    --bind "/storage/home/bilgehan.sakai:/storage/home/bilgehan.sakai" \
    --env MUJOCO_GL=osmesa --env PYOPENGL_PLATFORM=osmesa \
    --env LIBERO_CONFIG_PATH="$HOME/.libero-plus" \
    "$SIF" \
    bash -c "
        source /storage/home/bilgehan.sakai/Flow_Policy/.venv-libero-plus/bin/activate
        python -c '
from libero.libero import benchmark
suite = benchmark.get_benchmark_dict()[\"libero_spatial\"]()
print(\"libero_spatial n_tasks:\", suite.n_tasks)   # 2402 なら成功 (vanilla LIBERO は 10)
'
    "
```

## 学習・評価の実行

```bash
# 学習 (4-GPU DDP)
bash scripts/train_eval_libero_plus.sh 0,1,2,3 42 my_run train

# チェックポイント単体評価 (最新 epoch)
bash scripts/eval_checkpoint_libero_plus.sh 1 ManiFlow/data/outputs/.../my_run_seed42 latest
```

## 実装メモ

- `maniflow/common/libero_plus_split.py`: `libero/libero/benchmark/task_classification.json`
  （LIBERO-plus が同梱、各 task_id を 7 摂動カテゴリに分類）を読み、4 suite をプールして
  カテゴリごとに固定シードで `episodes_per_category` 個をサンプリングする
  （`training.seed` とは独立 -- 学習を再実行しても毎回同じバリアントが選ばれる）。
- `maniflow/env_runner/libero_runner.py`: `LiberoRunner.__init__` に
  `perturbation_suites` 引数を追加。サンプリング結果を、既存の "seen"/"unseen"
  グループ集計の仕組み（`group=<カテゴリ>` タグ）にそのまま乗せているため、
  ロールアウトループ本体（`run()`）は無改修。
- `maniflow/dataset/libero_dataset.py`: `val_tasks_per_suite=0` で
  「何も held-out しない」（= 100% 学習に使う）を表せるようにした。この場合
  ライブの `libero` ベンチマークには一切触れない（インストールされているのが
  vanilla か LIBERO-plus かに依存しない）。
- `maniflow/config/task/libero_all4_plus.yaml`: 上記を組み合わせた新しい task config。
- 学習には val_loss が存在しないため、`checkpoint.topk.monitor_key` を
  `mean_success_rates`（ロールアウトの全体成功率）に切り替えている
  （`scripts/train_eval_libero_plus.sh` が CLI オーバーライドとして渡す）。
