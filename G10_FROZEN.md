# Git main採用: g10 frozen

人間seq64の「メイン」はGit mainを指す。既存のPR #4全体ではなく、凍結g10を再利用するためのモデル・推論コード・依存・手順のみを専用PRから取り込む。VPNの起動設定、Web/Viewer既定、旧棋譜、研究成果はこの取り込みで変更しない。

|位置づけ|モデル|
|---|---|
|今回mainへ採用する固定モデル|点差NN g10 frozen、通常seed1751401|
|最新学習到達（実験）|g20、今回昇格せず|
|旧比較基準|gen4 frozen、既存コード/重みは保持|

KOMI4_WIDTH8_NEXTの独立selection基準でg10を保持した。代表seedは従来Viewerの1751401を継承し、best seed選択はしていない。KOMI4_DEPTHで使った3seedのhashとも一致。追加学習の明確な改善を確認できなかった事実は変えない。詳細な研究データは既存PR #4に保全し、今回の実行依存にはしない。

## 新規checkoutでの利用

モデル6ファイル（点差NN3＋候補policy3、合計約2MB）はGitに直接同梱する。LFS、外部モデルダウンロード、過去の学習用アーカイブ展開は不要。元checkpointは上書きしない。

```bash
git clone https://github.com/eletim/blokus-duo.git
cd blokus-duo
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python 'numpy==2.5.4' 'pytest==9.2.0'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m blokus.ppo_native build
.venv/bin/python -m blokus.g10_frozen verify
.venv/bin/python -m blokus.g10_frozen smoke
.venv/bin/python -m blokus.g10_frozen play --human-seat 0
```

推論はCPUで行う。検証環境はPython3.12.14 / Torch2.7.1+cu128 / NumPy2.5.4。学習/GPUは起動しない。nativeビルドはcc/gcc/clang（なければ既存バックエンドが対応するziglang）を必要とする。`.native/`の成果物はローカルで生成しGitに含めない。ソースhashが異なるnative buildはロードできない。別CPU/コンパイラではbinary hashや制限時間内の完成深さが変わり得るため、元環境のbinary hashはmanifestに履歴として記録し、bit同一は主張しない。

`--backend python` は明示的な診断用fallback。通常の再現条件はnativeを指定する。pure Pythonでも同じ特徴と重みだが計時・深さは同じではない。Torch/NumPyの版が異なる場合は固定loaderが失敗する。全依存一覧は `models/g10-frozen/dependencies.txt`、基準lockは `requirements.lock.txt`。

## 固定条件と識別

- `models/g10-frozen/manifest.json` が唯一の固定参照。latest/g20を探索して読み替えない。
- `load(seed=1751401)` と `search(pair,budget=500)` をAPIとして利用可能。
- 幅8（根/内部）、最大6ply（片側1手=1ply）、完成した2/4/6深さを使用。既定500ms、明示選択100/500/2000ms。5秒への変更なし。時間超過はあり得る。
- 後手コミ+4。**NN出力は既にコミ適用済みの着手側点差**。終局は正確な得点差から後手4点を適用する。出力は勝率ではなく、さらに4点を二重適用しない。定数コミだけでは期待点差最大化の手選択は変わらない。
- 入力: first4盤面チャネル、49状態特徴＋手番符号、252mobility。得点/89、出力残差×32。候補policy・正規化・推論ソースのhashをmanifestに記録し、ロード前に照合する。

|seed|点差NN SHA256|
|---|---|
|1751401|87901e2564006ca70548006f628426afda11f134be4a38d0369961cd61207d7b|
|1751402|6fcd1b0c8419d75e04e0ce8e00790b25a778c7fec57031d0f9f47b6e5d4adfcf|
|1751403|66e2abde088fd584db9da46d07a223b689ed2489f6ab2f228068ec2aff1dff28|

`snapshot/` は固定ソースの保存写し。実行はrepoの同名ファイルを使いhashが異なると失敗する。共有コードを将来変更するときは固定版への影響を確認し、manifestを自動更新して追随させない。

## 取り込み対象と除外

追加はmargin_network/choice_search/g10_frozen、固定bundle、利用手順、専用testsと最小検証結果。mainに既存のengine/features/policy等は凍結hashと一致しているので変更しない。サービスunit、Web/Viewerコード、DB、秘密env、巨大研究アーカイブ、実験g20や大量棋譜、native生成binaryは含めない。

誤解に基づき先に行ったVPN既定切替は、後着人間対局/設定変更なし・live停止を確認して元へ復帰済み。8765は `/home/eletim/blokus-gen4-frozen`、8766は切替前のViewer/live参照。旧27棋譜hash一致、研究/検証棋譜は削除なし。PR #4の `artifacts/g10-main-switch/seq64-restoration.json` に記録。GitHub workflows/hooksなし、main保護とマージ時headを確認し、force pushや保護回避を行わない。今回はGit mainのみの採用で一般公開/デプロイはしない。

## 検証結果

新しい完全clone（既存作業ツリーの未追跡データ/native cacheなし）でビルド・verify・合法手smoke・全3seedロード/特徴一致/終局コミ・pass・改変検出を確認。関連30tests通過、CPU検証のためCUDA2件skip。使用Python環境は既存の固定venvで、パッケージ再インストール試験ではない。旧gen4の元学習checkpoint比較テストは別の旧アーカイブ復元を要するため通過扱いにしていない。詳細は `artifacts/g10-main-release/validation.json`。
