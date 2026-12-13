# CPU NNUE 型評価器の独立研究（進行中）

main PR5 `9a7f688` の g10 frozen を固定比較基準とする。新方式の採用・本番置換・main merge はしない。研究ブランチは `research/cpu-nnue`。CPU 初期学習3seedが完了し、新validation生成から有限キャンペーンを実行中であり、強さの結論はまだない。

## 構造と旧実験との差

Blokus 用に独自実装した疎入力加算蓄積層と小型非線形 head。Stockfish のコード・重みは使用しない。[NNUE の設計解説](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html)の増分蓄積という考え方を参考にした。

絶対色別盤面392、残りピース42、最後のピース44（未配置を含む）、手番2、連続パス3の計483特徴。蓄積幅128 → clamp[0,1] → 幅32 ReLU → 点差残差1。66,113パラメータ、float32生重み264,452byte（checkpoint/optimizer容量とは別）。現在得点差＋NN残差×32で、出力は後手コミ4適用済み・手番視点の点。終局は正確な点差を返す。量子化は未導入。

子局面では変更セル・残ピース・カテゴリだけを加減する。親蓄積は不変でコピー保持し、再帰から戻ると親をそのまま利用する。評価器は合法手や全候補特徴を作らない。同じ凍結 g10 候補 policy を探索節点で呼ぶため、その費用は残る。NN固定と探索時間を混同しない。

旧線形Lは24係数価値、局所tupleは2×3/3×2表残差であり、今回は学習可能な加算埋込み＋非線形head。旧CPU runtime実験は候補生成・packのnative融合であり、その実装は固定policy依存として利用する。旧研究の生成・学習・評価は再実行しない。

## 事前計画

完全な設定は `artifacts/cpu-nnue/plan.json`、開始群は `openings.json`。初回正式着手から24時間、**2026-12-14 12:29:41 JST**で停止。外部有料計算なし。停止時は未達分とcheckpointを残す。

- 初期学習素材：旧受理済みtrain99,000局、2,540,501一意局面。評価棋譜は教師に含めない。prefix/先後を一群とした10% validation、共有局面は一意化済み。
- 新規：5世代×2,000一意教師局、各世代最大2,200生成枠。3seed1751401/2/3。CPU8worker、生成100ms/幅8/深さ4、候補内探索ノイズ15%。新規局数と旧再利用数を分ける。
- 学習：CPU各1thread、batch1024、Adam .001、最大20epoch/min5/patience3。実終局点差を教師とし、validation MAEで保持。CPU training+validation壁時計は純推論時間と別記する。
- 最終：凍結g10と同500ms/幅8/最大6ply、128新開始群×3seed×先後768局。正規初期6局は別診断。2秒条件は今回計画に含めない。最終成績から再選択しない。
- 推移用selection64群は最終保留群と別。勝/all、得点率（引分.5）、点差と開始群対応95%区間を報告する。

## 準備時の測定（棋力評価ではない）

増分・全再計算、make/unmake、手番、pass/終局、完成探索候補/点差一致の3テスト成功。float32丸めの許容差をテストに明示。

未学習モデル2局の生成は2.19/1.94秒、教師には不使用。2保存局面の全評価平均はNNUE14.6/17.4μs、g10 168.0/155.7μs。500ms探索では候補policyが約72〜80%を占めた。未学習の評価値により探索木も変わるので、探索node増加だけを純粋な速度比や強化の証拠とはしない。合成batch1024の100更新0.264秒も実データ学習時間ではない。詳細 `probe.json`。

## 保存と再開

`nnue_data.py` は旧acceptanceのgame_ids/許可状態キーだけを読み込み、元ファイルは変更しない。既存出力への再実行は拒否。`nnue_train.py` は各epochでモデル、optimizer、Python/NumPy/Torch/順序乱数、更新数、データ/計画hashを保存。`nnue_initial_run.py` は排他ロック付き有限3seed処理。初期学習完了は実験全体の完了を意味しない。

初期学習開始時のservice: `blokus-nnue-initial.service` PID3854132。既存8765/8766のサービス・既定AIは変更していない。

初期fitは各5epoch、33.700秒の3process全経過で終了（各seedのtraining+validation時間はmodels/g0-*.json）。新一意教師局はまだ0。次段階service `blokus-nnue-campaign.service` PID3855366、23h安全上限と元絶対期限の早い方で停止。validationの256局は教師局数に含めない。
