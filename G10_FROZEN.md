# seq64訂正：Git mainへの採用が目的

人間の訂正により、下記seq63のサービス切替は誤解と判明。2026-12-13、後着の人間対局/変更なし・共有live停止を確認して8765は元gen4配置、8766は切替前のViewer/liveへ復帰した。g10凍結物と全成果は保持し、Git mainへの採用は専用PR #5で完了（merge 9a7f68854c156bec0c0d4cdd96749ed7029f8358）。この研究ブランチ全体はマージしていない。以下は当時の実施記録であり現在のサービス既定を示さない。予測点差についても訂正：`margin_network` は既に後手コミ4を適用した点差を返す（コミ補正前との前記述は誤り）。

# g10 frozen を VPN 内メインに固定（人間 seq63）

2026-12-13、学習実験とは別の運用切替として実施。Git main は未マージ、一般公開なし、新学習・研究対戦の再実行なし。

## 利用先と固定条件

- 人間対AI: http://100.95.30.96:8765/ — 新規対局の既定は **g10 frozen**。
- Viewer: http://100.95.30.96:8766/viewer — ライブのメインも **g10 frozen**。新世代で自動変更しない。
- 最新学習到達 **g20**、比較用 **gen4 frozen** を区別して表示。g10はKOMI4_WIDTH8_NEXTの事前選択基準で保持されたモデルで、KOMI4_DEPTHの固定モデルhashとも一致する。
- 代表seed **1751401** は従来Viewerと同じ。今回の勝敗でbest seedを選んでいない。
- 思考時間は既定 **500ms**。人間対AIでは **100/500/2000ms** を選択でき、ライブは500ms固定。5秒へ変更していない。時間は目安で上限超過し得る。
- 候補policy固定、根・内部とも幅 **8**、完成反復深さは2/4/6 ply（片側1手=1ply）、最大6。点差NN固定と探索時間は別設定。
- g10新規対局・ライブは **後手+4点**。生スコアとコミ適用後を別保存・表示し、勝敗は適用後で判定。点差探索値は着手側視点・コミ補正前の点数で、勝率ではない。定数コミを差し引くだけでは期待点差最大化の手選択は変わらない。これは凍結した研究方式の運用であり、今回新しい勝敗学習はしていない。

## 凍結物

`models/g10-frozen/manifest.json` と独立コピーを保存。元checkpointは不変。

|seed|点差NN SHA256|
|---|---|
|1751401（通常利用）|87901e2564006ca70548006f628426afda11f134be4a38d0369961cd61207d7b|
|1751402|6fcd1b0c8419d75e04e0ce8e00790b25a778c7fec57031d0f9f47b6e5d4adfcf|
|1751403|66e2abde088fd584db9da46d07a223b689ed2489f6ab2f228068ec2aff1dff28|

各seedの候補policyも保存。manifestには入力特徴、正規化、選択元、コミ、探索条件、Python/Torch/NumPy、依存一覧、推論adapterと推論処理の依存ファイルhashを記録。`snapshot/`に推論ソース・native C/backend/build情報を保持する。稼働時は作業ツリーの推論ファイルを使うが、全runtime hashと重み・Torch/NumPy版を照合してからロードし、不一致は失敗させる。native binaryはこのローカル環境向けであり、異なる環境でのbit同一再現は保証しない。

`g10_frozen.load()`と明示的registry `main=g10-frozen`で固定。`latest=g20`はメイン選択に使わない。通常対局の保存にはmodel/policy/manifest hash、seed、時間、コミを残す。

## 保全・再開

切替前の27棋譜はraw JSONごとのSHA256を保存し、切替・検証後も全件一致。gen4重み・manifest、gen3policy、旧サービスの主要推論処理も旧配置と一致。旧サービス配置 `/home/eletim/blokus-gen4-frozen` は変更していない。

既存の未完対局は保存IDからsnapshotを復元し、旧mode/時間/コミ0/model metadataを維持する。既存棋譜をコミ4で再採点しない。旧記録にはRNG状態がないため、再起動後の同点選択乱数列の厳密な継続は保証しない。切替直前は旧棋譜更新なし・ライブ停止を確認した。

旧unitは `artifacts/g10-main-switch/blokus-web.before.service` と `blokus-console.before.service`。旧DBのオンラインバックアップ `games-before.sqlite3`、既存drop-in/envのコピー `local-backup/` はローカルのみ、Gitに含めない。秘密tokenもGitに含めない。既存drop-inがテスト用tokenを設定していたためそちらを使用した。最初のブラウザ検証で作成した0手の自分の検証行1件のみkindをtestへ訂正し、操作台帳に明記した。既存27行には変更なし。

### ロールバック（今回は未実行）

共有ライブを停止し、新規利用がない時間に `bash artifacts/g10-main-switch/rollback.sh` を実行する。旧web unitへ戻し、8765は元gen4配置から起動する。8766は切替前のconsole/live/Viewerソースへ戻す（以前のライブは最新世代自動参照方式）。現在のDBは置換しない。g10の保存棋譜・凍結物は残る。旧consoleではg10棋譜のコミ表示に対応しないため、その閲覧は本変更版を再適用して行う。新しい人間棋譜を消すためDBバックアップで上書きする運用は禁止。

## 検証

- 別DBで先後2局を終局まで実行。合法再生、パス、終局、生スコアと後手+4、hash一致を確認。
- 全3seedの有限な点差推論、代表seedの合法手・探索値、改変runtimeの検出、旧未完対局の復元を確認。
- 関連29 tests通過。将来のg20以降の追加でlive mainが移動しない検証も含む。
- Chrome 390×844 / 1440×900: 実8765の新規既定/手の確定/終局保存、実8766の保存再生/ライブ開始・停止、同じmodel hash/500msを確認。ブラウザ例外0。
- 実VPN上の検証対局はtestとして通常の人間棋譜一覧から除外。明示的な `viewer?replay=ID&test=1` で検証保存棋譜を再生可能。通常保存棋譜は `viewer?replay=ID`。
- `artifacts/g10-main-switch/` に検証棋譜、manifest照合、使用プロセス、29tests、操作台帳、UI画像8枚とchecksを保存。検証は運用の正しさを対象とし、新しい強さの主張には使わない。

実プロセス情報は `deployment.json`、ブラウザ画像は `ui/390-new.png`, `1440-new.png`, `*-finished.png`, `*-replay.png`, `*-live.png`。旧研究結果はそのまま保持。
