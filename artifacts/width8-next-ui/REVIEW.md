# 早期レビュー用

URL: http://100.95.30.96:8766/viewer?view=additional

1. 初回/保存済み双方で「追加学習」を開く。今回の追加0/33000、累積66000、生成中の実数・更新時刻を確認。
2. 教師生成前は「まだありません」。基準評価後、g11の完走ファイルが15秒間隔で現れる予定。実教師再生は未到達で未検証、次回追記する。
3. 「表示・配置→自分の配置に戻す」で保存配置が維持される。棋譜手送りの白枠、終局前に実測結果が見えないことを確認。
4. ライブは別の参考対戦。停止/閲覧終了で学習は止まらない。

画像（全てviewport）絶対パス:
- /home/eletim/blokus-console/artifacts/width8-next-ui/390-additional-new.png
- /home/eletim/blokus-console/artifacts/width8-next-ui/390-additional-saved.png
- /home/eletim/blokus-console/artifacts/width8-next-ui/1440-additional-new.png
- /home/eletim/blokus-console/artifacts/width8-next-ui/1440-additional-saved.png
- 新規/保存の通常入口は同ディレクトリ390-new.png /390-saved.png /1440-new.png /1440-saved.png。

checks.jsonに盤面bounds・実進捗・ブラウザ例外0を保存。390px通常ライブ盤面y436.39、340角、下端776.39。保存再生y440.92、下端780.92。教師未生成時の空盤面は非表示。配置のみ保存する既存仕様を維持。未生成教師・未評価曲線は作らない。

## g11教師の実データ確認（12/2 09:40台）

生成中の `teacher:train-g11` を新規Chromeで検証。候補・採否未確定、教師モデルg10／生成g11、実コミ4、予測未記録を表示。0手の結果非表示、手送り白枠、終局スコア青−17/黄−30・コミ込み青9点勝ち、終局1.8秒後保持と約3秒後次局へ遷移を確認。ページ例外0。まだ採用manifest・3seed学習完了には到達していないので、状態遷移は次回確認する。

- /home/eletim/blokus-console/artifacts/width8-next-ui/390-teacher-g11.png
- /home/eletim/blokus-console/artifacts/width8-next-ui/1440-teacher-g11.png
- /home/eletim/blokus-console/artifacts/width8-next-ui/teacher-checks.json

盤面bounds: 390px x25/y440.92/340角（下端780.92）、1440px x192/y360.97/360角（下端720.97）。初期viewport内。

## g11学習済みへの実状態遷移確認（12/2 10:05 JST）

3345生成から重複軌跡45を除外し、新規一意3300局を3seedで学習。累積69300局、86414局面/85190一意局面。24 epoch/84288更新、epoch内training+validation壁時計116.178秒。2seedはvalidation規則で親checkpoint保持、1seedはepoch0採用。selected/last計6checkpointの有限値・hashと再開optimizer/scheduler/RNG保存を確認。

Chrome390×844/1440×900で実manifestに対応する「採用済み・3seed学習済み」を確認。初期結果非表示、コミ4、手送り白枠、終局3秒を再確認。画像390-teacher-g11-trained.png/1440-teacher-g11-trained.png、teacher-trained-checks.json。盤面boundsは前回と同じでviewport内。固定benchmarkは進行中、改善は未判定。

## 最終確認

追加33,000局/累積99,000局・監査完了。Chrome390/1440でg10〜20の11点、勝率/得点率・相手・先後切替、例外0。curve-final-checks.jsonと両画面画像。final-details-check.jsonで独立最終complete、選択g10、同一モデル注意書き、監査完了表示を確認。教師観戦の採用状態・先送り・ネタバレ防止・終局3秒は上記実棋譜検証を継承。

## 完了時の表示修正

完了実データとブラウザ内だけの進行中fixtureを390×844/1440×900で検証。完了時は停止・完了所要時間773分・残り時間なし、実行中の説明は条件付き。進行中の従来経過/ETA/閲覧独立表示を維持。4画像は*-status-complete.png / *-status-running.png、completion-copy-checks.json。running画像は検証用で実稼働ではない。計算・監査・対戦の再実行なし。
