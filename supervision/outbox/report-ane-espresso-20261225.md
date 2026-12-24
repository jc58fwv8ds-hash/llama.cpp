# 報告書 ― ANE espresso失敗の切り分けと選択肢3（容認）での決着

作成：2026-12-25、作業フォルダ /Users/yuta/Tools/llama.cpp-upstream（ブランチ rem5、HEAD ed55ece8a、未変更）

## 結論

- `rem5 ANE: const program ... failed: ... _ANEEspressoIRTranslator : error Cannot load network '.../model.espresso.net'` は、macOS自身のANEデーモン（`aned`）が「内容が同じ」と判定した過去のコンパイル済みモデルを再利用しようとして、その再利用自体が翻訳段階で失敗しているもの。実機のシステムログで直接確認した（推測ではない）。
- Appleのシステム側キャッシュ（`/Library/Caches/com.apple.aned`）はsudoでも `Operation not permitted`（SIP/TCC保護）で、このセッションからは読み取りも削除も不可能。
- 影響を実測した結果、定常速度・精度への影響は誤差範囲でゼロ、代償はサーバ起動時の1.5〜2.6秒のみ。精度面ではむしろ、ANEが稼働していた時期（2026-12-06）に払っていたKLD 0.037 natsのコストを現在は払わずに済んでいる。
- **監督判断により選択肢3（現状容認）で決着**。システムキャッシュの削除（`/Library/Caches/com.apple.aned`等）も、再起動も、実行しない。本番（93c13463c）は変更していない。

## 再現条件・原因（実機ログによる直接確認）

毎回100%再現。失敗する層番号は実行ごとに変動（固定の層が壊れているのではなく、特定のキャッシュ内容ごとに壊れている）。

自前キャッシュ（`~/Library/Caches/rem5/ane/<H>-<C>-<ハッシュ>/`）の失敗ケースでは、`r<rows>/`に`model.mil`と`weights.bin`は存在するが、**コンパイル結果`model.espresso.net`は一度も書き出されていない**。

`/usr/bin/log show` でシステムログを直接確認：
```
aned: Recovered compiled model by equivalence: leaf=E9EB4F... csIdentity=llama-server_unsigned
aned: skipping compile, equivalent binary already cached: ...
ANECompilerService: [_ANEEspressoIRTranslator -translateModelAt:...] FAILED: Error Domain=com.apple.appleneuralengine.espresso Code=-1
aned: Model load failed. ... isPreCompiledModel=0
```

### 切り分け実験
1. **新規内容（初めて見るMIL構造）は成功する**：`REM5_ANE_CHUNKS=1`で40プログラムが1.9秒でロード成功、`REM5_ANE_KCH=2`で30プログラムが18.2秒で成功。システムログで「同等とみなしスキップ」の表示なしに、本物の`Start of compilation`→`Finished compiling`→`End of compilation`の一連の流れを確認した。
2. **既知の内容（過去にコンパイルされたことがある内容）は同じ瞬間・同じOS状態で相変わらず失敗**。
3. **鍵文字列（`key`）だけを変える最小修正を試したが効果なし**（重み・MIL本体は無改変）：失敗する層がずれただけで解消せず。Appleの同値判定は内容そのもの（weights.bin/MILの内容）に基づいており、こちら側の識別子だけでは回避できないと確認。

結論：ANEコンパイル機能自体は今このマシン・このOSで正常に動く。おそらく2026-12-06のANE既定オン運用時期にコンパイルされた結果を、以降のmacOS更新等で非互換になった後もAppleの内部キャッシュが誤って再利用しようとしている。

### 署名同一性
`codesign -dv`で確認：`Signature=adhoc`、システムログの`csIdentity=llama-server_unsigned`と一致。ただし上記2の実験により、単独要因ではない（鍵変更だけでは直らない＝内容ベースの同値判定）と判明。

## 実測した影響

| | pp（長文504トークン） | tg | 起動から健康確認までの時間 |
|---|---|---|---|
| ANE試行あり（現行の既定・本番と同一） | 762.6 t/s | 32.98 t/s | 5.16〜7.74秒（平均6.45秒、n=2） |
| ANE完全無効（`REM5_ANE_SHEXP=0 REM5_ANE_LIN=0`） | 756.6 t/s（-0.8%、誤差範囲） | 32.89 t/s（-0.3%、誤差範囲） | 4.66〜5.10秒（平均4.88秒、n=2） |

定常速度・精度への影響はゼロ（誤差範囲内で完全一致）。フォールバックは部分的に劣化するのではなく、**丸ごとGPU経路へ切り替わるクリーンな設計**。コストはサーバ起動時1回限りの1.5〜2.6秒のみで、推論1回ごとには発生しない。精度面は、ANE稼働時（2026-12-06、`progress.md`記録：pp512 +4.8%・tg 0〜-1%・KLD 0.037）に払っていたコストを現在払っていない、という副次的な利点がある。

## 監督判断と対応

- 選択肢1（Appleシステムキャッシュの削除）：実行しない。選択肢2（再起動）：実行しない。理由：実測の代償（起動時1.5〜2.6秒のみ、定常速度・精度は誤差範囲で無影響）に対して、システム全体で共有されるキャッシュ（Siriのオンデバイスモデル等、他アプリのANE利用にも影響）を操作する割に合わない。
- **選択肢3（現状容認）で決着**。コード変更なし、本番（93c13463c）変更なし。

DONE
