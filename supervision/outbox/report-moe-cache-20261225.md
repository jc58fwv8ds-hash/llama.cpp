# 報告書 ― MoEキャッシュ（moe-cache）段階的統合と `--no-repack` 候補の実測・打ち切り

作成：2026-12-25、作業フォルダ /Users/yuta/Tools/llama.cpp-upstream（ブランチ rem5、HEAD b3fb10e35）

## 結論

- 候補1（k-quant MUL_MAT_ID、93c13463c）を採用。本番に導入済み、稼働中。
- MoEキャッシュのStage 1（`b8800a7d2`）・Stage 2（6コミット、最後に `c56be864f` を追加の計7コミット）を `rem5` に統合したが、**本番へのインストールは見送り**。理由：既存のmoe-cache機能は、本番で使う量子化（Q4_K_M）の専門家重みをCPUへオフロードすると、ggml-cpuの自動リパック機能（upstream既存、rem5非固有）が働き、リパック後のバッファは`is_host`を実装していないため、moe-cacheが「no layer has all of its experts in host memory」で毎回自己無効化し、Stage 2の2つのApple固有修正（`4f70dda52`「macOSでdirect I/O許可」、`3432cc9af`「Apple投機ページ二重計上回避」）が触るコードに到達しない。
- 自動リパックを無効化する `--no-repack`（`-nr`）でmoe-cacheの自己無効化を回避できることを確認し、実際にApple固有修正のコード経路へ到達することをログで確認した。しかし4条件の実測の結果、**moe-cache有効化に純利益はなく、この候補は打ち切り**。GPUメモリの節約量が`--no-repack`だけの場合（6.2GB）の3割（1.91GB）しか残らない上、速度もリパック版 `-ncmoe` 単体より劣る。
- 選択肢1（`ggml/src/ggml-cpu/repack.cpp` の `is_host` を直接修正する案）は、リパック済みレイアウトをそのままGPUへアップロードして良いかという別の正しさ検証が必要なため、今回は着手していない。

## 背景

監督判断により、MoEキャッシュ統合は「GPUメモリを空ける」前提で、11コミット一括ではなく段階ごとに測定し、効果が数字で出ない段は戻す方針で進めた。本番は終始 `93c13463c`（候補1導入後）のまま凍結し、インストール・フラグ変更は一切行っていない。

## 作業1：Stage 1 / Stage 2 の統合

### Stage 1
- `b8800a7d2`「llama : reserve graph nodes for the MoE cache」。クリーンに適用。速度・正しさとも誤差範囲内（no-op相当、moe-cacheが無効な現行構成では当然の結果）。

### Stage 2（当初計画から大幅に絞り込み）
upstream のmoe-cache関連コミット（マージベース `3b4d6ab3f` 以降、計24件）を個別に精査し、以下の基準で判定した。

**採用（7件、`rem5` に統合済み）**
| コミット | 内容 | 判定理由 |
|---|---|---|
| `951d465f5` | llama-graphからmoe-cacheコードを分離 | クリーン適用（リファクタのみ） |
| `2ed8d0971` | 専門家アップロードのパイプラインdirect I/O | クリーン適用 |
| `9ffa84fc8` | pin済みはdirect I/Oで取得しない | `pins.pin()`は`ggml_backend_register_host_buffer`が未実装のバックエンドで安全にno-op。下地として採用 |
| `e58e01624` | moe-cacheでdirect I/O使用許可 | クリーン適用 |
| `4f70dda52` | **macOSでdirect I/O許可** | Apple固有の修正そのもの |
| `3432cc9af` | **Apple投機ページ二重計上回避** | `vm.free_count`が`vm.speculative_count`を含むXNU特有のバグ修正 |
| `c56be864f` | ggml-backendスケジューラ：分割の先頭ノードで未対応の重みに当たる場合の分割漏れ修正 | 汎用修正だが、moe-cacheのlookupノードがまさにこの状況を踏む。低リスク |

**見送り確定（CUDA専用インフラに依存、再試行しない）**：`ade310008`（CUDA in-graph lookup本体）、`90a6562cd`（CUDA `-lm auto`ピン留め／`GGML_CUDA_REGISTER_HOST`）、`000778bff`（ade310008依存、コミット文自身が明記）、`f8b2ea0be`（`borrow`機構、#33963=ade310008にリベース済み）、`864f14b86`（#33963依存、コミット文に明記）、`d8f2a2a26`（コミット文に`ggml_internal_cache_assign (CUDA)`と明記）、`c4b6890f8`（マルチGPU専用）、`16284da37`（`group::dev`構造体がade310008/d8f2a2a26由来）、`0c93da0d7`（`borrow_backends()`/`group::host`が16284da37/f8b2ea0be由来）、`cf11ccf42`（`moe_cache->borrow()`がf8b2ea0be由来）、`841b0c287`（0c93da0d7依存）。

**非該当（モデル／アーキ不一致）**：`e7ec6361d`（複数バックエンド＋ループ型MoE専用、単一Metal・Qwen4EXP非ループでは発生条件を満たさない）、`a38695013`（fp8/nvfp4量子化スケール専用、当方はQ4_K_M）。

**見送り（利益不明・既存最適化への干渉リスク）**：`4fd791031`（CUDA作者によるGate/Up/Swiglu融合順序ヒント。rem5は`ggml-metal-ops.cpp:3067`に既存の独自Metal向けSWIGLU融合`REM5_FUSE_GLU`を持ち、このノード順序変更が干渉するリスクに対しMetalでの利益の証拠なし）。

### Stage 1/2 の正しさ検証
`-ncmoe 12 --moe-cache-mib 4096` でKLD比較（m5bench/kld/ppl.txt、65チャンク）。Mean KLD 0.022014（自己比較と完全一致＝追加の精度劣化なし）。ただし後述のとおり、この0.022 nats自体はmoe-cache由来ではなくCPU_REPACKカーネルの決定論的な数値差と判明（作業3参照）。

## 作業2：本番経路への到達性確認（重大な判明事項）

`src/llama-moe-cache.cpp` に一時デバッグログを仕込み、`-ncmoe 12 --moe-cache-mib 4096` で実際の挙動を確認した。

```
layer 0  [blk.0.ffn_gate_exps.weight  buf=CPU_REPACK  usage=1  is_host=0]
layer 11 [blk.11.ffn_gate_exps.weight buf=CPU_REPACK  usage=1  is_host=0]
layer 12 [blk.12.ffn_gate_exps.weight buf=MTL0_Mapped usage=1  is_host=0]
→ warning: "no layer has all of its experts in host memory, MoE cache is disabled"
```

原因：`-ncmoe`でCPUオフロードされたQ4_K量子化重みは、ggml-cpuの自動リパック機能（`ggml/src/ggml-cpu/repack.cpp`、upstream既存機能）により`CPU_REPACK`バッファに置かれる。このバッファ型は`is_host = nullptr`（同ファイル5253行目、upstream側の既存の未実装）。一方`llama_moe_cache_is_host_weight()`（`src/llama-moe-cache.cpp`）は`ggml_backend_buffer_is_host()==true`を要求するため、**全レイヤーが条件を満たせず、moe_cacheは必ずコンストラクタ内の早期returnで自己無効化する**。この早期returnは、`4f70dda52`/`3432cc9af`が触るpin/direct I/O判定コードより手前にあるため、**この2つの修正は現状のどんなフラグ組み合わせでも実行されない**ことを確認した。

## 作業3：`--no-repack` 候補の実測（監督指示）

当初「`-ot`でexpertsを素のCPUバッファ型へ強制」という指示だったが、調査の結果 `-ot` 単体では自動リパック置換を回避できないと判明（`-ncmoe`も`-ot`も同じ`ggml_backend_cpu_buffer_type()`を要求するが、ロード時にCPUデバイスの「extra buffer type」としてリパックが自動的に割り込むため）。同じ目的を実現する既存フラグ `--no-repack`（`-nr`、`params.no_extra_bufts`）を代わりに使用した。

### 4条件の計測（同一の長文プロンプト504トークン、ウォームアップ後3回中2回の値、GPUメモリは `ioreg -r -c IOAccelerator -d 2` 実測、HEAD b3fb10e35）

| 条件 | フラグ | GPUメモリ | 節約量 | pp (t/s) | tg (t/s) | 正しさ(KLD, vs 条件①) |
|---|---|---|---|---|---|---|
| ① 本番フラグ相当 | (なし、フルGPU) | 23.71 GB | — | 765.7 | 32.74 | 基準 |
| ② `-ncmoe`単体（現行） | `-ncmoe 12` | 17.31 GB | -6.40 GB | 346.9 (-54.7%) | 29.5 (-9.9%) | KLD 0.022291, top-p 95.306%（後述のCPU_REPACK由来） |
| ③ リパック無効（キャッシュなし） | `-ncmoe 12 --no-repack` | 17.50 GB | -6.21 GB | 551.1 (-28.0%) | 27.8 (-15.1%) | **KLD 0.000000, top-p 99.994%** |
| ④ 候補（moe-cache有効化） | `-ncmoe 12 --no-repack --moe-cache-mib 4096` | 21.80 GB | **-1.91 GB** | 367.4 (-52.0%) | 27.4 (-16.3%) | KLD 0.000000（③と同一） |

### moe-cache有効化の証拠（条件④、`-v`ログ）
```
MTL0 MoE cache size = 4093.00 MiB for 5862.00 MiB of host experts, 0% of the misses on the CPU
3 layers, q6_K: 535 slots (69.7%, 22.3 tokens worth)
9 layers, q5_K: 1608 slots (69.8%, 22.3 tokens worth)
5.72 GiB of mmap'd host experts, 4.19 GiB of memory available, direct I/O on
```
早期return（自己無効化の警告）は出ず、`4f70dda52`/`3432cc9af`が触るpin/direct I/O判定コードに実際に到達・実行していることを確認した。

### 副産物的発見：「ノイズ床」の正体
これまで複数の段階で観測していた「Mean KLD 0.022 nats、Same top p 95%前後」は、moe-cacheや統合したコミット由来の実行間ノイズではなく、**CPU_REPACKカーネル自体の決定論的な数値差**（通常カーネルとの浮動小数点の丸め順序の違い）だったと判明した。条件③（`--no-repack`）はベースライン①とほぼ完全に一致する（KLD=0.000000）。

### 判定：打ち切り
moe-cache有効化（条件④）は条件②③と比べて全指標で劣る。
- **メモリ**：目的（GPUメモリを空ける）に反し、キャッシュバッファ自体（約4GB）がGPU上に居座るため、節約量が1.91GBしか残らない（③の6.21GBの約3割）。
- **速度**：pp・tgともに③より悪く、②にも及ばない（tgはdecode向けのmoe-cache本来の用途だが、④(27.4)は③(27.8)より悪く②(29.5)より明確に劣る）。
- 正しさ自体は③④とも問題ない（①とKLD=0.000000で一致）。

よって `--no-repack` によるmoe-cache有効化は数字で見て明確に損であり、**打ち切りとして記録する**。選択肢1（`repack.cpp`の`is_host`直接修正）には今回着手していない。

## 現在の状態
- `rem5` HEAD：`b3fb10e35`（候補1 + Stage1 + Stage2の7コミット）。未push分（`e797c2a69..b3fb10e35`相当）は監督側でforkへpush済みと認識。
- 本番：`93c13463c`（候補1のみ）で凍結継続。`health: ok` 確認済み。インストール・フラグ変更は一切行っていない。
- ロールバック：`~/rem5-serve.old`に候補1導入前のバックアップ（`7ab4c7325`、2026-12-13導入）が現存。

DONE
