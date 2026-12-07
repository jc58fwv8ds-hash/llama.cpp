# rem5 + Qwen4: running it for Local Factory

Qwen4-35B-A3B (uncensored GGUF, with its image projector) is Local Factory's coding and chat model. It runs on the rem5
`llama-server`, OpenAI-compatible on `127.0.0.1:8088`, started and stopped by the App.

## Pieces and where they live

| What | Where |
|---|---|
| Installed server (what the App runs) | `~/rem5-serve/` (`serve.sh`, `bin/`, `VERSION`); previous install in `~/rem5-serve.old/` |
| Source of `serve.sh` / `install.sh` | `scripts/rem5/` in this repo (branch `rem5`) |
| Model and projector | `~/Models/qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf`, `mmproj-Qwen4-35B-A3B-F16.gguf` |
| Prompt cache on the SSD | `~/Library/Caches/rem5-qwen/pcache` (at most 32 GiB) |
| Server log when the App starts it | `~/Library/Application Support/Harness/rem5-server.log` (appended; `.old` past 64 MB) |
| Server log when started by hand | `~/Library/Logs/rem5-qwen/server.log` |
| Guard stops | `~/Library/Logs/rem5-qwen/guard-stops.log` (before 2026-12-06: `swap-stops.log`) |
| App catalog (choices, roles) | `config/purpose-models.json` in the App checkout, copied into the App at packaging |
| App choices | `defaults read local.harness.creation-studio` → `harness.purposeModel.writing` / `.conversation` |

## Settings (fixed in `serve.sh`)

- Context 49,152 tokens, one slot, flash attention, projector loaded.
- Prompt cache: 1 GiB in RAM, 32 GiB on the SSD, a checkpoint every 4,096 tokens. A long prompt seen before is restored
  from the SSD in about 1 s instead of being read again (36.8K tokens: 69 s → 1.1 s, 2026-12-06).
- The rem5 optimizations are the installed binary's compiled defaults. `serve.sh` removes every `REM5_*` / `APPLLAMA_*`
  variable it is started with.
- Memory (32 GB Mac): about 22.5 GB of model on the GPU. The server's own footprint is 2.8 GB idle, 4.1–4.4 GB in a long
  chat, 4.7 GB at the measured peak (a 36.8K-token prompt restored from the SSD), and about 6.2 GB in the worst case.
- Guard: the server's own footprint (`footprint -p`) is read every 5 s. Past `MEM_LIMIT_MB` (6,656: the measured peak
  + 1.9 GB) the server is stopped and the stop is logged. The App starts it again on the next request.
- The Mac's swap is not the server's: while the model holds its memory, macOS pushes other apps' pages (editors, browsers,
  Creative Cloud) to swap, and they stay there until those apps use them again. After the server stops, swap falls back
  slowly: 30 minutes to 4 hours on 2026-12-07.
- Exclusive: it refuses to start while another large model runs (splash/Backburner, the Strata server, `mlx_lm.server`,
  another `llama-server`). It also unloads Ollama's models.

## Everyday use

- Nothing to start by hand. The App starts the server on the first request (about 20 s) and stops it when it quits or
  switches to another large model.
- By hand (tests, benchmarks): `~/rem5-serve/serve.sh start | stop | status`.
  - `status` shows health, model, context, footprint and swap.
  - Stop your own server before using the App: while another program holds 8088, the App refuses to start Qwen4.
- To stop a server the App started, quit the App. Don't send it a signal, or the App will start it again.

## Updating the server

1. Build and install from this repo with `scripts/rem5/install.sh`.
   - It builds `llama-server` in `build-m5`, copies it and its libraries to `~/rem5-serve`, and checks that nothing loads
     from the build tree.
   - It keeps the previous install as `~/rem5-serve.old`.
2. Quit the App (or `serve.sh stop`) so that the next start uses the new files.
3. `VERSION` names the commit.

## When something goes wrong

| What you see | Look at | Usually |
|---|---|---|
| 「rem5 のサーバーが見つかりません」 | `~/rem5-serve/serve.sh` | not installed: run `install.sh` |
| 「Qwen4 のモデルが見つかりません」 | the model path above | the GGUF moved |
| 「…が別に起動されているため、Qwen4 を動かすメモリがありません」 | `lsof -nP -iTCP:8080,8088,8090 -sTCP:LISTEN` | a server started by hand; stop it (`serve.sh stop`, or Backburner's own) |
| 「Qwen4(rem5)を起動できませんでした」 | the App's server log | `serve.sh` refused (another large model, port in use) or the load failed |
| A reply is slow once, then normal | the App's server log: two start lines close together | the guard stopped the server and the App restarted it; see `guard-stops.log` |
| Pictures refused in chat (「画像を読めるモデルが入っていません」) | catalog option `"seesPictures": true` | the chosen model's option lacks it |
| Wrong or stale answers to a repeated long prompt | server log lines `load_best: disk prompt cache` | delete `~/Library/Caches/rem5-qwen/pcache` (the cache is rebuilt as prompts come) |
| The Mac swaps heavily | `serve.sh status` footprint, Activity Monitor | other programs pushed out by the model, not the server, when the footprint is under ~5 GB; it falls back as they are used |

## Going back

- **To Saluki (Backburner) for everything:**
  1. `defaults write local.harness.creation-studio harness.purposeModel.writing saluki-27b-abliterated`, and the same for
     `harness.purposeModel.conversation`, while the App is not running.
  2. Set `roles.large` and `roles.checker` back to Saluki in the catalog, or use the 0.9.249 App, whose catalog has no
     Qwen4.
- **Pictures only to Saluki:** add `"visionModel": "saluki-27b-abliterated"` to the catalog. Requests with pictures for a
  Qwen4 model then go to Saluki, and everything else stays on Qwen4.
- **To the previous App:** quit the App and open `~/Applications/Local Factory 0.9.249.app`.
  - It has no rem5 support and starts the 27B in code edits.
  - It is not built from 0.9.248: it lacks 0.9.248's completion checks and still has the AI news feature, and part of
    its code is in no commit (checked 2026-12-07). Nothing in use depends on it; it is only a way back to Saluki.
  - It is signed with the same identity, so permissions carry over.
- **To the previous server:** swap `~/rem5-serve` and `~/rem5-serve.old` while no server runs.
