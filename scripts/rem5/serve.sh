#!/bin/bash
# serve.sh - rem5 llama-server for Qwen4-35B-A3B (Local Factory's coding model), OpenAI-compatible on 127.0.0.1:8088.
#
#   serve.sh [run]   foreground (Local Factory starts it this way and stops it with SIGTERM)
#   serve.sh start   background, log in ~/Library/Logs/rem5-qwen/server.log
#   serve.sh stop    stop the background server (only the one this script started: pid file)
#   serve.sh status  pid, health, model, swap
#
# Installed by scripts/rem5/install.sh into ~/rem5-serve (serve.sh + bin/ + VERSION), so rebuilding the source tree does not
# change what Local Factory runs. The settings are fixed here; the rem5 optimizations are the installed binary's compiled
# defaults: every REM5_* / APPLLAMA_* variable from the caller is removed, so an environment cannot change them (the disk
# prompt cache fingerprint includes them, and a stray variable would also hide every saved prompt).
#
# Memory (32 GiB Mac): the model keeps about 22.5 GB on the GPU and the image projector 0.9 GB; KV for 48K tokens is about
# 1.2 GB. The RAM prompt cache is 1 GiB (one state is ~45 KB per token, 0.9 GB at 20K tokens): reuse beyond the last entry
# comes from the SSD tier, whose writer shares the state buffers instead of copying them. No other large model may be resident: the script refuses to start while one is (splash/Backburner, the Strata
# server, mlx_lm.server, another llama-server) and unloads Ollama's models.
#
# Guard: the server's own memory (its physical footprint, `footprint -p`: what it allocated, resident, compressed or
# swapped; the model file it maps is not counted) is read every 5 s, and past MEM_LIMIT_MB the server is stopped and the
# reason is written to ~/Library/Logs/rem5-qwen/guard-stops.log. Until 2026-12-06 the guard watched the whole Mac's swap
# (start + 2 GB): with the 24 GB model resident on a 32 GB Mac swap creeps up from other programs being paged out, and it
# stopped the server in the middle of small requests; a restart then measured a new start, so the limit crept up too.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
BIN=${BIN:-$HERE/bin}
MODELS=${MODELS:-$HOME/Models/qwen4-35b-a3b-uncensored}
MODEL=${MODEL:-$MODELS/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf}
MMPROJ=${MMPROJ-$MODELS/mmproj-Qwen4-35B-A3B-F16.gguf}   # MMPROJ= (empty): text only
PORT=${PORT:-8088}
CTX=${CTX:-49152}                                           # longest Factory prompt 18.5K + edit output limit 16,384
CACHE_DIR=${CACHE_DIR:-$HOME/Library/Caches/rem5-qwen/pcache}
CACHE_DISK_MIB=${CACHE_DISK_MIB:-32768}
# the server's own footprint. Idle 2.8 GB. Measured peaks: 4.1-4.4 GB in a 16-turn chat (2026-12-07), 4.7 GB restoring a
# 36.8K-token prompt from the SSD (2026-12-06; a chat prompt stays under ~15K tokens). Worst case ~6.2 GB (a 48K-token
# restore with the 1 GiB RAM cache full). Limit: the measured peak + 1.9 GB, above that worst case.
MEM_LIMIT_MB=${MEM_LIMIT_MB:-6656}
LOG_DIR=$HOME/Library/Logs/rem5-qwen
PIDFILE=$LOG_DIR/server.pid

log() { echo "serve: $*" >&2; }
footprint_mb() { footprint -p "$1" -f bytes 2>/dev/null | sed -n -E 's/.*Footprint: ([0-9]+) B.*/\1/p' | awk '{ printf "%d", $1 / 1048576 }'; }
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1; }
healthy() { curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '^200$'; }
# `lsof -i` (2026-12-25): a kernel-level, non-killable `U`-state hang of `lsof -i` itself on this Mac took the
# whole server down here (the start that calls this never returned). `nc -z` checks the same thing (something is
# listening on the port) by trying to connect, bounded by its own `-w` timeout, no `lsof` involved either way.
port_in_use() { nc -z -w 2 127.0.0.1 "$1" >/dev/null 2>&1; }

# Other large models that would not fit beside this one. Their owners stop them (Local Factory's coordinator stops its own
# Backburner/Strata before starting this server); this script never stops a program it did not start.
other_large_model() {
    local p
    for p in "splash serve" "backburner/scripts/serve.sh" "serve/server.py --engine strata" "mlx_lm.server" "llama-split-prefill"; do
        pgrep -f "$p" >/dev/null 2>&1 && { echo "$p"; return 0; }
    done
    # another llama-server (not ours on this port)
    if pgrep -x llama-server >/dev/null 2>&1; then echo "llama-server"; return 0; fi
    return 1
}

unload_ollama() {
    command -v ollama >/dev/null 2>&1 || return 0
    local name
    for name in $(ollama ps 2>/dev/null | awk 'NR > 1 { print $1 }'); do
        log "unloading Ollama model $name"
        ollama stop "$name" >/dev/null 2>&1
    done
}

run() {
    [ -x "$BIN/llama-server" ] || { log "no llama-server in $BIN (run scripts/rem5/install.sh)"; exit 2; }
    [ -f "$MODEL" ] || { log "model not found: $MODEL"; exit 2; }
    if [ -n "$MMPROJ" ] && [ ! -f "$MMPROJ" ]; then log "image projector not found: $MMPROJ (MMPROJ= for text only)"; exit 2; fi
    if port_in_use "$PORT"; then log "port $PORT is already in use"; exit 3; fi
    local other
    if other=$(other_large_model); then log "another large model is running ($other): stop it first"; exit 3; fi
    unload_ollama

    # the compiled defaults, nothing from the caller
    local v
    for v in $(env | sed -n -E 's/^((REM5|APPLLAMA)_[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done

    mkdir -p "$CACHE_DIR" "$LOG_DIR"
    local args=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" --alias qwen4-rem5
                -c "$CTX" -np 1 -fa on
                --cache-ram 1024
                --cache-disk "$CACHE_DIR" --cache-disk-size "$CACHE_DISK_MIB" --checkpoint-every 4096
                # MTP (2026-12-14, ~/rem5-decode-mtp-report-20261214.md): this checkpoint ships exactly one trained
                # nextn layer, not a chain of heads, so draft length 1 (not llama.cpp's own default of 3) is the
                # measured optimum - +26% decode median across 8 prompts, 98.2% top-1 agreement with the
                # non-speculative baseline. No separate draft model or extra VRAM; the head is already in this gguf.
                # ngram-simple (2026-12-14, ~/rem5-isa-dig-report-20261214.md §6): MTP alone can't reach the verify
                # batch size (N>=16-32) where this model's q8_0 shape starts winning on the Neural Accelerator -
                # chaining the single MTP head past length 1 collapses acceptance even on repetitive text. Stacking
                # a non-neural n-gram drafter (llama.cpp defaults: n=12, m=48) costs nothing when it finds no match
                # (falls back to plain MTP, N=2, no NA) and is 5.6x faster on repetition-heavy edits when it does
                # (confirmed via disassembly: kernel_appl_sx16_q8_0_4_r1/r2 actually dispatch with MXU instructions
                # 5697/5698). Accuracy gate: 97.2% top-1 / 0.026 nats KLD vs the non-speculative baseline (down from
                # MTP-alone's 98.2%/0.011, accepted at this level same as the PLE weight change below).
                --spec-type draft-mtp,ngram-simple --spec-draft-n-max 1)
    [ -n "$MMPROJ" ] && args+=(--mmproj "$MMPROJ")

    log "$(cat "$HERE/VERSION" 2>/dev/null || echo 'version unknown'); port $PORT, ctx $CTX; guard: server footprint over ${MEM_LIMIT_MB} MB (swap now $(swap_mb) MB)"

    # The guard watches this process, which exec turns into llama-server (same pid).
    local me=$$
    (
        trap '' INT
        while kill -0 "$me" 2>/dev/null; do
            m=$(footprint_mb "$me")
            if [ -n "$m" ] && [ "$m" -gt "$MEM_LIMIT_MB" ]; then
                echo "serve: the server's footprint ${m} MB passed the limit ${MEM_LIMIT_MB} MB (swap $(swap_mb) MB): stopping the server" >&2
                echo "$(date '+%F %T') footprint ${m} MB > ${MEM_LIMIT_MB} MB (swap $(swap_mb) MB): stopped" >> "$LOG_DIR/guard-stops.log"
                kill -TERM "$me" 2>/dev/null
                sleep 20; kill -0 "$me" 2>/dev/null && kill -KILL "$me"
                exit 0
            fi
            sleep 5
        done
    ) &
    exec "$BIN/llama-server" "${args[@]}"
}

case "${1:-run}" in
    run) run ;;
    start)
        mkdir -p "$LOG_DIR"
        if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then log "already running (pid $(cat "$PIDFILE"))"; exit 0; fi
        nohup "$0" run > "$LOG_DIR/server.log" 2>&1 < /dev/null &
        echo $! > "$PIDFILE"
        for _ in $(seq 1 300); do
            healthy && { log "ready on 127.0.0.1:$PORT (pid $(cat "$PIDFILE"))"; exit 0; }
            kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { log "exited during start; see $LOG_DIR/server.log"; tail -5 "$LOG_DIR/server.log" >&2; rm -f "$PIDFILE"; exit 1; }
            sleep 1
        done
        log "not ready after 300 s; see $LOG_DIR/server.log"; exit 1 ;;
    stop)
        [ -f "$PIDFILE" ] || { log "not running (no pid file)"; exit 0; }
        pid=$(cat "$PIDFILE")
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid"
            for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
            kill -0 "$pid" 2>/dev/null && kill -KILL "$pid"
        fi
        rm -f "$PIDFILE"; log "stopped" ;;
    status)
        if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "pid $(cat "$PIDFILE")"; else echo "no background server"; fi
        healthy && echo "health: ok (127.0.0.1:$PORT)" || echo "health: no answer on $PORT"
        curl -s -m 2 "http://127.0.0.1:$PORT/props" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print("model:", d.get("model_path")); print("ctx:", d.get("default_generation_settings",{}).get("n_ctx")); print("modalities:", d.get("modalities"))' 2>/dev/null
        [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && echo "footprint: $(footprint_mb "$(cat "$PIDFILE")") MB (guard ${MEM_LIMIT_MB} MB)"
        echo "swap: $(swap_mb) MB"
        cat "$HERE/VERSION" 2>/dev/null ;;
    *) echo "usage: $0 [run|start|stop|status]" >&2; exit 64 ;;
esac
