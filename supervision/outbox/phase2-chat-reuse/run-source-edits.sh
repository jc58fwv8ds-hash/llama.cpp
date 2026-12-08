#!/bin/bash
# run.sh <label> <swap_start_mb>: waits for swap <= start, runs the live chat test with an empty SSD prompt cache,
# records the server's own footprint; stops if it passes fp_limit MB, or swap passes start + 4096 MB; restores the cache.
label=$1; start=$2; fp_limit=${3:-7168}; limit=$((start + 4096)); S=/private/tmp/claude-501/s/831699596129/scratchpad/chat
swap() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+)\..*/\1/'; }
until [ "$(swap)" -le "$start" ]; do sleep 20; done
echo "$(date +%T) start swap $(swap) limit $limit"
C=~/Library/Caches/rem5-qwen; mv $C/pcache $C/pcache.keep || exit 1
cd ~/Tools/local-factory-for-mac
HARNESS_REM5_LIVE_SOURCE_EDITS=1 HARNESS_REM5_LIVE_SOURCE_OUT=$S/$label.json swift test --filter "Rem5SourceReuseLiveTests/aChangingFolder" > $S/$label.raw 2>&1 &
T=$!; over=0; : > $S/swap-$label.log
while kill -0 $T 2>/dev/null; do
  s=$(swap); pid=$(pgrep -f "rem5-serve/bin/llama-server" | head -1); fp=0
  [ -n "$pid" ] && fp=$(footprint -p $pid -f bytes 2>/dev/null | sed -n -E 's/.*Footprint: ([0-9]+) B.*/\1/p' | awk '{ printf "%d", $1 / 1048576 }')
  echo "$(date +%T) $s ${fp:-0}" >> $S/swap-$label.log
  if [ "$s" -gt "$limit" ] || [ "${fp:-0}" -gt "$fp_limit" ]; then over=$s; pkill -f "swift-testing\|HarnessPackageTests\|swiftpm-testing-helper" ; kill $T; ~/rem5-serve/serve.sh stop >/dev/null 2>&1; pkill -f "rem5-serve/bin/llama-server"; break; fi
  sleep 5
done
wait $T 2>/dev/null
rm -rf $C/pcache; mv $C/pcache.keep $C/pcache
grep -E "SOURCE|✘|✔ Test run|Expectation" $S/$label.raw
echo "peak swap $(sort -k2 -n $S/swap-$label.log | tail -1 | cut -d" " -f1,2)  peak server footprint $(sort -k3 -n $S/swap-$label.log | tail -1 | cut -d" " -f1,3) MB"
[ $over -gt 0 ] && echo "LIMIT: swap $over (limit $limit) or footprint over $fp_limit, stopped" && exit 3
exit 0
