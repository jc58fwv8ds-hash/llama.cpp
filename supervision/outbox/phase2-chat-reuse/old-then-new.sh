#!/bin/bash
S=/private/tmp/claude-501/s/831699596129/scratchpad/chat; A=~/Tools/local-factory-for-mac
cd $A && git stash push Sources/HarnessCore/ConversationPromptHistory.swift -q || exit 1
$S/run.sh old 2287; r=$?
cd $A && git stash pop -q; git -C $A diff --stat Sources/HarnessCore/ConversationPromptHistory.swift
[ $r -ne 0 ] && exit $r
$S/run.sh new2 2287
