#pragma once
// Graph-GPT chat: interactive answers from the stage-10 recurrence.
//
// The mode loads the int8 export written by diffgraph.dialoggpt, tokenizes the
// user line through vocab.json, warms the recurrent state with
// <bos> <user> ... <bot>, and samples the answer until <eos>.

#include "options.h"

struct ChatReport {
    size_t turns = 0;
    size_t tokens = 0;
    size_t unk = 0;
    size_t bareTokens = 0;
    size_t graphTokens = 0;
    double seconds = 0.0;
    int exitCode = 0;
};

ChatReport runChatMode(const Options& opt);
