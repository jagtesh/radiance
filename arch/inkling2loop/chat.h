#pragma once
#include "rad_builder.h"

namespace inkling2loop {
inline const RadChatFormat* chat_format(const RadModelMeta*) {
    static const char* const triggers[] = {"<|content_invoke_tool_json|>"};
    static const RadChatFormat fmt = [] {
        RadChatFormat f{};
        f.struct_size = sizeof(f);
        f.name = "plugin:inkling2loop";
        f.reasoning_open = "<|content_thinking|>";
        f.reasoning_close = "<|end_message|>";
        f.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        f.reasoning_anywhere = 1;
        f.call_open = triggers[0];
        f.name_prefix = "{\"name\":\"";
        f.name_suffix = "\",\"args\":";
        f.args_form = RAD_CHAT_ARGS_OBJECT;
        f.call_end = "}";
        f.call_close = "<|end_message|>";
        f.triggers = triggers;
        f.n_triggers = 1;
        return f;
    }();
    return &fmt;
}
} // namespace inkling2loop
