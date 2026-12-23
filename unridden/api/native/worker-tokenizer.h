#pragma once

#include "chat.h"
#include "llama.h"
#include "nlohmann/json.hpp"
#include "worker-utils.h"

#include <algorithm>
#include <chrono>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sidepull {

inline constexpr const char * GLIMMER_TEMPLATE_DATE = "2026-12-21";

template <typename PromptT>
std::string prompt_to_string(const PromptT & prompt) {
    if constexpr (std::is_same_v<std::decay_t<PromptT>, std::string>) {
        return prompt;
    } else {
        return prompt.str();
    }
}

inline std::string render_prompt(
        const nlohmann::ordered_json & messages,
        const common_chat_templates * templates,
        const std::string & answer_prefix,
        bool is_muse_glimmer = false) {
    common_chat_templates_inputs inputs;
    // llama.cpp v0.4.1 moved the common library off nlohmann and onto its own
    // common_json. The protocol stays nlohmann, so the already-validated message
    // array is handed over verbatim through its serialization: the template sees
    // exactly the messages it saw before.
    inputs.messages = common_chat_msgs_parse_oaicompat(
        common_json::parse(messages.dump()));
    inputs.enable_thinking = false;
    inputs.chat_template_kwargs["enable_thinking"] = "false";
    if (is_muse_glimmer) {
        inputs.chat_template_kwargs["current_date"] = nlohmann::json(GLIMMER_TEMPLATE_DATE).dump();
        inputs.chat_template_kwargs["reasoning_effort"] = "\"low\"";
    }
    inputs.now = std::chrono::system_clock::time_point{};
    const std::string rendered =
        prompt_to_string(common_chat_templates_apply(templates, inputs).prompt);
    if (is_muse_glimmer) {
        // Muse Glimmer's template ends with "<|start|>assistant" and emits
        // " to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>".
        // An empty self-turn before to=user matches its chat layout without
        // generating tokens.
        return rendered +
            " to=self<|message|><|eom|><|start|>assistant to=user<|message|>" +
            answer_prefix;
    }
    return rendered + answer_prefix;
}

inline std::vector<llama_token> tokenize(
        const llama_vocab * vocab, const std::string & text, bool add_special = true) {
    std::vector<llama_token> tokens(std::min<size_t>(text.size() + 2, 16384));
    const auto encode = [&] {
        return llama_tokenize(
            vocab, text.data(), text.size(), tokens.data(), tokens.size(), add_special, true);
    };
    const int written = encode();
    if (written > 0) {
        tokens.resize(static_cast<size_t>(written));
    } else {
        if (written == 0 || written == std::numeric_limits<int32_t>::min()) {
            throw std::runtime_error("Empty or invalid tokenization");
        }
        tokens.resize(static_cast<size_t>(-written));
        if (encode() != -written) throw std::runtime_error("Tokenization size changed");
    }
    return tokens;
}

inline std::vector<llama_token> verified_answer_suffix(
        const llama_vocab * vocab, const std::string & answer_prefix,
        const std::vector<std::string> & labels, const std::vector<int> & ids) {
    if (labels.empty() || labels.size() != ids.size() ||
            llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_BPE) return {};

    // Appending one uppercase label must never complete a special-token spelling.
    constexpr int markers = LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED;
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
        if (!(llama_vocab_get_attr(vocab, i) & (markers | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
        char piece[256];
        const int n = llama_token_to_piece(vocab, i, piece, sizeof(piece), 0, true);
        if (n <= 0 || (piece[n - 1] >= 'A' && piece[n - 1] <= 'Z')) return {};
    }

    try {
        // Glimmer's BPE tokenizer partitions at this marker before encoding the last fragment.
        const std::string marker = "<|message|>";
        const auto boundary = tokenize(vocab, marker, false);
        if (boundary.size() != 1 || !(llama_vocab_get_attr(vocab, boundary.front()) & markers) ||
                marker != llama_vocab_get_text(vocab, boundary.front())) return {};
        const auto text = marker + answer_prefix;
        const auto suffix = tokenize(vocab, text, false);
        if (suffix.front() != boundary.front()) return {};
        for (size_t i = 0; i < labels.size(); ++i) {
            if (labels[i].size() != 1 || labels[i][0] < 'A' || labels[i][0] > 'Z') return {};
            const auto extended = tokenize(vocab, text + labels[i], false);
            if (single_suffix_token(suffix, extended) != ids[i]) return {};
        }
        return suffix;
    } catch (const std::runtime_error &) {
        return {};
    }
}

inline bool matches_answer_suffix(
        const std::vector<llama_token> & tokens, const std::vector<llama_token> & suffix) {
    return !suffix.empty() && tokens.size() >= suffix.size() &&
        std::equal(suffix.rbegin(), suffix.rend(), tokens.rbegin());
}

}
