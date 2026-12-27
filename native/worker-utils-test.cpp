#include "worker-utils.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

static bool close(double left, double right, double tolerance = 1e-12) {
    return std::abs(left - right) <= tolerance;
}

static void check(bool condition) {
    if (!condition) throw std::runtime_error("worker utility assertion failed");
}

int main() {
    {
        const std::string header = "rubric: β\n\nSTATE:";
        const std::string text = header + "\nnote\n\nReply with one option label only.";
        check(sidepull::is_sha256(std::string(64, 'd')));
        check(!sidepull::is_sha256(std::string(63, '0')));
        check(!sidepull::is_sha256(std::string(64, 'Z')));
        check(sidepull::matches_rubric_message(text, header.size()));
        check(!sidepull::matches_rubric_message(text + ".", header.size()));
        check(!sidepull::matches_rubric_message(text, header.size() - 1));
        check(!sidepull::matches_rubric_message(text, std::numeric_limits<size_t>::max()));
        check(!sidepull::matches_rubric_message(header + "\n", header.size()));
        check(!sidepull::matches_rubric_message(text, 0));
    }
    {
        check(setenv("CUDA_VISIBLE_DEVICES", "fixture", 1) == 0);
        sidepull::configure_cuda_visibility(true);
        check(std::string(std::getenv("CUDA_VISIBLE_DEVICES")) == "fixture");
        sidepull::configure_cuda_visibility(false);
        check(std::string(std::getenv("CUDA_VISIBLE_DEVICES")).empty());
    }
    {
        const auto parse = [](const std::vector<const char *> & flags) {
            std::vector<const char *> args{"probe", "--model", "fixture.gguf", "--runtime-dir", "lib"};
            args.insert(args.end(), flags.begin(), flags.end());
            return sidepull::parse_probe_args(static_cast<int>(args.size()), args.data());
        };
        const auto cpu = parse({"--allow-cpu"});
        check(!cpu.gpu && cpu.threads == 2);
        check(cpu.model_path == "fixture.gguf" && cpu.runtime_dir == "lib");
        check(parse({"--allow-cpu", "--threads", "1"}).threads == 1);
        check(parse({"--gpu"}).gpu);
        const auto gpu = parse({"--threads", "5", "--allow-gpu"});
        check(gpu.gpu && gpu.threads == 5);
        for (const auto & flags : std::vector<std::vector<const char *>>{
                {}, {"--allow-cpu", "--gpu"}, {"--allow-gpu", "--allow-cpu"},
                {"--threads", "8"}, {"--allow-cpu", "--threads", "0"},
                {"--allow-cpu", "--threads", "2junk"}, {"--allow-cpu", "--threads"}}) {
            bool rejected = false;
            try {
                (void) parse(flags);
            } catch (const std::runtime_error &) {
                rejected = true;
            }
            check(rejected);
        }
    }
    {
        check(sidepull::prefill_boundary(0, 256) == 0);
        check(sidepull::prefill_boundary(255, 256) == 0);
        check(sidepull::prefill_boundary(256, 256) == 256);
        check(sidepull::prefill_boundary(511, 256) == 256);
        check(sidepull::prefill_boundary(512, 256) == 512);
        check(sidepull::prefill_boundary(513, 192) == 384);
        check(sidepull::prefill_boundary(127, 64) == 0);
        check(sidepull::prefill_boundary(128, 64) == 128);
        check(sidepull::prefill_boundary(193, 1) == 193);
        std::vector<int> head(513, 1);
        std::vector<int> prompt(700, 1);
        check(sidepull::state_prefix_tokens(head, prompt, 256) == 512);
        head.pop_back();
        check(sidepull::state_prefix_tokens(head, prompt, 256) == 256);
        check(sidepull::state_prefix_tokens(head, prompt, 1) == 511);
        check(sidepull::rubric_prefix_tokens(head, prompt) == 511);
        prompt[320] = 2;
        check(sidepull::state_prefix_tokens(head, prompt, 256) == 256);
        prompt[255] = 2;
        check(sidepull::state_prefix_tokens(head, prompt, 256) == 0);
        check(sidepull::state_prefix_tokens({}, prompt, 256) == 0);
        check(sidepull::state_prefix_tokens(head, {}, 256) == 0);
    }
    {
        const std::vector<int> head{1, 2, 3, 4};
        const std::vector<int> prompt{1, 2, 3, 42, 6};
        const std::vector<int> next_state{1, 2, 3, 8, 7};
        const std::vector<int> changed_template{1, 9, 3, 42, 6};
        const auto n = sidepull::rubric_prefix_tokens(head, prompt);
        check(n == 3);
        const std::vector<int> cached(prompt.begin(), prompt.begin() + n);
        check(sidepull::exact_prefix(cached, next_state, n));
        check(!sidepull::exact_prefix(cached, changed_template, n));
        check(!sidepull::exact_prefix(cached, prompt, n - 1));
        check(!sidepull::exact_prefix(cached, prompt, n + 1));
        check(!sidepull::exact_prefix(cached, cached, n));
        check(sidepull::rubric_prefix_tokens(head, changed_template) == 0);
        check(sidepull::rubric_prefix_tokens(head, cached) == 0);
        check(sidepull::rubric_prefix_tokens({}, prompt) == 0);
    }
    {
        check(sidepull::noul_true({0.0, 0.0}));
        check(sidepull::noul_true({1000.0, -1000.0}));
        check(!sidepull::noul_true({-1000.0, 1000.0}));
        bool rejected = false;
        try {
            (void) sidepull::noul_true({1.0, 0.0, 0.0});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected);
    }
    {
        const auto probabilities = sidepull::stable_softmax({0.0, std::log(3.0)});
        check(close(probabilities.at(0), 0.25));
        check(close(probabilities.at(1), 0.75));
    }
    {
        const auto probabilities = sidepull::stable_softmax(
            {10000.0, 9999.0, -10000.0});
        check(close(probabilities.at(0) + probabilities.at(1) + probabilities.at(2), 1.0));
        check(probabilities.at(0) > probabilities.at(1));
        check(probabilities.at(2) >= 0.0);
    }
    {
        const std::vector<double> vocabulary{0.0, 1.0, 2.0, -1.0};
        const auto summary = sidepull::summarize_vocabulary(vocabulary, {1, 3});
        const double denominator = 1.0 + std::exp(1.0) + std::exp(2.0) + std::exp(-1.0);
        check(close(summary.allowed_mass, (std::exp(1.0) + std::exp(-1.0)) / denominator));
        check(summary.argmax_token_id == 2);
        check(summary.argmax_logit == 2.0);
    }
    {
        check(sidepull::single_suffix_token(
            std::vector<int>{1, 2}, std::vector<int>{1, 2, 7}) == 7);
        bool rejected = false;
        try {
            (void) sidepull::single_suffix_token(
                std::vector<int>{1, 2}, std::vector<int>{1, 9, 7});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected);
    }
    {
        std::vector<float> rows{1.0f, 2.0f, 3.0f, 4.0f};
        sidepull::apply_steering(
            rows, 2, {10.0f, 100.0f}, 0.5, sidepull::steering_scope::all);
        check((rows == std::vector<float>{6.0f, 52.0f, 8.0f, 54.0f}));
    }
    {
        std::vector<float> rows{1.0f, 2.0f, 3.0f, 4.0f};
        sidepull::apply_steering(
            rows, 2, {10.0f, 100.0f}, 1.0, sidepull::steering_scope::last);
        check((rows == std::vector<float>{1.0f, 2.0f, 13.0f, 104.0f}));
        sidepull::apply_steering(
            rows, 2, {10.0f, 100.0f}, 0.0, sidepull::steering_scope::all);
        check((rows == std::vector<float>{1.0f, 2.0f, 13.0f, 104.0f}));
    }
    {
        // Every rejection leaves the rows untouched.
        const auto rejected = [](std::vector<float> rows, size_t width,
                                 const std::vector<float> & direction, double alpha) {
            const std::vector<float> before = rows;
            try {
                sidepull::apply_steering(
                    rows, width, direction, alpha, sidepull::steering_scope::all);
            } catch (const std::runtime_error &) {
                return rows == before;
            }
            return false;
        };
        check(rejected({1.0f, 2.0f}, 2, {1.0f}, 1.0));
        check(rejected({1.0f, 2.0f, 3.0f}, 2, {1.0f, 1.0f}, 1.0));
        check(rejected({}, 1, {1.0f}, 1.0));
        check(rejected({1.0f}, 1, {1.0f}, std::numeric_limits<double>::infinity()));
        check(rejected({1e38f}, 1, {1e38f}, 10.0));
    }
    {
        const auto chunks = sidepull::prefill_chunks(513, 256);
        check((chunks == std::vector<size_t>{256, 256, 1}));
        bool rejected = false;
        try {
            (void) sidepull::prefill_chunks(0, 256);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected);
    }
    {
        const std::vector<float> h{3.0f, 4.0f};
        const std::vector<float> gamma{2.0f, 0.5f};
        const auto normed = sidepull::rms_norm(h.data(), gamma.data(), 2, 1e-6f);
        const double inv_rms = 1.0 / std::sqrt((9.0 + 16.0) / 2.0 + 1e-6);
        check(close(normed.at(0), 3.0 * inv_rms * 2.0, 1e-6));
        check(close(normed.at(1), 4.0 * inv_rms * 0.5, 1e-6));
        check(close(sidepull::apply_softcap(0.0, 30.0), 0.0));
        check(close(sidepull::apply_softcap(30.0, 30.0), 30.0 * std::tanh(1.0)));
    }
    {
        sidepull::tuned_lens_model lens;
        lens.n_embd = 2;
        lens.rms_norm_eps = 1e-6f;
        lens.logit_softcap = 0.0;
        lens.label_token_ids = {10, 11, 12};
        lens.weight = {1.0f, 0.0f, 0.0f, 1.0f};
        lens.bias = {0.0f, 0.0f};
        lens.output_norm = {1.0f, 1.0f};
        lens.unembed = {2.0f, 0.0f, 0.0f, 2.0f, -1.0f, -1.0f};
        lens.gate.min_logit_margin = 0.4;
        lens.gate.min_entropy_concentration = 0.1;
        lens.gate.temperatures = {{2, 1.0}};
        lens.validate();

        const std::vector<float> h18{4.0f, 0.0f};
        std::vector<float> h30_pred;
        std::vector<float> normalized;
        lens.project_and_normalize(h18.data(), h30_pred, normalized);
        const auto logits = lens.score_labels(normalized);
        check(logits.size() == 3);
        check(logits.at(0) > logits.at(1));
        check(logits.at(1) > logits.at(2));

        check(lens.gate.passes({logits.at(0), logits.at(1)}));
        check(!lens.gate.passes({1.0, 0.99}));
    }
    return 0;
}
