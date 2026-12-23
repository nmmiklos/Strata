// Random conversations on the ring-exact cache model (kv_sim.hpp): appends, rewinds, retries, hang-ups, images, session
// switches, prompts beyond the context.  Every row every pass reads is checked, and every reuse decision is compared with
// an exhaustive search.  Then the same with deliberate mistakes, which must be caught.

#include "kv_sim.hpp"

#include <cstdio>
#include <cstdlib>

using namespace kvsim;

struct Totals { int requests = 0, errors = 0, reused = 0, from_copy = 0, unparked = 0, cancelled = 0, refused = 0, images = 0; std::string first; };

static Totals fuzz(const Shape& s, Policy p, int sessions, int requests, uint32_t seed, int longest) {
    Totals t;
    const int32_t kStart = s.start_id, kUser = s.user_id, kEot = s.eot_id;
    for (int session = 0; session < sessions; ++session) {
        std::mt19937 rng(seed + static_cast<uint32_t>(session));
        auto pick = [&rng](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
        Engine e(s, p, seed ^ 77u);
        struct Conv { std::vector<int32_t> ids; std::vector<std::pair<int, int>> images; };
        std::vector<Conv> convs(1);
        convs[0].ids = {kStart, 9, 1, 2, kEot};
        auto words = [&](Conv& c, int n) {
            while (n-- > 0) {
                const int what = pick(0, 19);
                if (what == 0) { c.ids.push_back(kEot); c.ids.push_back(kStart); c.ids.push_back(kUser); }
                else if (what == 1 && p.verify_best) {               // an image: its rows must not be split
                    const int from = static_cast<int>(c.ids.size()), len = pick(2, 3 * s.chunk), id = pick(0, 2);  // longer than the ring's slack
                    for (int i = 0; i < len; ++i) c.ids.push_back(1000 + id * 100 + i);
                    c.images.push_back({from, from + len});
                } else c.ids.push_back(pick(1, 2));                   // few different words: accidental common starts
            }
        };
        for (int k = 0; k < requests; ++k) {
            Conv c = convs[static_cast<size_t>(pick(0, static_cast<int>(convs.size()) - 1))];
            const int what = pick(0, 9);
            if (what <= 2 && c.ids.size() > 6) {                      // back to an earlier place
                const int at = pick(0, 3) ? pick(std::max(5, static_cast<int>(c.ids.size()) - 2 * s.cap), static_cast<int>(c.ids.size()) - 1)
                                          : pick(5, static_cast<int>(c.ids.size()) - 1);
                c.ids.resize(static_cast<size_t>(at));
                while (!c.images.empty() && c.images.back().second > at) {
                    if (c.images.back().first < at) c.ids.resize(static_cast<size_t>(c.images.back().first));
                    c.images.pop_back();
                }
            }
            if (what != 3) words(c, pick(1, pick(0, 3) ? s.chunk : 3 * s.cap));      // what == 3: the same prompt again
            c.ids.push_back(3);                                                      // a prompt ends with text
            if (static_cast<int>(c.ids.size()) > longest) { c = Conv{}; c.ids = {kStart, 9, 1, 2, kEot, 1}; }
            Request q;
            q.prompt = c.ids;
            q.images = c.images;
            for (int g = pick(0, pick(0, 3) ? s.chunk : 2 * s.cap); g > 0; --g) q.gen.push_back(pick(1, 2));
            if (pick(0, 7) == 0) q.cancel_at = pick(0, static_cast<int>(q.prompt.size()));
            if (pick(0, 19) == 0) q.max_new = s.max_ctx;                             // refused: must leave everything as it was
            const Outcome o = e.run(q);
            ++t.requests;
            t.reused += o.cached > 0; t.from_copy += o.source >= 0; t.unparked += o.parked_in; t.cancelled += o.cancelled;
            t.refused += o.refused; t.images += !q.images.empty();
            if (!o.cancelled && !o.refused) c.ids.insert(c.ids.end(), q.gen.begin(), q.gen.end());
            if (pick(0, 5) == 0 && convs.size() < 4) convs.push_back(c);
            else convs[static_cast<size_t>(pick(0, static_cast<int>(convs.size()) - 1))] = c;
            if (e.errors) break;
        }
        t.errors += e.errors;
        if (t.first.empty() && e.errors) t.first = "session " + std::to_string(session) + ": " + e.first_error;
    }
    return t;
}

int main() {
    Shape small;                                    // the real proportions, a thousand times smaller
    small.window = 8; small.chunk = 4; small.cap = 12;
    small.dwindow = 8; small.block = 2; small.dcap = 12;
    small.max_ctx = 400; small.start_id = 50; small.user_id = 51; small.eot_id = 52;
    small.target_ring_bytes = 120; small.draft_ring_bytes = 40; small.global_row_bytes = 4;

    std::vector<std::pair<std::string, Policy>> policies(6);
    policies[0].first = "today";
    policies[1].first = "a";       policies[1].second.a = true;
    policies[2] = policies[1];     policies[2].first = "a+a2";     policies[2].second.a2 = true;
    policies[3] = policies[2];     policies[3].first = "a+a2+b";   policies[3].second.b = true;
    policies[4] = policies[3];     policies[4].first = "a+a2+b+c"; policies[4].second.c = true;
    policies[5] = policies[2];     policies[5].first = "a+a2+c";   policies[5].second.c = true;
    for (auto& e : policies) {
        Policy& p = e.second;
        p.verify_best = true;
        p.min_gap = 16; p.max_checkpoints = 8; p.keep_recent = 2; p.keep_turns = 1; p.min_loss = 1; p.min_gain = 1; p.park_budget = 5000;
    }
    int bad = 0;
    auto show = [&](const std::string& name, const Totals& t, bool want_errors) {
        const bool ok = (t.errors > 0) == want_errors;
        bad += !ok;
        std::printf("[%s] %-34s %6d requests: %5d reuse, %5d from a copy, %5d from a parked one, %4d hang-ups, %4d refused, %5d with images%s%s\n",
                    ok ? "PASS" : "FAIL", name.c_str(), t.requests, t.reused, t.from_copy, t.unparked, t.cancelled, t.refused, t.images,
                    t.errors ? " | " : "", t.first.c_str());
    };
    for (bool dflash : {true, false}) {
        Shape s = small;
        s.dflash = dflash;
        for (const auto& e : policies) show(e.first + (dflash ? "" : ", no drafter"), fuzz(s, e.second, 300, 60, 1000, 300), false);
    }
    const Policy full = policies[4].second;
    auto broken = [&](const char* name, bool Policy::*flag) {
        Policy p = full;
        p.*flag = true;
        show(std::string("mistake: ") + name, fuzz(small, p, 300, 60, 1000, 300), true);
    };
    broken("copies not cut back", &Policy::bug_no_trim);
    broken("ring limit off by one", &Policy::bug_slack);
    broken("image clamp after the ring check", &Policy::bug_clamp_after);
    broken("drafter floor off by one", &Policy::bug_floor);

    // the real shape, fewer and longer conversations
    Shape real;
    real.user_id = 1556; real.max_ctx = 40000;
    Policy p = full;
    p.verify_best = false; p.min_gap = 8192; p.max_checkpoints = 8; p.keep_recent = 3; p.keep_turns = 2; p.min_loss = 256; p.min_gain = 256;
    p.park_budget = size_t(3) << 30;
    show("real shape, a+a2+b+c", fuzz(real, p, 6, 40, 5000, 36000), false);
    Policy today;
    show("real shape, today", fuzz(real, today, 6, 40, 5000, 36000), false);
    std::printf(bad ? "[glimmer_kv_sim_tests] %d FAILED\n" : "[glimmer_kv_sim_tests] ALL PASSED\n", bad);
    return bad ? 1 : 0;
}
