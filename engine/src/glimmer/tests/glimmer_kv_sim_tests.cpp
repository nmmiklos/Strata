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

// Too small a budget for everything: what is given up for what?
static bool tight_budgets(const Shape& s, Policy p) {
    const int32_t start = s.start_id, eot = s.eot_id;
    std::vector<int32_t> a = {start, 9, 1, 2, eot, 3}, b = {start, 8, eot};    // system prompts of 5 and 3 tokens
    b.resize(33, 1);
    p.keep.min_gain = 3;                                                       // the first token, which both share, is not worth a copy
    auto ask = [](Engine& e, std::vector<int32_t> prompt, std::vector<int32_t> gen) {
        Request q;
        q.prompt = std::move(prompt);
        q.gen = std::move(gen);
        return e.run(q);
    };
    bool ok = true;
    {   // a parked with its copy: 119 bytes, the first copy of b: 40, the one at the end of b: 160. The last one does not fit with the first, so a stays.
        p.keep.budget = 170;
        Engine e(s, p);
        ask(e, a, {1, 2});
        ok = ok && ask(e, b, {1, 2}).parked_out && e.keeper.parked.size() == 1 && e.keeper.checkpoints.size() == 1;
        a.insert(a.end(), {1, 2, 3});
        const Outcome o = ask(e, a, {1});
        ok = ok && o.parked_in && o.cached == 7;
        ok = ok && e.errors == 0;
    }
    {   // room for the first copy and one more: the newest one
        p.keep.budget = 210;
        Engine e(s, p);
        for (int turn = 0; turn < 4; ++turn) {
            ask(e, b, {1, 2});
            ok = ok && e.keeper.checkpoints.size() == 2 && e.keeper.checkpoints.front().kind == CheckpointKind::Head &&
                 e.keeper.checkpoints.back().pos == static_cast<int64_t>(b.size());
            b.resize(b.size() + 30, 1);
        }
        ok = ok && e.errors == 0;
    }
    {   // the copies at the head (40) and at the user turn (120) fit, the one at the end (160) does not fit even with the head alone: both stay
        p.keep.budget = 190;
        Engine e(s, p);
        std::vector<int32_t> c = {start, 9, 1, 2, eot};
        c.resize(38, 1);
        c.insert(c.end(), {eot, start, s.user_id});
        c.resize(80, 2);
        ask(e, c, {1, 2});
        ok = ok && e.keeper.checkpoints.size() == 2 && e.keeper.checkpoints.back().kind == CheckpointKind::UserTurn;
        c.resize(42);
        c.resize(70, 1);                                                       // the last user message again, with other words
        ok = ok && ask(e, c, {1}).cached == 40 && e.errors == 0;
    }
    {   // a grew from 7 to 107 tokens, now it is too large: its older state stays. (It was read again, a gain of 7 tokens was not enough.)
        p.keep.budget = 400;
        p.keep.min_gain = 50;
        p.verify_best = false;                                                 // the search does not know such a limit
        Engine e(s, p);
        std::vector<int32_t> other = {start, 7, eot, 3}, grown = {start, 9, 1, 2, eot, 3, 1};
        ask(e, grown, {});
        ok = ok && ask(e, other, {}).parked_out;
        grown.resize(107, 1);
        ok = ok && !ask(e, grown, {}).parked_in;
        ok = ok && !ask(e, other, {}).parked_out;
        grown.resize(8);
        e.keeper.min_gain = 3;
        const Outcome o = ask(e, grown, {});
        ok = ok && o.parked_in && o.cached == 7;
        ok = ok && e.errors == 0;
    }
    return ok;
}

// What happens to the copies when the caches are lost or written by a call without a prompt. No random run does that while copies exist.
static bool caches_lost(const Shape& s, const Policy& p) {
    auto ask = [](Engine& e, const std::vector<int32_t>& prompt, std::vector<int32_t> gen) {
        Request q;
        q.prompt = prompt;
        q.gen = std::move(gen);
        return e.run(q);
    };
    std::vector<int32_t> a = {s.start_id, 9, 1, 2, s.eot_id}, b = {s.start_id, 8, s.eot_id};
    a.resize(60, 1);
    b.resize(60, 2);
    bool ok = true;
    {   // an error, a hang-up while a picture is read: the parked conversation is still good, the live one is not
        Engine e(s, p);
        ask(e, a, {1, 2});
        ok = ok && ask(e, b, {1, 2}).parked_out;
        e.invalidate();
        std::vector<int32_t> next = a;
        next.insert(next.end(), {1, 2, 3});
        const Outcome back = ask(e, next, {1, 2});                             // with its reply, as if nothing had happened
        ok = ok && back.parked_in && !back.parked_out && back.cached == 61;
        b.push_back(3);
        ok = ok && ask(e, b, {1, 2}).cached <= 1 && e.errors == 0;
    }
    {   // rows without a prompt belong to no conversation: no copy survives them and none is made of them
        Engine e(s, p);
        ask(e, a, {1, 2});
        ok = ok && !e.keeper.checkpoints.empty();
        e.explicit_rows(0, 2 * s.chunk);
        ok = ok && e.keeper.checkpoints.empty();
        ok = ok && ask(e, a, {1}).cached == 0 && e.errors == 0;                // the same tokens as before, but not the same rows
    }
    return ok;
}

int main() {
    Shape small;                                    // the engine's proportions, about a hundred times smaller: the drafter's ring has the least room
    small.window = 16; small.chunk = 8; small.cap = 24;
    small.dwindow = 16; small.block = 2; small.dcap = 20;
    small.max_ctx = 400; small.start_id = 50; small.user_id = 51; small.eot_id = 52;
    small.target_row_bytes = 5; small.draft_row_bytes = 2; small.global_row_bytes = 4;

    std::vector<std::pair<std::string, Policy>> policies(8);
    policies[0].first = "today";
    policies[1].first = "a";       policies[1].second.a = true;
    policies[2] = policies[1];     policies[2].first = "a+a2";     policies[2].second.a2 = true;
    policies[3] = policies[2];     policies[3].first = "a+a2+b";   policies[3].second.b = true;
    policies[4] = policies[3];     policies[4].first = "a+a2+b+c"; policies[4].second.c = true;
    policies[5] = policies[2];     policies[5].first = "a+a2+c";   policies[5].second.c = true;
    policies[6] = policies[1];     policies[6].first = "a+b";      policies[6].second.b = true;    // without a2 a hang-up invalidates the caches
    policies[7] = policies[6];     policies[7].first = "a+b+c";    policies[7].second.c = true;
    for (auto& e : policies) {
        Policy& p = e.second;
        p.verify_best = true;
        p.keep.max_checkpoints = 8; p.keep.min_loss = 1; p.keep.min_gain = 1; p.keep.budget = 5000;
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
    {
        Policy p = full;
        p.keep.budget = 900;
        show("small budget", fuzz(small, p, 300, 60, 2000, 300), false);
        p = full;
        p.no_ram_every = 3;
        show("host RAM often short", fuzz(small, p, 300, 60, 3000, 300), false);
        p = full;
        p.verify_best = false;                      // the search does not know these limits
        p.keep.min_gain = 10; p.keep.min_loss = 6;
        show("small gains are not worth a copy", fuzz(small, p, 300, 60, 4000, 300), false);
    }
    {
        const bool ok = tight_budgets(small, full);
        bad += !ok;
        std::printf("[%s] tight budgets: no parked conversation is given up for a copy that does not fit, the newest copy replaces older ones, "
                    "a conversation that became too large keeps its older state\n",
                    ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = caches_lost(small, full);
        bad += !ok;
        std::printf("[%s] lost caches and rows without a prompt: a parked conversation comes back, nothing of the lost one is used\n", ok ? "PASS" : "FAIL");
    }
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
    p.verify_best = false;
    p.keep = KvKeeper{};                            // the engine's settings
    show("real shape, a+a2+b+c", fuzz(real, p, 6, 40, 5000, 36000), false);
    p.no_ram_every = 3;
    show("real shape, host RAM often short", fuzz(real, p, 6, 40, 6000, 36000), false);
    Policy today;
    show("real shape, today", fuzz(real, today, 6, 40, 5000, 36000), false);
    std::printf(bad ? "[glimmer_kv_sim_tests] %d FAILED\n" : "[glimmer_kv_sim_tests] ALL PASSED\n", bad);
    return bad ? 1 : 0;
}
