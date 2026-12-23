// Random conversations on the ring-exact cache model (kv_sim.hpp): appends, rewinds, retries, hang-ups, images, session
// switches, prompts beyond the context.  Every row every pass reads is checked, and every reuse decision is compared with
// an exhaustive search.  Then the same with deliberate mistakes, which must be caught.

#include "kv_sim.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>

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
                    for (int i = 0; i + 1 < len; ++i) c.ids.push_back(1000 + id * 100 + i);
                    c.ids.push_back(5000 + id * 100 + len);          // two pictures may begin with the same ids, but never have all of them in common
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
    {   // a new conversation with the system prompt of a: the copy at its end (120) and all of a (565) fit exactly, the copy at the end of a does not
        std::vector<int32_t> c = {start};
        c.resize(39, 7);
        c.push_back(eot);
        std::vector<int32_t> d = c;
        c.resize(100, 1);
        d.resize(100, 2);
        for (const size_t less : {0, 1}) {
            p.keep.budget = 564 + 120 - less;
            Engine e(s, p);
            ask(e, c, {1, 2});
            ok = ok && e.keeper.checkpoints.size() == 2;
            const Outcome o = ask(e, d, {});
            ok = ok && o.cached == 40 && o.parked_out == (less == 0) && e.errors == 0;      // one byte less: c is not parked, and its copies stay
        }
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

struct Cache {                                      // caches for lists made by hand: only sizes, no rows
    std::vector<int32_t> cached_prompt;
    int kv_valid_end = 0, target_sw_win = 16, target_swa_ring_cap = 24;
    bool kv_corrupted = false;
    int64_t target_swa_oldest = 0, draft_kv_oldest = 0, draft_kv_valid_from = 0;
    size_t next = 0;                                // bytes of the next copy
    bool fails = false;
    size_t kv_range_bytes(int64_t, bool, bool) const { return next; }
    std::shared_ptr<void> save_kv(int64_t, bool, bool) {
        if (fails) throw std::runtime_error("the card does not answer");
        return std::make_shared<int>(0);
    }
    void load_kv(const void*) {}
};

// Lists made by hand: what a new copy does to the older ones where no run of the model engine comes by.
static bool lists_by_hand() {
    using Kind = CheckpointKind;
    struct Copy { int64_t pos; Kind kind; size_t bytes; };
    // A parked conversation. copy: the bytes of its checkpoint, which is in its middle, or five tokens before its end when it stands in for the start of a turn.
    struct Talk { size_t tokens, bytes, copy = 0; bool borrowed = false; int64_t turn = -1; };
    std::vector<int32_t> prompt = {50, 9, 52};      // the system prompt ends at 3
    prompt.resize(80, 1);
    // The prompt is read from `begin` to its end and a copy of `next` bytes is asked for there: a head with begin = 0.
    auto run = [&](size_t budget, const std::vector<Copy>& copies, const std::vector<Talk>& parked, int begin, size_t next, int recent = 2) {
        Cache c;
        auto oldest = [&](int64_t written) { return std::max<int64_t>(0, written - c.target_swa_ring_cap); };
        KvKeeper k;
        k.budget = budget;
        k.keep_recent = recent;
        k.min_gain = 1;
        k.start_id = 50; k.user_id = 51; k.end_id = 52;
        k.prepare(c, prompt, false, nullptr);
        auto checkpoint = [&](const Copy& x) {
            KvCheckpoint p;
            p.pos = x.pos; p.kind = x.kind; p.bytes = x.bytes; p.rings = std::make_shared<int>(0); p.target_oldest = oldest(x.pos);
            return p;
        };
        for (const Copy& x : copies) k.checkpoints.push_back(checkpoint(x));
        for (const Talk& x : parked) {
            ParkedConversation e;
            e.ids.resize(x.tokens); e.row_bytes = x.bytes; e.target_oldest = oldest(static_cast<int64_t>(x.tokens)); e.borrowed = x.borrowed;
            if (x.copy > 0) {
                e.checkpoints.push_back(checkpoint({static_cast<int64_t>(x.turn < 0 ? x.tokens / 2 : x.tokens - 5), Kind::PromptEnd, x.copy}));
                e.checkpoints[0].turn = x.turn;
            }
            k.parked.push_back(e);
        }
        c.target_swa_oldest = oldest(static_cast<int64_t>(prompt.size()));
        c.next = next;
        k.rows_done(c, begin, static_cast<int>(prompt.size()));
        return k;
    };
    auto is = [](const KvKeeper& k, const std::vector<Copy>& want) {
        return std::equal(k.checkpoints.begin(), k.checkpoints.end(), want.begin(), want.end(),
                          [](const KvCheckpoint& a, const Copy& b) { return a.pos == b.pos && a.kind == b.kind && a.bytes == b.bytes; });
    };
    const Copy head{40, Kind::Head, 40}, turn{60, Kind::UserTurn, 120}, same{80, Kind::UserTurn, 120};
    bool ok = is(run(300, {head, same}, {}, 8, 130), {head, {80, Kind::UserTurn, 130}});      // the same place again: one copy, the more important kind
    ok = ok && is(run(190, {head, turn}, {}, 0, 200), {head, turn});                          // a new head that does not fit: the old one is still the head
    ok = ok && is(run(500, {head, turn}, {}, 0, 200), {{40, Kind::PromptEnd, 40}, {60, Kind::PromptEnd, 120}, {80, Kind::Head, 200}});
    ok = ok && is(run(170, {head}, {}, 8, 130), {head, {80, Kind::PromptEnd, 130}}) && is(run(169, {head}, {}, 8, 130), {head});     // fits exactly, one byte short
    // One of three parked conversations has to go: the shortest of the one not used for longest (the first) and all whose start was borrowed (true). The last list is an old session, a
    // main conversation next to a second one, and a sub-agent that has ended.
    using Three = std::vector<std::pair<size_t, bool>>;
    for (const auto& [three, gone] : std::vector<std::pair<Three, int>>{{{{200, false}, {190, false}, {210, false}}, 0},
                                                                        {{{200, false}, {180, false}, {190, true}}, 2},
                                                                        {{{200, false}, {210, true}, {220, true}}, 0},
                                                                        {{{200, true}, {190, true}, {210, false}}, 1},
                                                                        {{{200, false}, {200, true}, {210, false}}, 1},      // of the same length: the borrowed one
                                                                        {{{210, false}, {200, true}, {200, true}}, 1},       // and of two of those the older one
                                                                        {{{200, true}, {200, true}, {210, false}}, 0},
                                                                        {{{100, false}, {230, true}, {40, true}}, 2}}) {
        std::vector<Talk> talks;
        for (const auto& [tokens, borrowed] : three) talks.push_back({tokens, 220 + talks.size(), 0, borrowed});
        const KvKeeper k = run(700, {head}, talks, 8, 100);
        talks.erase(talks.begin() + gone);
        ok = ok && is(k, {head, {80, Kind::PromptEnd, 100}}) && std::equal(k.parked.begin(), k.parked.end(), talks.begin(), talks.end(), [](const ParkedConversation& a, const Talk& b) {
                 return a.row_bytes == b.bytes;
             });
    }
    // What goes first saves the fewest tokens per byte: the copy at 20 (20 tokens for 100 bytes), then half of the 100 tokens of the parked conversation, then the copy at 60 (60, now that
    // nothing is below it).
    const std::vector<Copy> two = {{20, Kind::PromptEnd, 100}, {60, Kind::PromptEnd, 100}};
    const Copy last{80, Kind::PromptEnd, 100};
    for (const auto& [budget, copies, left] : std::vector<std::tuple<size_t, std::vector<Copy>, size_t>>{
             {400, {two[0], two[1], last}, 1}, {399, {two[1], last}, 1}, {300, {two[1], last}, 1}, {299, {two[1], last}, 0}, {200, {two[1], last}, 0}, {199, {last}, 0}, {99, two, 1}}) {
        const KvKeeper r = run(budget, two, {{100, 100}}, 8, 100);
        ok = ok && is(r, copies) && r.parked.size() == left;
    }
    // Its checkpoint counts to its size: half of 200 tokens for 200 bytes, less than the copy at 60.
    ok = ok && is(run(400, two, {{200, 100, 100}}, 8, 100), {two[1], last}) && run(400, two, {{200, 100, 100}}, 8, 100).parked.size() == 1;
    ok = ok && is(run(399, two, {{200, 100, 100}}, 8, 100), {two[1], last}) && run(399, two, {{200, 100, 100}}, 8, 100).parked.empty();
    // Worth the same: half of 80 tokens for 100 bytes, and the copy at 40, which is surely used when the prompt comes back to it. The parked conversation goes.
    ok = ok && is(run(299, {{40, Kind::PromptEnd, 100}}, {{80, 100}}, 8, 100), {{40, Kind::PromptEnd, 100}, last});
    // The copy at 72 is worth nothing, the new one at 80 serves its place, too. After it, the parked conversation of 130 tokens is worth more than the copy at 60, the one of 110 less.
    const std::vector<Copy> near = {{60, Kind::PromptEnd, 100}, {72, Kind::PromptEnd, 10}};
    for (const auto& [budget, tokens, copies, left] : std::vector<std::tuple<size_t, size_t, std::vector<Copy>, size_t>>{
             {310, 110, {near[0], near[1], last}, 1}, {309, 110, {near[0], last}, 1}, {210, 130, {last}, 1}, {210, 110, {near[0], last}, 0}}) {
        const KvKeeper r = run(budget, near, {{tokens, 100}}, 8, 100);
        ok = ok && is(r, copies) && r.parked.size() == left;
    }
    // A parked conversation of 200 tokens: its rings serve the place of its copy, but not the start of its turn at 185. That copy is worth more than the one at 60
    // of the live conversation.
    const KvKeeper w = run(220, {{60, Kind::PromptEnd, 100}}, {{200, 20, 100, false, 185}}, 8, 100);
    ok = ok && is(w, {last}) && w.parked.size() == 1 && w.parked[0].checkpoints.size() == 1;
    // At the end of the prompt the rings serve places from 71 on: the copy made there can stand in for one at the first user turn from there on, or at the end of
    // the system prompt.
    for (const auto& [head_end, turns, first] : std::vector<std::tuple<size_t, std::vector<size_t>, int64_t>>{
             {3, {60, 72, 76}, 72}, {3, {60, 71, 76}, 71}, {3, {60, 70, 76}, 76}, {71, {76}, 71}, {70, {76}, 76}}) {
        std::vector<int32_t> ids(80, 1);
        ids[head_end - 1] = 52;
        for (const size_t at : turns) {
            ids[at] = 50;
            ids[at + 1] = 51;
        }
        Cache c;
        KvKeeper k;
        k.min_gain = 1; k.max_checkpoints = 5;
        k.start_id = 50; k.user_id = 51; k.end_id = 52;
        k.prepare(c, ids, false, nullptr);
        c.target_swa_oldest = 56; c.next = 10;
        k.rows_done(c, 72, 80);
        ok = ok && k.checkpoints.size() == 1 && k.checkpoints[0].turn == first;
    }
    // the newest copy is never the one to go, whatever keep_recent says
    ok = ok && is(run(420, {{20, Kind::PromptEnd, 100}, {40, Kind::PromptEnd, 100}, {75, Kind::PromptEnd, 100}}, {}, 8, 150, 0),
                  {{40, Kind::PromptEnd, 100}, {75, Kind::PromptEnd, 100}, {80, Kind::PromptEnd, 150}});
    return ok && is(run(50, {}, {}, 8, 100, 0), {});
}

// The prompt goes on from the copy at the head of the live conversation, which is copied to host RAM for that: the budget is used to the byte, and its copies go along.
static bool parking_by_hand() {
    auto copy = [](int64_t pos, CheckpointKind kind, size_t bytes) {
        KvCheckpoint c;
        c.pos = pos; c.kind = kind; c.bytes = bytes; c.rings = std::make_shared<int>(0); c.target_oldest = std::max<int64_t>(0, pos - 24);
        return c;
    };
    const std::vector<int32_t> ids(80, 1);
    std::vector<int32_t> prompt(45, 1);             // the rings of the live conversation begin at row 56, too late for this
    prompt.resize(70, 2);
    bool ok = true;
    for (const int what : {0, 1, 2}) {              // everything fits, one byte less, an error of the card
        Cache c;
        KvKeeper k;
        k.min_gain = k.min_loss = 1;
        k.prepare(c, ids, false, nullptr);
        c.cached_prompt = ids; c.kv_valid_end = 80; c.target_swa_oldest = 56; c.next = 200; c.fails = what == 2;
        k.checkpoints = {copy(40, CheckpointKind::Head, 40), copy(80, CheckpointKind::PromptEnd, 50)};
        ParkedConversation other;
        other.ids.assign(90, 3); other.row_bytes = 100; other.target_oldest = 66;
        k.parked.push_back(other);
        k.budget = 40 + 50 + 100 + 200 - (what == 1);
        const std::weak_ptr<void> head = k.checkpoints[0].rings;
        try {
            const KvPrepared r = k.prepare(c, prompt, true, nullptr);
            ok = ok && what < 2 && r.parked == 80 && r.plan.cached == 40 && k.parked.size() == 2 && k.parked[1].checkpoints.size() == (what == 0 ? 2u : 1u) &&
                 k.parked[1].checkpoints[0].pos == 40;
        } catch (const std::runtime_error&) {       // the engine gives up the live conversation. No copy may stay that nobody counts, not even the one it wanted to go on from.
            k.forget_live();
            ok = ok && what == 2 && k.bytes() == 100 && head.expired();
        }
    }
    for (const int at : {0, 1, 2}) {                // Room for the live conversation while the one at this place is fetched: that one stays, although its start was borrowed, too.
        Cache c;
        KvKeeper k;
        k.min_gain = k.min_loss = 1;
        k.prepare(c, ids, false, nullptr);
        c.cached_prompt = ids; c.kv_valid_end = 80; c.next = 200;
        auto parked = [](size_t tokens, int32_t id, bool borrowed) {
            ParkedConversation e;
            e.ids.assign(tokens, id); e.row_bytes = 100; e.target_oldest = static_cast<int64_t>(tokens) - 24; e.borrowed = borrowed;
            return e;
        };
        k.parked = {parked(120, 4, false), parked(110, 6, true)};
        k.parked.insert(k.parked.begin() + at, parked(90, 3, true));
        k.budget = 3 * 100 + 200 - 1;
        std::vector<int32_t> more(90, 3);
        more.push_back(2);
        const KvPrepared r = k.prepare(c, more, true, nullptr);
        ok = ok && r.fetched == 90 && r.parked == 80 && k.parked.size() == 2 && k.parked[0].ids.size() == 120 && k.parked[1].ids.size() == 80;
    }
    {   // An empty prompt has nothing in common with the live conversation, which is parked as usual. (The engine never asks for one.)
        Cache c;
        KvKeeper k;
        k.min_gain = k.min_loss = 1;
        k.prepare(c, ids, false, nullptr);
        c.cached_prompt = ids; c.cached_prompt.resize(85, 2); c.kv_valid_end = 85; c.next = 200;
        const KvPrepared r = k.prepare(c, {}, true, nullptr);
        ok = ok && r.matched == 0 && r.plan.cached == 0 && r.parked == 85 && k.parked.size() == 1 && c.cached_prompt.empty() && k.comes_back();
    }
    return ok;
}

// What the prompts tell about the client: does it come back to the start of a user turn?
static bool learns_from_prompts(const Shape& s, const Policy& p) {
    const std::vector<int32_t> think(20, 4), answer = {5, 5, s.eot_id}, tool(9, 6), message = {s.start_id, s.user_id, 7, 7, s.eot_id};
    auto with = [](std::vector<int32_t> ids, std::initializer_list<const std::vector<int32_t>*> more) {
        for (const auto* m : more) ids.insert(ids.end(), m->begin(), m->end());
        return ids;
    };
    auto ask = [&](Engine& e, const std::vector<int32_t>& prompt, int cancel_at = -1) {
        Request q;
        q.prompt = prompt;
        q.gen = with(think, {&answer});
        q.cancel_at = cancel_at;
        e.run(q);
        return e.keeper.comes_back();
    };
    const auto a = with({s.start_id, 9, 1, 2, s.eot_id, 3, 3, s.eot_id}, {&message}), b = with({s.start_id, 8, s.eot_id, 3}, {&message});
    bool ok = true;
    {
        Engine e(s, p);
        ok = ok && ask(e, a);                                                  // not known yet: better too careful
        ok = ok && ask(e, with(a, {&think, &answer, &tool}));                  // a tool result after the whole reply says nothing
        const auto second = with(a, {&think, &answer, &tool, &think, &answer, &message});
        ok = ok && !ask(e, second);                                            // a new message after everything that was there
        const auto step = with(second, {&think, &answer, &tool});
        ok = ok && !ask(e, step) && !ask(e, step);                             // a tool result, the same prompt again
        ok = ok && !ask(e, b);                                                 // another conversation
        ok = ok && ask(e, with(second, {&answer, &tool, &answer, &message}));  // the first one again, parked meanwhile, without the reasoning of its last turn
        const auto longer = with(b, {&think, &answer, &message});
        ok = ok && !ask(e, longer);                                            // the other one again, with it
        auto edited = longer;
        edited[edited.size() - 2] = 8;
        ok = ok && ask(e, edited) && e.errors == 0;
    }
    {   // The client leaves out the reasoning of the turn before, and that turn had only one step: nothing shows that a longer one would go back to its start.
        Engine e(s, p);
        const auto second = with(a, {&answer, &message});
        ok = ok && ask(e, a) && ask(e, second) && ask(e, with(second, {&answer, &message}));
        // It never sends its reasoning: a tool result without it shows that. The same prompt again does not.
        const auto step = with(second, {&answer, &message, &answer, &tool});
        ok = ok && !ask(e, step) && e.errors == 0;
        Engine f(s, p);
        ok = ok && ask(f, a) && ask(f, a) && f.errors == 0;
    }
    for (const int part : {10, 11}) {                                          // half of the 22 tokens of the reply that the caches hold has to be there
        Engine e(s, p);
        const std::vector<int32_t> some(static_cast<size_t>(part), 4);
        ask(e, a);
        ok = ok && ask(e, with(a, {&some, &message})) == (part == 10) && e.errors == 0;
    }
    {   // a new conversation behind the same long system prompt, and a prompt after one that was not read to its end, say nothing
        Engine e(s, p);
        std::vector<int32_t> head(60, 9), other = message;
        head.front() = s.start_id;
        head.back() = s.eot_id;
        other[2] = 8;
        const auto first = with(head, {&message}), next = with(first, {&think, &answer, &message}), more = with(next, {&think, &answer, &message, &think, &think});
        ok = ok && ask(e, first) && !ask(e, next) && !ask(e, with(head, {&other}));
        ok = ok && !ask(e, more, 100) && !ask(e, more);
        // The first message is shared, and then only the start of the next one, which somebody else sends now: the same conversation has gone back.
        const std::vector<int32_t> result = {s.start_id, 3, 6, 6, 6, 6, s.eot_id};
        ok = ok && !ask(e, with(head, {&message, &result})) && ask(e, with(head, {&message, &message})) && e.errors == 0;
    }
    return ok;
}

// An agent with turns of eight short steps, and three long conversations in host RAM that leave no room to spare (the engine's shape and settings). `drops`: the client leaves out the
// reasoning of the turn before, so that a new message goes back to the start of that turn. The copies near it must not go one after the other while the turn goes on: at most the last two
// turns are read again. Otherwise nobody comes back to that place, and it must not cost one of the three theirs.
static bool agent_turns(bool drops) {
    Shape s;
    s.user_id = 1556;
    Policy p;
    p.a = p.a2 = p.b = p.c = true;
    Engine e(s, p);
    int32_t next = 1000000;                         // every token is another one
    auto add = [&](std::vector<int32_t>& ids, int n) {
        while (n-- > 0) ids.push_back(next++);
    };
    auto talk = [&](int size) {
        std::vector<int32_t> ids = {s.start_id};
        add(ids, 800);
        ids.push_back(s.eot_id);
        add(ids, size);
        return ids;
    };
    auto message = [&](std::vector<int32_t>& ids) {
        ids.insert(ids.end(), {s.start_id, s.user_id});
        add(ids, 300);
    };
    auto ask = [&](std::vector<int32_t>& ids, int reply) {                     // the reply is added to the conversation
        Request q;
        q.prompt = ids;
        add(q.gen, reply);
        ids.insert(ids.end(), q.gen.begin(), q.gen.end());
        return e.run(q).cached;
    };
    if (!drops) {                                   // a short conversation shows what the client does
        std::vector<int32_t> chat = talk(10);
        for (int i = 0; i < 2; ++i) {
            message(chat);
            ask(chat, 20);
        }
    }
    for (const int size : {118000, 112000, 100000}) {
        std::vector<int32_t> other = talk(size);
        ask(other, 50);
    }
    std::vector<int32_t> agent = talk(40000);
    bool ok = true;
    int held = 0, last_start = 0;                   // so many tokens of the next prompt must still be there; the end of the first prompt of the turn before
    auto turn = [&] {
        message(agent);
        const int start = static_cast<int>(agent.size());
        std::vector<int32_t> all = agent;           // with the reasoning
        for (int step = 0; step < 8; ++step) {
            const auto prompt = static_cast<std::ptrdiff_t>(all.size());
            ok = ok && ask(all, 300) >= held;
            held = static_cast<int>(all.size()) - 1;       // the last token of a reply is never in the caches
            add(all, 400);                                 // the result of a tool: the rings reach back over every step
            agent.insert(agent.end(), all.begin() + prompt + (drops ? 240 : 0), all.end());
        }
        if (drops) held = last_start > 0 ? last_start : start;
        last_start = start;
    };
    for (int i = 0; i < 3; ++i) turn();
    const auto there = std::count_if(e.keeper.parked.begin(), e.keeper.parked.end(), [](const ParkedConversation& c) { return c.ids.size() > 100000; });
    return ok && (drops || there == 3) && e.keeper.comes_back() == drops && e.errors == 0;
}

// New conversations with the system prompt of a parked one: it stays, and whoever comes back reads only what is new.
static bool same_system_prompt(const Shape& small, Policy p) {
    auto ask = [](Engine& e, const std::vector<int32_t>& prompt, int reply) {
        Request q;
        q.prompt = prompt;
        q.gen.assign(static_cast<size_t>(reply), 5);
        return e.run(q);
    };
    bool ok = true;
    {   // the engine's shape and settings: a long conversation, a title request, a new one, then both go on
        Shape s;
        s.user_id = 1556;
        Policy all;
        all.a = all.a2 = all.b = all.c = true;
        Engine e(s, all);
        int32_t next = 1000000;
        auto add = [&](std::vector<int32_t>& ids, int n) {
            while (n-- > 0) ids.push_back(next++);
        };
        std::vector<int32_t> head = {s.start_id}, title;
        add(head, 5000);
        head.push_back(s.eot_id);
        const int shared = static_cast<int>(head.size());
        std::vector<int32_t> a = head, b = head;
        add(a, 60000);
        add(b, 20000);
        add(title, 890);
        ask(e, a, 100);
        ask(e, title, 20);
        ok = ok && ask(e, b, 100).cached >= shared && e.keeper.parked.size() == 1 && e.keeper.parked[0].borrowed;
        for (std::vector<int32_t>* ids : {&a, &b, &a}) {
            const int there = static_cast<int>(ids->size()) + 99;              // the last token of a reply is never in the caches
            ids->insert(ids->end(), 100, 5);
            add(*ids, 200);
            ok = ok && ask(e, *ids, 100).cached >= there && e.keeper.parked.size() == 1;     // the one that goes on is not parked any more, only the other one is
            ok = ok && !e.keeper.parked[0].borrowed;       // it was used since then
        }
        ok = ok && e.errors == 0;
    }
    {   // One long conversation waits while another one works with sub-agents, one after the other, behind a system prompt of their own. The host RAM is too small
        // for all of them: a sub-agent that has ended goes, not the one that waits.
        Shape s;
        s.user_id = 1556;
        Policy all;
        all.a = all.a2 = all.b = all.c = true;
        Engine e(s, all);
        int32_t next = 1000000;
        auto add = [&](std::vector<int32_t>& ids, int n) {
            while (n-- > 0) ids.push_back(next++);
        };
        auto start = [&](int system, int size) {
            std::vector<int32_t> ids = {s.start_id};
            add(ids, system);
            ids.push_back(s.eot_id);
            add(ids, size);
            return ids;
        };
        auto goes_on = [&](Engine& e, std::vector<int32_t>& ids, int n) {      // with n new tokens after its reply. Is everything before them still there?
            const int there = static_cast<int>(ids.size()) + 99;
            ids.insert(ids.end(), 100, 5);
            add(ids, n);
            return ask(e, ids, 100).cached >= there;
        };
        std::vector<int32_t> waits = start(9000, 84000), works = start(9000, 45000);
        const std::vector<int32_t> system = start(5000, 0);
        ask(e, waits, 100);
        ask(e, works, 100);
        for (int agent = 0; agent < 4; ++agent) {
            std::vector<int32_t> ids = system;
            add(ids, 17000);
            ok = ok && ask(e, ids, 100).cached >= (agent > 0 ? static_cast<int>(system.size()) : 0);
            for (int step = 0; step < 4; ++step) ok = ok && goes_on(e, ids, 3000);
            ok = ok && goes_on(e, works, 500);
        }
        ok = ok && goes_on(e, waits, 200) && e.errors == 0;
        // Three old sessions, then a long one and a second one with the same system prompt, which borrows the start of the long one. That one has not ended: an old one goes, they are shorter.
        Engine f(s, all);
        for (int i = 0; i < 3; ++i) ask(f, start(800, 49200), 100);
        std::vector<int32_t> first = start(9000, 106000), second(first.begin(), first.begin() + 9002);
        ask(f, first, 100);
        ask(f, start(800, 4200), 100);
        add(second, 9000);
        ok = ok && ask(f, second, 100).cached >= 9002;
        ask(f, start(800, 19200), 100);
        ok = ok && goes_on(f, first, 40) && f.errors == 0;
    }
    p.keep.min_loss = 20;                           // it stays if the new one uses less than half of it and at least this many tokens would be lost
    for (const auto& [shared, size, stays] : std::vector<std::tuple<int, int, bool>>{{10, 29, false}, {10, 30, true}, {30, 60, false}, {30, 62, true}}) {
        Engine e(small, p);
        std::vector<int32_t> a = {small.start_id};
        a.resize(static_cast<size_t>(shared - 1), 1);
        a.push_back(small.eot_id);
        std::vector<int32_t> b = a;
        a.resize(static_cast<size_t>(size), 2);
        b.resize(static_cast<size_t>(size), 3);
        ask(e, a, 1);
        ask(e, {7, 7, 7}, 1);
        ok = ok && ask(e, b, 1).cached == shared && e.keeper.parked.size() == (stays ? 1u : 0u) && e.errors == 0;
    }
    {   // A short one can be used without any of its ring copies. It is marked all the same.
        p.keep.min_loss = 10;
        Engine e(small, p);
        std::vector<int32_t> a(9, 1);
        a.front() = small.start_id;
        a.push_back(small.eot_id);
        std::vector<int32_t> b = a;
        a.resize(22, 2);
        b.resize(22, 3);
        ask(e, a, 1);
        ask(e, {7, 7, 7}, 1);
        ok = ok && e.keeper.parked.size() == 1;
        if (ok) e.keeper.parked[0].checkpoints.clear();
        ok = ok && ask(e, b, 1).cached == 10 && e.keeper.parked.size() == 1 && e.keeper.parked[0].borrowed && e.errors == 0;
    }
    return ok;
}

// Four conversations of 60,000, 20,000, 10,000 and 1,000 tokens in turns, with title requests in between and the engine's settings. They fit into its host RAM, and what they take along to go
// back in them must not push one of them out: whoever comes back reads only what is new.
static bool four_in_turns() {
    Shape s;
    s.user_id = 1556;
    Policy p;
    p.a = p.a2 = p.b = p.c = true;
    Engine e(s, p);
    std::mt19937 rng(20261223);
    int32_t next = 1000000;                         // every token is another one
    auto add = [&](std::vector<int32_t>& ids, int n) {
        while (n-- > 0) ids.push_back(next++);
    };
    std::vector<std::vector<int32_t>> talks(4);
    const int sizes[] = {60000, 20000, 10000, 1100};
    bool ok = true;
    for (int turn = 0; turn < 60; ++turn) {
        const size_t who = turn < 4 ? static_cast<size_t>(turn) : rng() % 4;
        std::vector<int32_t>& ids = talks[who];
        const int held = static_cast<int>(ids.size());
        if (ids.empty()) {
            ids.push_back(s.start_id);
            add(ids, 800);
            ids.push_back(s.eot_id);
            add(ids, sizes[who]);
        }
        ids.insert(ids.end(), {s.start_id, s.user_id});
        add(ids, 100 + static_cast<int>(rng() % 900));
        Request q;
        q.prompt = ids;
        add(q.gen, 20 + static_cast<int>(rng() % 700));
        ok = ok && e.run(q).cached >= held - 1;       // the last token of a reply is never in the caches
        ids.insert(ids.end(), q.gen.begin(), q.gen.end());
        if (rng() % 3 == 0) {
            Request title;
            add(title.prompt, 890);
            add(title.gen, 20);
            e.run(title);
        }
    }
    return ok && e.errors == 0;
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

// copy_through_stage() with a card that works at once, or as late as it may: only when somebody waits for it. Either way every byte has to arrive, which it
// does not if one side uses a half that the other side still needs.
static bool staged_copies() {
    std::mt19937 rng(20261223);
    auto noise = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (uint8_t& b : v) b = static_cast<uint8_t>(rng());
        return v;
    };
    for (int round = 0; round < 20000; ++round) {
        const size_t half = 1 + rng() % 40;
        std::vector<std::vector<uint8_t>> caches(rng() % 7);
        std::vector<uint8_t> bytes;
        for (auto& c : caches) {
            c = noise(rng() % 90);
            bytes.insert(bytes.end(), c.begin(), c.end());
        }
        for (const int mode : {0, 1, 2, 3}) {
            const bool to_card = mode & 1, late = mode & 2;
            std::vector<uint8_t> stage = noise(2 * half), host = to_card ? bytes : noise(bytes.size());
            auto card = caches;
            std::vector<CardRange> ranges;
            for (auto& c : card) {
                if (to_card) c = noise(c.size());
                ranges.push_back({c.data(), c.size()});
            }
            std::vector<std::function<void()>> work;  // what the card has been asked to do
            size_t worked = 0, marks[2] = {};
            auto work_to = [&](size_t n) {
                while (worked < n) work[worked++]();
            };
            copy_through_stage(
                ranges, [&](size_t i) { return host.data() + i * half; }, to_card, stage.data(), half,
                [&](void* at, uint8_t* s, size_t n) {
                    work.push_back([=] { to_card ? std::memcpy(at, s, n) : std::memcpy(s, at, n); });
                    if (!late) work_to(work.size());
                },
                [&](int h) { marks[h] = work.size(); }, [&](int h) { work_to(marks[h]); });
            work_to(work.size());
            if (host != bytes || card != caches) return false;
        }
    }
    return true;
}

// A system with little memory: `left` more blocks can be had, `held` are out.
struct FewBlocks {
    static inline size_t left = 0, held = 0;
    static void* map(size_t bytes) noexcept {
        if (left == 0) return nullptr;
        --left;
        ++held;
        return std::malloc(bytes);
    }
    static void unmap(void* p, size_t) noexcept {
        --held;
        std::free(p);
    }
};

#ifdef MADV_NOHUGEPAGE
// Does Linux keep large pages away from the memory at p ("nh" in the flags of its mapping)?
static bool ordinary_pages(const void* p) {
    std::ifstream maps("/proc/self/smaps");
    const auto at = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
    bool here = false;
    for (std::string line; std::getline(maps, line);) {
        unsigned long long from = 0, to = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx ", &from, &to) == 2) here = from <= at && at < to;
        else if (here && line.rfind("VmFlags:", 0) == 0) return line.find(" nh") != std::string::npos;
    }
    return false;
}

// Not every system can show it: a kernel without large pages refuses the advice, another one may hide the flags. A mapping of the test's own tells.
static bool shows_ordinary_pages() {
    constexpr size_t bytes = 1u << 20;
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    const bool shown = ::madvise(p, bytes, MADV_NOHUGEPAGE) == 0 && ordinary_pages(p);
    ::munmap(p, bytes);
    return shown;
}
#endif

// The pool with random sizes: a block has one owner, a dropped copy leaves its blocks to the next one, and when the system has no memory left in the
// middle of a copy, nothing is lost and spare blocks go back.
static bool block_pool() {
    std::mt19937 rng(20261223);
    int failed_half_way = 0;
    for (int round = 0; round < 2000; ++round) {
        BlockPool<FewBlocks> pool(sizeof(int));
        std::vector<BlockPool<FewBlocks>::Blocks> copies(1 + rng() % 6);
        size_t most = 0;                            // blocks in use at the same time since the last release
        for (int step = 0; step < 60; ++step) {
            BlockPool<FewBlocks>::Blocks& c = copies[rng() % copies.size()];
            pool.give(c);
            size_t used = 0;
            for (const auto& x : copies) used += x.size();
            if (rng() % 10 == 0) {
                pool.release();
                if (pool.total() != used) return false;
                most = used;
            }
            const size_t n = rng() % 9, asks = pool.missing(n);
            FewBlocks::left = rng() % 8 == 0 ? rng() % 4 : 100;
            const bool enough = asks <= FewBlocks::left;
            failed_half_way += !enough && FewBlocks::left > 0;
            if (pool.take(n, c) != enough || c.size() != (enough ? n : 0)) return false;
            if (!enough) {
                if (pool.total() != used || FewBlocks::held != used) return false;
                most = used;
                continue;
            }
            most = std::max(most, used + n);
            if (pool.total() != most || FewBlocks::held != most || pool.missing(most - used - n) != 0 || pool.missing(most - used - n + 1) != 1) return false;
            const int id = static_cast<int>(&c - copies.data());
            for (auto& b : c) std::memcpy(b.get(), &id, sizeof id);
            for (size_t k = 0; k < copies.size(); ++k) {
                for (auto& b : copies[k]) {
                    if (*reinterpret_cast<const int*>(b.get()) != static_cast<int>(k)) return false;
                }
            }
        }
    }
    if (FewBlocks::held != 0 || failed_half_way < 1000) return false;

    KvBlockPool pool(1u << 20);                      // the same with real memory
    KvBlockPool::Blocks c;
    if (!pool.take(3, c) || c.size() != 3) return false;
    for (size_t i = 0; i < 3; ++i) std::memset(c[i].get(), static_cast<int>(i + 1), pool.block);
    for (size_t i = 0; i < 3; ++i)
        if (c[i][0] != i + 1 || c[i][pool.block - 1] != i + 1) return false;
#ifdef MADV_NOHUGEPAGE
    if (shows_ordinary_pages()) {
        for (size_t i = 0; i < 3; ++i)
            if (!ordinary_pages(c[i].get()) || !ordinary_pages(c[i].get() + pool.block - 1)) return false;
    } else {
        std::puts("      (this system does not show which memory may have large pages: not checked)");
    }
#endif
    pool.give(c);
    pool.release();
    if (pool.total() != 0) return false;
    KvBlockPool huge(std::numeric_limits<size_t>::max() / 4);        // more than the system can give
    return !huge.take(2, c) && c.empty() && huge.total() == 0 && huge.missing(1) == 1 && huge.count(1) == 1 && huge.count(0) == 0;
}

int main() {
    Shape small;                                    // the engine's proportions, about a hundred times smaller: the drafter's ring has the least room
    small.window = 16; small.chunk = 8; small.cap = 24;
    small.dwindow = 16; small.block = 2; small.dcap = 20;
    small.max_ctx = 400; small.start_id = 50; small.user_id = 51; small.eot_id = 52;
    small.target_row_bytes = 5; small.draft_row_bytes = 2; small.global_row_bytes = 4; small.block_bytes = 1;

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
        const bool ok = lists_by_hand();
        bad += !ok;
        std::printf("[%s] lists by hand: the same place twice, a new head that does not fit, an exact fit, what goes first\n", ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = parking_by_hand();
        bad += !ok;
        std::printf("[%s] parking by hand: the budget is used to the byte, its copies go along, nothing is left behind after an error of the card\n", ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = learns_from_prompts(small, full);
        bad += !ok;
        std::printf("[%s] the prompts tell whether a client comes back to the start of a turn\n", ok ? "PASS" : "FAIL");
    }
    for (const bool drops : {true, false}) {
        const bool ok = agent_turns(drops);
        bad += !ok;
        std::printf("[%s] long agent turns next to three other conversations, the client %s\n", ok ? "PASS" : "FAIL",
                    drops ? "leaves out old reasoning: only the last turns are read again" : "sends everything back: they keep their place");
    }
    {
        const bool ok = same_system_prompt(small, full);
        bad += !ok;
        std::printf("[%s] new conversations with the system prompt of a parked one: both can go on\n", ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = four_in_turns();
        bad += !ok;
        std::printf("[%s] four conversations in turns, the engine's shape and settings: nobody reads again what the caches held\n", ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = caches_lost(small, full);
        bad += !ok;
        std::printf("[%s] lost caches and rows without a prompt: a parked conversation comes back, nothing of the lost one is used\n", ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = staged_copies();
        bad += !ok;
        std::printf("[%s] copies through two pinned halves: every byte arrives, with a fast card and with one that works as late as it may\n", ok ? "PASS" : "FAIL");
    }
    {
        const bool ok = block_pool();
        bad += !ok;
        std::printf("[%s] blocks of host RAM: one owner each, used again, given back when the host is short\n", ok ? "PASS" : "FAIL");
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
