// Additional host tests compiled with the upstream toy model and all upstream tests.
#include "Test__ServingStepRulesReplay.cpp"

namespace {
using namespace llaminar2::sampling_math;

DeviceGenerationPolicy dynamicPolicy(int depth, int maxDepth)
{
    DeviceGenerationPolicy p;
    p.mode = DeviceGenerationPolicyMode::Dynamic;
    p.minimum_depth = 1;
    p.initial_depth = depth;
    p.maximum_depth = maxDepth;
    p.window_size = 4;
    p.minimum_samples = 2;
    p.cooldown_steps = 0;
    p.promote_consecutive_windows = 1;
    return p;
}

TEST(Track112, CalibratedSessionsPreserveTokensAndPolicies)
{
    for (bool block : {false, true})
        for (unsigned seed = 1; seed <= 20; ++seed)
        {
            std::mt19937 random(seed);
            ToySession session(8, 96, seed);
            auto &s = session.state;
            s.most_body_rows = block ? 8 : 16;
            s.most_drafts = block ? 5 : 4;
            s.block_drafts = block ? 5 : 0;
            session.recurrent = seed % 2;
            session.wrong_drafts = seed % 3 == 0 ? 1000000u : 1u + seed % 4;
            session.choosesDepth(dynamicPolicy(2, s.most_drafts));
            const auto requests = randomRequests(random, 8);
            for (unsigned i = 0; i < 8; ++i) ASSERT_EQ(session.start(i + 1, requests[i], ~0u), i);
            for (int steps = 0; session.run(); ++steps)
            {
                ASSERT_LT(steps, 2000);
                ASSERT_EQ(s.lost_policies, 0u);
                ASSERT_EQ(s.pages.refused, 0u);
            }
            for (unsigned i = 0; i < 8; ++i)
            {
                EXPECT_EQ(session.result(i).output, alone(requests[i], session.recurrent).output);
                EXPECT_EQ(policyOf(s, i)[kDeviceGenerationControlErrorCode], 0);
            }
        }
}

TEST(Track112, AllCounterfactualWindows)
{
    for (unsigned c = 1; c <= 5; ++c)
        for (unsigned d = 1; d <= 5; ++d)
            for (unsigned a = 0; a <= d; ++a)
            {
                ToySession session(1, 10);
                auto &s = session.state;
                s.most_drafts = 5;
                session.choosesDepth(dynamicPolicy(c, 5));
                ASSERT_TRUE(session.start(1, {{1, 2}, 90, {}}, ~0u));
                auto *p = policyOf(s, 0);
                auto *z = p + kDeviceGenerationControlMtp2DraftConfQ0;
                observeHops(s, 0, d, a);
                learnDepth(s, 0, d, a, 1u + std::min(a, c));
                EXPECT_EQ(s.lost_policies, 0u);
                EXPECT_EQ(p[kDeviceGenerationControlErrorCode], 0);
                const bool censored = d < c && a == d;
                EXPECT_EQ(p[kDeviceGenerationControlDepthWindowVerifierRuns], !censored);
                EXPECT_EQ(p[kDeviceGenerationControlDepthWindowAcceptedTokens],
                          censored ? 0u : std::min(a, c));
                EXPECT_EQ(p[kDeviceGenerationControlDepthWindowRollbacks], a < d && a < c);
                EXPECT_EQ(p[kDeviceGenerationControlLastTransactionEmittedTokenCount], a + 1u);
                for (unsigned j = 0; j < 4; ++j)
                {
                    EXPECT_EQ(z[j], j + 1 < d && j + 1 <= a);
                    EXPECT_EQ(z[j + 4], j < a);
                }
            }
}

TEST(Track112, LockedSeatsAndClock)
{
    ToySession session(8, 96);
    auto &s = session.state;
    s.most_body_rows = 16;
    s.most_drafts = 4;
    session.choosesDepth(dynamicPolicy(1, 4));
    for (unsigned i = 0; i < 8; ++i)
    {
        ASSERT_EQ(session.start(i + 1, {{1, 2}, 120, {}}, ~0u), i);
        ASSERT_TRUE(grantAppend(s.pages, i, 2));
        commitAppend(s.pages, i, 2);
        auto &r = s.seats[i];
        r.phase = Phase::Decode;
        r.tokens = 3;
        ASSERT_EQ(policyOf(s, i)[kDeviceGenerationControlTransactionCount], 0);
    }
    EXPECT_EQ(commonDepth(s, 8), 1u);
    s.seats[0].drafts = 0;
    s.seats[0].finds_repeats = 1;
    s.seats[1].forced_until = 4;
    policyOf(s, 2)[kDeviceGenerationControlDepthPolicyMode] = int(DeviceGenerationPolicyMode::Fixed);
    policyOf(s, 3)[kDeviceGenerationControlDepthPolicyMode] = int(DeviceGenerationPolicyMode::Observe);
    // Four dynamic seats, two pinned at 1 and two at 0. Direct comparison
    // includes the actual group-1 merge and both forced zero seats.
    EXPECT_EQ(commonDepth(s, 8), 1u);
    policyOf(s, 4)[kDeviceGenerationControlTransactionCount] = 3;
    Step step{};
    plan(s, step);
    ASSERT_EQ(step.decode_rows, 8u);
    for (unsigned i = 0; i < 8; ++i) EXPECT_EQ(step.drafts[i], i < 2 ? 0u : i < 4 ? 1u : 4u);
    for (unsigned t = 0; t < 10000; ++t)
    {
        const auto n = static_cast<unsigned>(std::sqrt(t / 4u));
        EXPECT_EQ(probeDue(t), t != 0 && t == 4 * n * n);
    }
}

TEST(Track112, BatchedBlockTurns)
{
    ToySession session(12, 128);
    auto &s = session.state;
    s.most_body_rows = 8;
    s.block_drafts = s.most_drafts = 5;
    s.batched_block_drafts = 1;
    session.choosesDepth(dynamicPolicy(5, 5));
    for (unsigned i = 0; i < 12; ++i)
    {
        ASSERT_TRUE(session.start(i + 1, {{1, 2}, 120, {}}, ~0u));
        ASSERT_TRUE(grantAppend(s.pages, i, 2));
        commitAppend(s.pages, i, 2);
        s.seats[i].phase = Phase::Decode;
        s.seats[i].tokens = 3;
        if (i == 0 || i == 1 || i == 3 || i == 7)
            EXPECT_EQ(commonDepth(s, i + 1), i == 0 ? 3u : i == 1 ? 2u : i == 3 ? 1u : 0u);
    }
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 3;
    Window w{};
    plan(s, w.step);
    unsigned draft = 0, verify = 0;
    while (findTurn(s, w))
    {
        if (w.drafting) ++draft;
        else ++verify;
        w.passed += w.requests;
    }
    EXPECT_EQ(draft, 2u);
    EXPECT_EQ(verify, 12u);
}
} // namespace

namespace {
TEST(Track112, IncrementalScoreMatchesDirectTurns)
{
    using namespace llaminar2::sampling_math;
    std::mt19937 random(112);
    for (int mode : {0, 1, 2})
        for (unsigned n = 1; n <= 64; ++n)
        {
            ToySession session(n, n * 10);
            auto &s = session.state;
            s.most_body_rows = mode ? 8 : 16;
            s.most_drafts = mode ? 5 : 4;
            s.block_drafts = mode ? 5 : 0;
            s.batched_block_drafts = mode == 2;
            session.choosesDepth(dynamicPolicy(2, s.most_drafts));
            std::vector<std::vector<unsigned>> yield(n);
            for (unsigned i = 0; i < n; ++i)
            {
                ASSERT_TRUE(session.start(i + 1, {{1, 2}, 120, {}}, ~0u));
                ASSERT_TRUE(grantAppend(s.pages, i, 2));
                commitAppend(s.pages, i, 2);
                auto &r = s.seats[i];
                r.phase = Phase::Decode;
                r.tokens = 3;
                if (i != 0 && random() % 2)
                    policyOf(s, i)[kDeviceGenerationControlDepthPolicyMode] = int(DeviceGenerationPolicyMode::Observe);
                unsigned risk[5]{}, pass[5]{};
                for (unsigned t = 0; t < 12; ++t)
                {
                    const auto d = 1u + random() % s.most_drafts, a = random() % (d + 1);
                    observeHops(s, i, d, a);
                    ++r.rounds;
                    r.accepted += a;
                    r.drafted += d;
                    for (unsigned j = 0; j < d; ++j)
                    {
                        risk[j] += j <= a;
                        pass[j] += j < a;
                    }
                }
                unsigned surv = kUnit;
                yield[i].push_back(surv);
                for (unsigned j = 0; j < s.most_drafts; ++j)
                {
                    const auto den = risk[j] + (mode ? 6u : 5u);
                    surv = (surv * (pass[j] + 4) + den / 2) / den;
                    yield[i].push_back(yield[i].back() + surv);
                }
            }
            unsigned best = 0;
            std::uint64_t bestCost = 1, bestYield = 0;
            for (unsigned k = 0; k <= s.most_drafts; ++k)
            {
                Window w{};
                w.step.decode_rows = n;
                bool allMoving = true;
                std::uint64_t us = 0, reward = 0;
                for (unsigned i = 0; i < n; ++i)
                {
                    allMoving &= moving(s, i);
                    w.step.drafts[i] = moving(s, i) ? k : s.seats[i].drafts;
                    reward += yield[i][w.step.drafts[i]];
                }
                while (findTurn(s, w))
                {
                    if (w.drafting) us += mode ? 1200 + 300*w.requests : 250 + 1608*w.requests;
                    else
                    {
                        const auto rows = w.requests * (w.turn - s.most_drafts + 1);
                        us += mode ? 6000 + 970*rows : 14026 + 3053*rows;
                    }
                    w.passed += w.requests;
                }
                if (!mode && allMoving) us = inlinePrice(n, k, us);
                if (reward * bestCost > bestYield * us)
                {
                    best = k;
                    bestCost = us;
                    bestYield = reward;
                }
            }
            EXPECT_EQ(commonDepth(s, n), best);
        }
}
} // namespace
