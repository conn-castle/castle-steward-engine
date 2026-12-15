"""Behavioral tests for SDK routing and coding assignments."""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from castle_steward_coding.routing import (
    AgentProfiles,
    Assignment,
    Difficulty,
    RoutingPolicy,
    assign_agents,
    reassign_reviewers,
    resolve_manual_team,
    select_coder,
    select_reviewers,
    select_simplifier,
)
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    Candidate,
    QuotaReading,
    QuotaSnapshot,
    fill_agent_shortfall,
    filter_for_skills,
    lowest_ratio,
    resolve_agent,
)


def _available(*excluded: str, no_mcp: tuple[str, ...] = ()) -> dict[str, AvailableAgent]:
    all_agents = ("antigravity", "claude", "codex", "grok", "muse")
    return {
        name: AvailableAgent(agent=name, session_mcp=name not in no_mcp)
        for name in all_agents
        if name not in excluded
    }


def _quota(
    agents: dict[str, tuple[bool, float | None]] | None = None,
    models: dict[str, dict[str, tuple[bool, float | None]]] | None = None,
) -> QuotaSnapshot:
    return QuotaSnapshot(
        by_agent={
            agent: QuotaReading(blocked=blocked, pace_ratio=ratio)
            for agent, (blocked, ratio) in (agents or {}).items()
        },
        by_model={
            agent: {
                model: QuotaReading(blocked=blocked, pace_ratio=ratio)
                for model, (blocked, ratio) in entries.items()
            }
            for agent, entries in (models or {}).items()
        },
    )


def _assert_assignment_invariants(assignment: Assignment, *, expected_reviewers: int) -> None:
    assert len(assignment.reviewers) == expected_reviewers
    families = [r.agent.agent for r in assignment.reviewers]
    assert assignment.coder.agent not in families
    assert len(set(families)) == len(families)
    if assignment.coder.agent == "antigravity":
        assert assignment.coder.reasoning_effort is None
    for reviewer in assignment.reviewers:
        if reviewer.agent.agent == "antigravity":
            assert reviewer.agent.reasoning_effort is None


def test_low_difficulty_coder_default_pace_swap_fallback_and_exhaustion() -> None:
    policy = RoutingPolicy()
    elig = _available()

    # Default sol_high when ratios unknown
    default = assign_agents(difficulty="low", policy=policy, available=elig, quota=_quota())
    assert default.coder_profile == "sol_high"
    assert default.coder == policy.profiles.sol_high
    _assert_assignment_invariants(default, expected_reviewers=2)

    # Pace swap to grok when grok < 0.4 and codex > 1.0
    swapped = assign_agents(
        difficulty="low",
        policy=policy,
        available=elig,
        quota=_quota({"grok": (False, 0.39), "codex": (False, 1.01)}),
    )
    assert swapped.coder_profile == "grok"
    assert [r.profile for r in swapped.reviewers] == ["sol_high", "opus_high"]
    _assert_assignment_invariants(swapped, expected_reviewers=2)

    # Strict inequality boundaries, unknown ratios, and blocked grok do not swap
    non_swap_cases = (
        _quota({"grok": (False, 0.4), "codex": (False, 1.5)}),
        _quota({"grok": (False, 0.2), "codex": (False, 1.0)}),
        _quota({"grok": (False, 0.2), "codex": (False, None)}),
        _quota({"grok": (False, None), "codex": (False, 1.5)}),
        _quota({"grok": (True, 0.1), "codex": (False, 1.5)}),
    )
    for snap in non_swap_cases:
        res = assign_agents(difficulty="low", policy=policy, available=elig, quota=snap)
        assert res.coder_profile == "sol_high"

    # Blocked or unavailable codex falls back to grok regardless of grok pace ratio
    for el, snap in (
        (elig, _quota({"codex": (True, 0.1), "grok": (False, 1.8)})),
        (_available("codex"), _quota({"grok": (False, None)})),
        (_available(no_mcp=("codex",)), _quota()),
    ):
        fb = assign_agents(difficulty="low", policy=policy, available=el, quota=snap)
        assert fb.coder_profile == "grok"
        _assert_assignment_invariants(fb, expected_reviewers=2)

    # Blocked codex & grok falls back to opus_high, then neon_high, before total exhaustion
    opus_fb = assign_agents(
        difficulty="low",
        policy=policy,
        available=elig,
        quota=_quota({"codex": (True, None), "grok": (True, None)}),
    )
    assert opus_fb.coder_profile == "opus_high"
    _assert_assignment_invariants(opus_fb, expected_reviewers=2)
    neon_profile, _ = select_coder(
        difficulty="low",
        policy=policy,
        available=elig,
        quota=_quota({"codex": (True, None), "grok": (True, None), "claude": (True, None)}),
    )
    assert neon_profile == "neon_high"
    with pytest.raises(ValueError, match="No usable coder"):
        assign_agents(
            difficulty="low",
            policy=policy,
            available=elig,
            quota=_quota(
                {
                    "codex": (True, None),
                    "grok": (True, None),
                    "claude": (True, None),
                    "antigravity": (True, None),
                }
            ),
        )


def test_medium_difficulty_primary_fallbacks_and_exhaustion() -> None:
    policy = RoutingPolicy()
    chain = ("sol_high", "opus_high", "hydrogen_xhigh")
    agent_of = {name: getattr(policy.profiles, name).agent for name in chain}

    # Primary
    r0 = assign_agents(difficulty="medium", policy=policy, available=_available(), quota=_quota())
    assert r0.coder_profile == chain[0]
    _assert_assignment_invariants(r0, expected_reviewers=2)

    # First fallback (via blocked)
    r1 = assign_agents(
        difficulty="medium",
        policy=policy,
        available=_available(),
        quota=_quota({agent_of[chain[0]]: (True, None)}),
    )
    assert r1.coder_profile == chain[1]
    _assert_assignment_invariants(r1, expected_reviewers=2)

    # Second fallback (mixing host-unavailable and blocked)
    r2 = assign_agents(
        difficulty="medium",
        policy=policy,
        available=_available(agent_of[chain[0]]),
        quota=_quota({agent_of[chain[1]]: (True, None)}),
    )
    assert r2.coder_profile == chain[2]
    _assert_assignment_invariants(r2, expected_reviewers=2)

    # Pace-aware routing: <= 1.2 keeps sol_high; > 1.2 spills to known <= 1.0 opus/hydrogen,
    # else falls back to sol_high.
    for snap, expected in (
        (_quota({"codex": (False, 1.2), "claude": (False, 0.5)}), "sol_high"),
        (_quota({"codex": (False, 1.21), "claude": (False, 0.8)}), "opus_high"),
        (
            _quota({"codex": (False, 1.21), "claude": (False, 1.2), "antigravity": (False, 0.7)}),
            "hydrogen_xhigh",
        ),
        (_quota({"codex": (False, 1.21)}), "sol_high"),
        (
            _quota({"codex": (False, 1.21), "claude": (False, 1.2), "antigravity": (False, 1.3)}),
            "sol_high",
        ),
    ):
        res = assign_agents(difficulty="medium", policy=policy, available=_available(), quota=snap)
        assert res.coder_profile == expected
        _assert_assignment_invariants(res, expected_reviewers=2)

    # Total exhaustion fails loudly
    with pytest.raises(ValueError, match="No usable coder"):
        assign_agents(
            difficulty="medium",
            policy=policy,
            available=_available(agent_of[chain[0]]),
            quota=_quota({agent_of[chain[1]]: (True, None), agent_of[chain[2]]: (True, None)}),
        )


def test_high_difficulty_fable_gate_fallbacks_and_model_pool_granularity() -> None:
    policy = RoutingPolicy()
    elig = _available()

    # fable_high chosen when pace < 0.5
    res = assign_agents(
        difficulty="high",
        policy=policy,
        available=elig,
        quota=_quota(models={"claude": {"fable": (False, 0.49)}}),
    )
    assert res.coder_profile == "fable_high"
    assert res.coder == policy.profiles.fable_high
    _assert_assignment_invariants(res, expected_reviewers=3)

    # fable_high skipped at >= 0.5, unknown, or blocked -> neon_xhigh
    for snap in (
        _quota({"claude": (False, 0.5)}),
        _quota({"claude": (False, 0.9)}),
        _quota(),
        _quota(models={"claude": {"fable": (True, 0.1)}}),
    ):
        res = assign_agents(difficulty="high", policy=policy, available=elig, quota=snap)
        assert res.coder_profile == "neon_xhigh"
        assert res.coder == policy.profiles.neon_xhigh
        _assert_assignment_invariants(res, expected_reviewers=3)

    # Model-level fable block + antigravity block still allows opus_xhigh
    opus_res = assign_agents(
        difficulty="high",
        policy=policy,
        available=elig,
        quota=_quota(
            {"antigravity": (True, None)},
            models={"claude": {"fable": (True, 0.1), "opus": (False, 0.8)}},
        ),
    )
    assert opus_res.coder_profile == "opus_xhigh"
    _assert_assignment_invariants(opus_res, expected_reviewers=3)

    # Final fallback to sol_xhigh when claude & antigravity are out
    sol_res = assign_agents(
        difficulty="high",
        policy=policy,
        available=_available("antigravity"),
        quota=_quota({"claude": (True, None)}),
    )
    assert sol_res.coder_profile == "sol_xhigh"
    # Only grok & muse remain as cross-family reviewers -> degrades cleanly to 2
    assert {r.profile for r in sol_res.reviewers} == {"grok", "muse"}
    _assert_assignment_invariants(sol_res, expected_reviewers=2)

    # Total exhaustion fails loudly
    with pytest.raises(ValueError, match="No usable coder"):
        assign_agents(
            difficulty="high",
            policy=policy,
            available=_available("antigravity", "claude", "codex"),
            quota=_quota(),
        )


@pytest.mark.parametrize(
    ("first_ratio", "second_ratio", "winner"),
    [(1.0, None, 0), (None, 0.5, 1), (1.5, None, 1), (1.5, 2.0, 0)],
)
def test_lowest_ratio_pace_tiers(
    first_ratio: float | None, second_ratio: float | None, winner: int
) -> None:
    pair = [("first", AgentSpec(agent="grok")), ("second", AgentSpec(agent="muse"))]
    quota = _quota({"grok": (False, first_ratio), "muse": (False, second_ratio)})
    assert lowest_ratio(pair, available=_available(), quota=quota) == pair[winner]


def test_agent_shortfall_adds_distinct_usable_families_in_pace_order() -> None:
    chosen = [("primary", AgentSpec(agent="codex"))]
    used_agents = {"claude"}
    added = fill_agent_shortfall(
        target=4,
        chosen=chosen,
        used_agents=used_agents,
        pool=[
            ("excluded", AgentSpec(agent="claude")),
            ("same_family", AgentSpec(agent="codex", model="alternate")),
            ("blocked", AgentSpec(agent="antigravity")),
            ("unavailable", AgentSpec(agent="missing")),
            ("slow", AgentSpec(agent="grok", model="slow")),
            ("fast", AgentSpec(agent="grok", model="fast")),
            ("unknown", AgentSpec(agent="muse")),
        ],
        available=_available(),
        quota=_quota(
            {"claude": (False, 0.0), "codex": (False, 0.0), "antigravity": (True, 0.0)},
            {"grok": {"slow": (False, 0.8), "fast": (False, 0.2)}},
        ),
    )
    assert added == ["fast", "unknown"]
    assert [name for name, _ in chosen] == ["primary", "fast", "unknown"]
    assert used_agents == {"codex", "claude", "grok", "muse"}


def test_reviewer_selection_pace_tiers_and_seeded_ties() -> None:
    policy = RoutingPolicy()
    elig = _available()
    # Low/medium reviewer selection picks lowest ratio from each pool for each coder family
    q = _quota(
        {
            "codex": (False, 0.2),
            "claude": (False, 0.7),
            "antigravity": (False, 0.4),
            "grok": (False, 0.8),
            "muse": (False, 0.3),
        }
    )
    for coder, expected_top in (
        (policy.profiles.sol_high, "neon_high"),  # antigravity 0.4 < claude 0.7
        (policy.profiles.opus_high, "sol_high"),  # codex 0.2 < antigravity 0.4
        (policy.profiles.neon_high, "sol_high"),  # codex 0.2 < claude 0.7
    ):
        revs = select_reviewers(
            difficulty="medium", coder=coder, policy=policy, available=elig, quota=q
        )
        assert [r.profile for r in revs] == [expected_top, "muse"]

    # High difficulty picks BOTH non-coder top-tier families + lowest of {grok, muse}
    high_revs = select_reviewers(
        difficulty="high", coder=policy.profiles.fable_high, policy=policy, available=elig, quota=q
    )
    assert [r.profile for r in high_revs] == ["sol_high", "neon_high", "muse"]

    # Exact ties and all-unknown break randomly via injectable rng (reproducible per seed)
    for tie_q in (_quota({"grok": (False, 0.5), "muse": (False, 0.5)}), _quota()):
        picks_a = [
            select_reviewers(
                difficulty="high",
                coder=policy.profiles.fable_high,
                policy=policy,
                available=elig,
                quota=tie_q,
                rng=random.Random(seed),
            )[2].profile
            for seed in range(20)
        ]
        picks_b = [
            select_reviewers(
                difficulty="high",
                coder=policy.profiles.fable_high,
                policy=policy,
                available=elig,
                quota=tie_q,
                rng=random.Random(seed),
            )[2].profile
            for seed in range(20)
        ]
        assert picks_a == picks_b
        assert set(picks_a) == {"grok", "muse"}


def test_reviewer_shortfall_substitution_degradation_and_minimum_guarantee() -> None:
    policy = RoutingPolicy()
    elig = _available()

    # Medium with both grok & muse blocked -> shortfall picks the other top-tier reviewer
    med_revs = select_reviewers(
        difficulty="medium",
        coder=policy.profiles.sol_high,
        policy=policy,
        available=elig,
        quota=_quota({"grok": (True, None), "muse": (True, None)}),
    )
    assert {r.profile for r in med_revs} == {"opus_high", "neon_high"}

    # Over-budget secondary defers to shortfall; on-budget (<= 1.0) still wins primary slot
    for claude_r, grok_q, muse_r, expected in (
        (0.9, (False, 2.0), 6.9, ["neon_high", "opus_high"]),  # on-budget top beats over-budget sec
        (1.4, (True, None), 2.5, ["neon_high", "opus_high"]),  # less-over-budget top wins shortfall
        (0.5, (True, None), 1.0, ["neon_high", "muse"]),  # 1.0 boundary stays in primary slot
    ):
        revs = select_reviewers(
            difficulty="medium",
            coder=policy.profiles.sol_high,
            policy=policy,
            available=elig,
            quota=_quota(
                {
                    "antigravity": (False, 0.4),
                    "claude": (False, claude_r),
                    "grok": grok_q,
                    "muse": (False, muse_r),
                }
            ),
        )
        assert [r.profile for r in revs] == expected

    # High with one top-tier blocked -> shortfall picks BOTH grok and muse (still 3 reviewers)
    high_sub = select_reviewers(
        difficulty="high",
        coder=policy.profiles.fable_high,
        policy=policy,
        available=elig,
        quota=_quota({"codex": (True, None)}),
    )
    assert {r.profile for r in high_sub} == {"neon_high", "grok", "muse"}

    # High with both grok & muse blocked -> cleanly degrades to 2 cross-family top-tier reviewers
    high_deg = select_reviewers(
        difficulty="high",
        coder=policy.profiles.neon_xhigh,
        policy=policy,
        available=elig,
        quota=_quota({"grok": (True, None), "muse": (True, None)}),
    )
    assert [r.profile for r in high_deg] == ["sol_high", "opus_high"]

    # Grok coder with codex blocked -> opus_high + lowest of {neon_high, muse}
    grok_sub = select_reviewers(
        difficulty="low",
        coder=policy.profiles.grok,
        policy=policy,
        available=elig,
        quota=_quota({"codex": (True, None), "antigravity": (False, 0.2), "muse": (False, 0.9)}),
    )
    assert [r.profile for r in grok_sub] == ["opus_high", "neon_high"]

    # Fewer than 2 distinct cross-family reviewers fails loudly
    for diff in ("low", "medium", "high"):
        d: Difficulty = diff
        with pytest.raises(ValueError, match="at least 2"):
            select_reviewers(
                difficulty=d,
                coder=policy.profiles.sol_high,
                policy=policy,
                available=_available("antigravity", "grok", "muse"),
                quota=_quota(),
            )

    # Custom grok profile agent family triggers grok-coder primary reviewer selection
    custom_policy = RoutingPolicy(
        profiles=AgentProfiles(grok=AgentSpec(agent="xai", model="grok-custom"))
    )
    custom_elig = {**_available(), "xai": AvailableAgent(agent="xai", session_mcp=True)}
    custom_revs = select_reviewers(
        difficulty="low",
        coder=custom_policy.profiles.grok,
        policy=custom_policy,
        available=custom_elig,
        quota=_quota(),
    )
    assert [r.profile for r in custom_revs] == ["sol_high", "opus_high"]

    # Strict validation on RoutingPolicy and AgentProfiles
    for bad in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            RoutingPolicy(low_grok_max_ratio=bad)
        with pytest.raises(ValidationError):
            RoutingPolicy(medium_codex_max_ratio=bad)
    with pytest.raises(ValidationError):
        AgentProfiles.model_validate({"unknown_profile": AgentSpec(agent="codex")})


def test_assignment_candidates_and_skill_filter_with_unfiltered_available() -> None:
    policy = RoutingPolicy()
    available = {
        k: v.model_copy(update={"session_skills": k != "muse"})
        for k, v in _available("antigravity", no_mcp=("grok",)).items()
    }
    quota = QuotaSnapshot(
        by_model={"claude": {"fable": QuotaReading(status="ok", blocked=True, pace_ratio=0.9)}}
    )
    res = assign_agents(
        difficulty="low", policy=policy, available=available, quota=quota, require_coder_skills=True
    )
    by_p = {c.profile: c for c in res.candidates}
    assert by_p["neon_high"] == Candidate(profile="neon_high", available=None, quota=QuotaReading())
    assert by_p["fable_high"].quota == QuotaReading(status="ok", blocked=True, pace_ratio=0.9)

    with pytest.raises(ValueError, match=r"session_mcp=True and session_skills=True \(found 0\)"):
        filter_for_skills("coder", {"grok": available["grok"]}, required=True)
    only_muse = {
        "muse": AvailableAgent(agent="muse", session_mcp=True, session_skills=True),
        "codex": AvailableAgent(agent="codex", session_mcp=False, session_skills=True),
    }
    with pytest.raises(ValueError, match=r"^No usable coder") as exc:
        assign_agents(
            difficulty="low",
            policy=policy,
            available=only_muse,
            quota=QuotaSnapshot(),
            require_coder_skills=True,
        )
    # reassign_reviewers keeps original candidates snapshot and returns structured replacements.
    reassigned = reassign_reviewers(
        res,
        policy=policy,
        available=_available(),
        quota=_quota({"claude": (True, None)}),
    )
    assert reassigned.assignment.candidates == res.candidates
    assert reassigned.replaced

    assert "allowed_skills" not in str(exc.value)
    with pytest.raises(ValueError, match="al upgrade"):
        resolve_agent(
            AgentSpec(agent="codex"),
            {"codex": AvailableAgent(agent="codex", session_mcp=False)},
        )


def test_simplifier_selection_cross_family_and_usage_rate() -> None:
    policy = RoutingPolicy()
    p = policy.profiles
    elig = _available()

    # Claude coder -> carbon_high (falls back to fable_high if antigravity unusable)
    assert select_simplifier(coder=p.opus_high, policy=policy, available=elig, quota=_quota()) == (
        "carbon_high",
        p.carbon_high,
    )
    assert select_simplifier(
        coder=p.fable_high,
        policy=policy,
        available=elig,
        quota=_quota({"antigravity": (True, None)}),
    ) == ("fable_high", p.fable_high)

    # Gemini (antigravity) coder -> fable_high (falls back to carbon_high if claude unusable)
    assert select_simplifier(coder=p.neon_high, policy=policy, available=elig, quota=_quota()) == (
        "fable_high",
        p.fable_high,
    )
    assert select_simplifier(
        coder=p.hydrogen_xhigh,
        policy=policy,
        available=elig,
        quota=_quota({"claude": (True, None)}),
    ) == ("carbon_high", p.carbon_high)

    # Neither Claude nor Gemini coder -> whichever of fable_high / carbon_high has lower usage rate
    assert select_simplifier(
        coder=p.sol_high,
        policy=policy,
        available=elig,
        quota=_quota({"claude": (False, 0.3), "antigravity": (False, 0.8)}),
    ) == ("fable_high", p.fable_high)
    assert select_simplifier(
        coder=p.grok,
        policy=policy,
        available=elig,
        quota=_quota({"claude": (False, 0.7), "antigravity": (False, 0.2)}),
    ) == ("carbon_high", p.carbon_high)

    # Both unavailable/blocked -> None (simplify_pass skipped cleanly)
    assert (
        select_simplifier(
            coder=p.sol_xhigh,
            policy=policy,
            available=_available("antigravity"),
            quota=_quota({"claude": (True, None)}),
        )
        is None
    )


def test_resolve_manual_team_validation_and_exact_preservation() -> None:
    elig = {
        name: AvailableAgent(
            agent=name,
            default_model="default-m",
            default_reasoning_effort="medium" if name != "antigravity" else None,
            model_supported=True,
            reasoning_effort_supported=name != "antigravity",
            session_mcp=True,
            session_skills=name != "muse",
        )
        for name in ("antigravity", "claude", "codex", "grok", "muse")
    }
    orch = AgentSpec(agent="antigravity", model="gemini-4-neon-high")
    coder = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="high")
    revs = (
        AgentSpec(agent="claude", model="opus", reasoning_effort="high"),
        AgentSpec(agent="grok", model="grok-4.7", reasoning_effort="xhigh"),
    )
    simp = AgentSpec(agent="antigravity", model="gemini-4-carbon-high")
    muse = AgentSpec(agent="muse", model="muse-wonder-1.0", reasoning_effort="high")
    bad_ag = AgentSpec(agent="antigravity", model="m", reasoning_effort="high")

    # Exact preservation with and without simplifier, plus model-level quota unblocking.
    for chosen_simp in (simp, None):
        got_orch, assignment = resolve_manual_team(
            orchestrator=orch,
            coder=coder,
            reviewers=revs,
            simplifier=chosen_simp,
            available=elig,
            quota=_quota({"claude": (True, None)}, models={"claude": {"opus": (False, 0.5)}}),
            orchestrator_skills=("s0",),
            coder_skills=("s1",),
            reviewer_skills=(),
        )
        assert got_orch == orch and assignment.candidates == ()
        assert assignment.coder == coder and assignment.coder_profile == "codex"
        assert assignment.simplifier == chosen_simp
        assert assignment.simplifier_profile == ("antigravity" if chosen_simp else None)
        assert [(r.profile, r.agent) for r in assignment.reviewers] == [
            ("claude", revs[0]),
            ("grok", revs[1]),
        ]

    # Unknown reasoning capability with no default passes explicit or None through unchanged.
    minimal = {n: AvailableAgent(agent=n, session_mcp=True) for n in ("p1", "p2", "p3")}
    _, min_assign = resolve_manual_team(
        orchestrator=AgentSpec(agent="p1", model="m1"),
        coder=AgentSpec(agent="p1", model="m1"),
        reviewers=(
            AgentSpec(agent="p2", model="m2"),
            AgentSpec(agent="p3", model="m3", reasoning_effort="high"),
        ),
        simplifier=None,
        available=minimal,
        quota=_quota(),
    )
    assert [r.agent.reasoning_effort for r in min_assign.reviewers] == [None, "high"]

    no_mcp = {k: v.model_copy(update={"session_mcp": False}) for k, v in elig.items()}
    no_model = {**elig, "codex": elig["codex"].model_copy(update={"model_supported": False})}
    base_kw: dict[str, object] = {
        "orchestrator": orch,
        "coder": coder,
        "reviewers": revs,
        "simplifier": simp,
        "available": elig,
        "quota": _quota(),
    }
    for overrides, pattern in (
        (
            {"available": {k: v for k, v in elig.items() if k != "grok"}},
            r"reviewers\[1\].*unavailable",
        ),
        ({"available": no_mcp}, r"al upgrade"),
        ({"available": no_model}, r"coder:.*does not support model"),
        ({"coder": AgentSpec(agent="codex", reasoning_effort="high")}, r"coder:.*explicit model"),
        ({"orchestrator": bad_ag}, r"orchestrator:.*does not support reasoning_effort"),
        (
            {"coder": AgentSpec(agent="codex", model="gpt-6.2-sol")},
            r"coder:.*supports reasoning_effort",
        ),
        (
            {"reviewers": (revs[0], muse), "reviewer_skills": ("s1",)},
            r"reviewers\[1\]:.*session_skills=False",
        ),
        (
            {"simplifier": muse, "coder_skills": ()},
            r"simplifier:.*role 'coder'.*session_skills=False",
        ),
        (
            {"quota": _quota({"codex": (True, None)})},
            r"coder: agent 'codex/gpt-6.2-sol' is quota-blocked",
        ),
        (
            {"quota": _quota(models={"claude": {"opus": (True, None)}})},
            r"reviewers\[0\]:.*quota-blocked",
        ),
        (
            {"orchestrator": bad_ag, "quota": _quota({"grok": (True, None)})},
            r"orchestrator:.*reviewers\[1\]:.*quota-blocked",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            resolve_manual_team(**{**base_kw, **overrides})  # type: ignore[arg-type]
