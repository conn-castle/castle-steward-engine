"""Behavioral tests for SDK routing and coding assignments."""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from castle_steward_coding import ShipInput, ShipState
from castle_steward_coding.routing import (
    AgentProfiles,
    Assignment,
    Difficulty,
    RoutingPolicy,
    assign_agents,
    reassign_reviewers,
    require_manual_agent,
    select_coder,
    select_gatekeeper,
    select_orchestrator,
    select_post_merge_triage,
    select_reviewers,
    select_simplifier,
)
from castle_steward_engine.sdk.providers import (
    AgentPricing,
    AgentSpec,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
)
from castle_steward_engine.sdk.routing import (
    Candidate,
    fill_agent_shortfall,
    filter_for_skills,
    lowest_ratio,
    resolve_agent,
)
from tests.conftest import priced_agent


def _available(*excluded: str, no_mcp: tuple[str, ...] = ()) -> dict[str, AvailableAgent]:
    all_agents = ("antigravity", "claude", "codex", "muse")
    return {
        name: priced_agent(agent=name, session_mcp=name not in no_mcp)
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


@pytest.mark.parametrize("difficulty", ["low", "medium"])
def test_standard_coder_limits_and_fallbacks(difficulty: Difficulty) -> None:
    policy = RoutingPolicy()
    for codex, claude, neon, expected in (
        (None, 0.3, 0.2, "astra_medium"),
        (1.2, 0.3, 0.2, "astra_medium"),
        (1.21, 1.0, 0.2, "opus_high"),
        (1.21, None, 1.0, "neon_high"),
        (1.21, 1.01, 1.0, "neon_high"),
        (1.21, 1.01, 1.3, "opus_high"),
        (1.21, 1.3, 1.01, "neon_high"),
        (1.21, None, 1.3, "opus_high"),
    ):
        quota = _quota(
            {"codex": (False, codex), "claude": (False, claude), "antigravity": (False, neon)}
        )
        assert select_coder(
            difficulty=difficulty, policy=policy, available=_available(), quota=quota
        ) == policy.profiles.entry(expected)


def test_high_difficulty_coder_limits_and_fallbacks() -> None:
    policy = RoutingPolicy()
    for opus, astra, neon, expected in (
        (1.0, 0.3, 0.2, "opus_xhigh"),
        (1.01, 1.2, 0.2, "astra_high"),
        (1.01, 1.21, 1.0, "neon_high"),
        (1.01, 1.21, 1.2, "opus_xhigh"),
        (1.3, 1.21, 1.1, "neon_high"),
        (None, 0.3, 1.0, "astra_high"),
        (None, 1.21, None, "astra_high"),
    ):
        quota = _quota(
            {"claude": (False, opus), "codex": (False, astra), "antigravity": (False, neon)}
        )
        assert select_coder(
            difficulty="high", policy=policy, available=_available(), quota=quota
        ) == policy.profiles.entry(expected)


@pytest.mark.parametrize("difficulty", ["low", "medium", "high"])
def test_coder_fallback_skips_unusable_agents(difficulty: Difficulty) -> None:
    policy = RoutingPolicy()
    available = _available(no_mcp=("codex",))
    for pace in (1.4, None):
        quota = _quota({"claude": (True, 1.1), "antigravity": (False, pace)})
        assert select_coder(
            difficulty=difficulty, policy=policy, available=available, quota=quota
        ) == policy.profiles.entry("neon_high")
    with pytest.raises(ValueError, match="No usable coder"):
        select_coder(
            difficulty=difficulty,
            policy=policy,
            available=_available("codex", "antigravity"),
            quota=_quota({"claude": (True, None)}),
        )


def test_high_difficulty_model_blocks_preserve_available_reviewers() -> None:
    for quota, coder, reviewers in (
        (
            _quota(models={"claude": {"opus": (True, 0.1)}}, agents={"antigravity": (False, 0.8)}),
            "neon_high",
            ["astra_medium", "muse"],
        ),
        (
            _quota({"claude": (True, None), "codex": (False, 0.8), "antigravity": (False, 0.5)}),
            "astra_high",
            ["neon_high", "muse"],
        ),
    ):
        res = assign_agents(
            difficulty="high", policy=RoutingPolicy(), available=_available(), quota=quota
        )
        assert res.coder_profile == coder
        assert [r.profile for r in res.reviewers] == reviewers
        _assert_assignment_invariants(res, expected_reviewers=len(reviewers))


@pytest.mark.parametrize(
    ("first_ratio", "second_ratio", "winner"),
    [(1.0, None, 0), (None, 0.5, 1), (1.5, None, 1), (1.5, 2.0, 0)],
)
def test_lowest_ratio_pace_tiers(
    first_ratio: float | None, second_ratio: float | None, winner: int
) -> None:
    pair = [("first", AgentSpec(agent="claude")), ("second", AgentSpec(agent="muse"))]
    quota = _quota({"claude": (False, first_ratio), "muse": (False, second_ratio)})
    assert lowest_ratio(pair, available=_available(), quota=quota) == pair[winner]


def test_lowest_ratio_ranks_unverifiable_credential_store_last() -> None:
    pair = [("unverified", AgentSpec(agent="claude")), ("verified", AgentSpec(agent="muse"))]
    unverified = QuotaReading(status="unsupported", reason="credential_store_unavailable")
    cases = [(QuotaReading(status="ok", pace_ratio=1.5), 1), (QuotaReading(blocked=True), 0)]
    for other, winner in cases:
        quota = QuotaSnapshot(by_agent={"claude": unverified, "muse": other})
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
            ("slow", AgentSpec(agent="external", model="slow")),
            ("fast", AgentSpec(agent="external", model="fast")),
            ("unknown", AgentSpec(agent="muse")),
        ],
        available={**_available(), "external": priced_agent(agent="external")},
        quota=_quota(
            {"claude": (False, 0.0), "codex": (False, 0.0), "antigravity": (True, 0.0)},
            {"external": {"slow": (False, 0.8), "fast": (False, 0.2)}},
        ),
    )
    assert added == ["fast", "unknown"]
    assert [name for name, _ in chosen] == ["primary", "fast", "unknown"]
    assert used_agents == {"codex", "claude", "external", "muse"}


@pytest.mark.parametrize("difficulty", ["low", "medium", "high"])
def test_reviewer_selection_by_difficulty_and_coder_family(difficulty: Difficulty) -> None:
    policy = RoutingPolicy()
    quota = _quota(
        {
            "codex": (False, 0.2),
            "claude": (False, 0.7),
            "antigravity": (False, 0.4),
            "muse": (False, 0.3),
        }
    )
    for coder, expected_top, expected_high in (
        (policy.profiles.astra_medium, "neon_high", ["opus_high", "neon_high"]),
        (policy.profiles.opus_high, "astra_medium", ["astra_medium", "neon_high"]),
        (policy.profiles.neon_high, "astra_medium", ["astra_medium", "opus_high"]),
    ):
        reviewers = select_reviewers(
            difficulty=difficulty, coder=coder, policy=policy, available=_available(), quota=quota
        )
        assert [r.profile for r in reviewers] == [
            *(expected_high if difficulty == "high" else [expected_top]),
            "muse",
        ]


@pytest.mark.parametrize("ratio", [0.5, None])
def test_reviewer_top_tier_ties_use_seeded_randomness(ratio: float | None) -> None:
    policy = RoutingPolicy()
    quota = _quota({"claude": (False, ratio), "antigravity": (False, ratio)})

    def picks() -> list[str]:
        return [
            select_reviewers(
                difficulty="medium",
                coder=policy.profiles.astra_medium,
                policy=policy,
                available=_available(),
                quota=quota,
                rng=random.Random(seed),
            )[0].profile
            for seed in range(20)
        ]

    expected = picks()
    assert expected == picks()
    assert set(expected) == {"opus_high", "neon_high"}


def test_reviewer_shortfall_substitution_degradation_and_minimum_guarantee() -> None:
    policy = RoutingPolicy()
    available = _available()

    # Over-budget Muse competes with the remaining top-tier reviewer in shortfall.
    for claude_ratio, muse_quota, expected in (
        (0.9, (True, None), "opus_high"),
        (0.9, (False, 6.9), "opus_high"),
        (1.4, (False, 2.5), "opus_high"),
        (2.5, (False, 1.4), "muse"),
        (0.5, (False, 1.0), "muse"),
    ):
        reviewers = select_reviewers(
            difficulty="medium",
            coder=policy.profiles.astra_medium,
            policy=policy,
            available=available,
            quota=_quota(
                {
                    "antigravity": (False, 0.4),
                    "claude": (False, claude_ratio),
                    "muse": muse_quota,
                }
            ),
        )
        assert [r.profile for r in reviewers] == ["neon_high", expected]

    for blocked, expected_reviewers in (
        ("codex", ["neon_high", "muse"]),
        ("muse", ["astra_medium", "neon_high"]),
    ):
        reviewers = select_reviewers(
            difficulty="high",
            coder=policy.profiles.fable_high,
            policy=policy,
            available=available,
            quota=_quota({blocked: (True, None)}),
        )
        assert [r.profile for r in reviewers] == expected_reviewers

    for difficulty in ("low", "medium", "high"):
        d: Difficulty = difficulty
        with pytest.raises(ValueError, match="at least 2"):
            select_reviewers(
                difficulty=d,
                coder=policy.profiles.astra_medium,
                policy=policy,
                available=_available("antigravity", "muse"),
                quota=_quota(),
            )


def test_routing_policy_validation() -> None:
    for gate in ("high_fable_max_ratio", "high_opus_max_ratio"):
        saved = RoutingPolicy.model_validate(
            {
                gate: 0.4,
                "medium_codex_max_ratio": 1.2,
                "profiles": {
                    "hydrogen_xhigh": {"agent": "antigravity", "model": "gemini-4-hydrogen-xhigh"},
                    "neon_xhigh": {"agent": "antigravity", "model": "gemini-4-neon-xhigh"},
                },
            },
            context={"stored": True},
        )
        assert saved.model_dump() == RoutingPolicy().model_dump()
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate({"unknown_gate": 1.0})
    with pytest.raises(ValidationError):
        AgentProfiles.model_validate({"unknown_profile": AgentSpec(agent="codex")})
    with pytest.raises(KeyError):
        AgentProfiles().entry("unknown_profile")


def test_retired_profile_only_loads_from_saved_jobs() -> None:
    config = {"routing": {"profiles": {"neon_xhigh": {"agent": "antigravity"}}}}
    request = {"checkout": "/repo", "difficulty": "high", "config": config}
    with pytest.raises(ValidationError, match="neon_xhigh"):
        ShipInput.model_validate(request)
    setup = {"config": config, "orchestrator": {"agent": "claude"}}
    saved = ShipState.model_validate({"input": request, "setup": setup})
    assert saved.require_setup().config.routing == RoutingPolicy()


def test_automatic_assignment_skips_unpriced_models() -> None:
    available = _available()
    available["claude"] = priced_agent(
        agent="claude",
        pricing=AgentPricing(kind="estimated_api_equivalent", models=("fable", "opus")),
    )
    policy = RoutingPolicy(
        profiles=AgentProfiles(opus_xhigh=AgentSpec(agent="claude", model="unpriced"))
    )
    team = assign_agents(
        difficulty="high",
        policy=policy,
        available=available,
        quota=_quota({"claude": (False, 0.2), "codex": (False, 0.3)}),
    )
    assert team.coder_profile == "astra_high"
    assert "neon_high" in {r.profile for r in team.reviewers}

    available["muse"] = priced_agent(agent="muse", pricing=None)
    updated = reassign_reviewers(team, policy=policy, available=available, quota=_quota())
    assert updated.dropped_profiles == ("muse",)
    assert len(updated.assignment.reviewers) == 2

    # The only spare family lacks pricing, so losing a reviewer breaks the minimum.
    low = assign_agents(difficulty="low", policy=policy, available=available, quota=_quota())
    with pytest.raises(ValueError, match="at least 2 distinct cross-family reviewers"):
        reassign_reviewers(
            low, policy=policy, available=available, quota=_quota({"claude": (True, None)})
        )


def test_assignment_candidates_and_skill_filter_with_unfiltered_available() -> None:
    policy = RoutingPolicy()
    available = {
        k: v.model_copy(update={"session_skills": k != "muse"})
        for k, v in _available("antigravity").items()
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
        filter_for_skills("coder", {"muse": available["muse"]}, required=True)
    only_muse = {
        "muse": priced_agent(agent="muse", session_skills=True),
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
    # reassign_reviewers keeps original candidates snapshot and replaces blocked/unavailable slots.
    reassigned = reassign_reviewers(
        res,
        policy=policy,
        available=_available(),
        quota=_quota({"claude": (True, None)}),
    )
    assert reassigned.assignment.candidates == res.candidates
    assert reassigned.replaced
    unavail = reassign_reviewers(
        reassigned.assignment,
        policy=policy,
        available=_available("muse"),
        quota=_quota(),
        completed_profiles=("neon_high",),
    )
    assert [r.profile for r in unavail.assignment.reviewers] == ["neon_high", "opus_high"]

    assert "allowed_skills" not in str(exc.value)
    with pytest.raises(ValueError, match="lacks session_mcp support"):
        resolve_agent(
            AgentSpec(agent="codex"),
            {"codex": AvailableAgent(agent="codex", session_mcp=False)},
        )


def test_simplifier_selection_cross_family_and_usage_rate() -> None:
    policy = RoutingPolicy()
    p = policy.profiles
    elig = _available()

    # Claude coder -> astra_high (falls back to fable_high if codex unusable)
    assert select_simplifier(coder=p.opus_high, policy=policy, available=elig, quota=_quota()) == (
        "astra_high",
        p.astra_high,
    )
    assert select_simplifier(
        coder=p.fable_high,
        policy=policy,
        available=elig,
        quota=_quota({"codex": (True, None)}),
    ) == ("fable_high", p.fable_high)

    # Codex coder -> fable_high (falls back to astra_high if claude unusable)
    assert select_simplifier(
        coder=p.astra_medium, policy=policy, available=elig, quota=_quota()
    ) == ("fable_high", p.fable_high)
    assert select_simplifier(
        coder=p.astra_high,
        policy=policy,
        available=elig,
        quota=_quota({"claude": (True, None)}),
    ) == ("astra_high", p.astra_high)

    # Neither Claude nor Codex coder -> whichever of fable_high / astra_high has lower usage rate
    assert select_simplifier(
        coder=p.neon_high,
        policy=policy,
        available=elig,
        quota=_quota({"claude": (False, 0.3), "codex": (False, 0.8)}),
    ) == ("fable_high", p.fable_high)
    assert select_simplifier(
        coder=p.neon_high,
        policy=policy,
        available=elig,
        quota=_quota({"claude": (False, 0.7), "codex": (False, 0.2)}),
    ) == ("astra_high", p.astra_high)

    # neon_high is the last resort, even when it has the lowest usage or matches the coder's family.
    for coder in (p.opus_high, p.astra_medium, p.neon_high):
        for expected, blocked in (
            ("astra_high", ["claude"]),
            ("fable_high", ["codex"]),
            ("neon_high", ["claude", "codex"]),
        ):
            quota = _quota({"antigravity": (False, 0.1)} | dict.fromkeys(blocked, (True, None)))
            assert select_simplifier(
                coder=coder, policy=policy, available=elig, quota=quota
            ) == p.entry(expected)

    # A usable coder and reviewers are not enough without a usable simplifier.
    no_simplifier = _quota(
        models={
            spec.agent: {str(spec.model): (True, None)}
            for spec in (p.fable_high, p.astra_high, p.neon_high)
        }
    )
    with pytest.raises(ValueError, match="No usable simplifier"):
        assign_agents(difficulty="high", policy=policy, available=elig, quota=no_simplifier)
    scoped = elig | {"claude": priced_agent(agent="claude", session_skills=True)}
    with pytest.raises(ValueError, match=r"No usable simplifier.*allowed_skills\.coder"):
        assign_agents(
            difficulty="medium",
            policy=policy,
            available=scoped,
            quota=no_simplifier,
            require_coder_skills=True,
        )


def test_require_manual_agent_rejects_choices_that_cannot_run_as_specified() -> None:
    available = {
        "codex": priced_agent(
            agent="codex",
            default_model="gpt-6.3-astra",
            reasoning_effort_supported=True,
            session_skills=True,
        ),
        "legacy-effort": priced_agent(agent="legacy-effort", default_reasoning_effort="high"),
        "antigravity": priced_agent(agent="antigravity", reasoning_effort_supported=False),
        "no-mcp": AvailableAgent(agent="no-mcp", session_mcp=False),
    }
    codex = AgentSpec(agent="codex", model="gpt-6.3-astra", reasoning_effort="high")
    neon = AgentSpec(agent="antigravity", model="gemini-4-neon-high")

    # A model-level quota reading overrides a blocked agent-level one.
    model_ok = _quota({"codex": (True, None)}, models={"codex": {"gpt-6.3-astra": (False, 0.5)}})
    require_manual_agent(codex, available, model_ok, needs_skills=True)
    require_manual_agent(neon, available, _quota(), needs_skills=False)

    for spec, quota, needs_skills, pattern in (
        (AgentSpec(agent="codex"), _quota(), False, "requires an explicit model"),
        (AgentSpec(agent="missing", model="m"), _quota(), False, "'missing' is unavailable"),
        (AgentSpec(agent="no-mcp", model="m"), _quota(), False, "lacks session_mcp"),
        (
            neon.model_copy(update={"reasoning_effort": "high"}),
            _quota(),
            False,
            "does not support reasoning_effort",
        ),
        (
            AgentSpec(agent="codex", model="gpt-6.3-astra"),
            _quota(),
            False,
            "requires an explicit reasoning_effort",
        ),
        (
            AgentSpec(agent="legacy-effort", model="m"),
            _quota(),
            False,
            "requires an explicit reasoning_effort",
        ),
        (neon, _quota(), True, "session_skills"),
        (codex, _quota({"codex": (True, None)}), False, "'codex/gpt-6.3-astra' is quota-blocked"),
    ):
        with pytest.raises(ValueError, match=pattern):
            require_manual_agent(spec, available, quota, needs_skills=needs_skills)


def test_orchestrator_and_gatekeeper_routing_use_only_astra_high_and_neon_high() -> None:
    policy = RoutingPolicy()
    avail = _available()

    # Orchestrator picks lower usage of (astra_high, neon_high) and never picks Claude/Muse.
    assert (
        select_orchestrator(
            policy=policy,
            available=avail,
            quota=_quota(
                {"codex": (False, 0.8), "antigravity": (False, 0.3), "claude": (False, 0.0)}
            ),
        )[0]
        == "neon_high"
    )
    assert (
        select_orchestrator(
            policy=policy,
            available=avail,
            quota=_quota(
                {"codex": (False, 0.2), "antigravity": (False, 0.7), "claude": (False, 0.0)}
            ),
        )[0]
        == "astra_high"
    )
    with pytest.raises(ValueError, match="No usable orchestrator"):
        select_orchestrator(
            policy=policy,
            available=_available("codex", "antigravity"),
            quota=_quota(),
        )

    # Gatekeeper prefers cross-family of (astra_high, neon_high), falls back, and fails loudly.
    avail = {name: priced_agent(agent=name, session_skills=True) for name in avail}
    codex_caller = policy.profiles.astra_high
    neon_caller = policy.profiles.neon_high
    claude_caller = policy.profiles.fable_high
    assert (
        select_gatekeeper(caller=codex_caller, policy=policy, available=avail, quota=_quota())[0]
        == "neon_high"
    )
    assert (
        select_gatekeeper(caller=neon_caller, policy=policy, available=avail, quota=_quota())[0]
        == "astra_high"
    )
    assert (
        select_gatekeeper(
            caller=codex_caller,
            policy=policy,
            available=avail,
            quota=_quota({"antigravity": (True, None)}),
        )[0]
        == "astra_high"
    )
    assert (
        select_gatekeeper(
            caller=claude_caller,
            policy=policy,
            available=avail,
            quota=_quota({"codex": (False, 0.6), "antigravity": (False, 0.2)}),
        )[0]
        == "neon_high"
    )
    with pytest.raises(ValueError, match="No usable wait gatekeeper"):
        select_gatekeeper(
            caller=claude_caller,
            policy=policy,
            available=_available("codex", "antigravity"),
            quota=_quota(),
        )


@pytest.mark.parametrize("missing", ["pricing", "session_skills"])
def test_gatekeeper_excludes_unpriced_or_unscoped_models(missing: str) -> None:
    policy = RoutingPolicy()
    available = {
        name: priced_agent(agent=name, session_skills=True) for name in ("codex", "antigravity")
    }
    change = {"pricing": None} if missing == "pricing" else {"session_skills": False}
    available["antigravity"] = available["antigravity"].model_copy(update=change)
    caller = policy.profiles.astra_high
    assert (
        select_gatekeeper(caller=caller, policy=policy, available=available, quota=_quota())[0]
        == "astra_high"
    )
    del available["codex"]
    with pytest.raises(ValueError, match=missing):
        select_gatekeeper(caller=caller, policy=policy, available=available, quota=_quota())


@pytest.mark.parametrize(
    ("coder_profile", "quotas", "expected"),
    [
        ("opus_high", {"codex": (False, 1.15), "antigravity": (False, 0.2)}, "astra_high"),
        ("opus_high", {"codex": (False, 1.25), "antigravity": (False, 0.9)}, "neon_high"),
        ("astra_medium", {"antigravity": (False, 1.1), "claude": (False, 0.8)}, "fable_high"),
        ("neon_high", {"codex": (False, 1.5), "claude": (False, 1.2)}, "fable_high"),
        ("astra_medium", {"antigravity": (True, None), "claude": (True, None)}, "astra_high"),
    ],
)
def test_select_post_merge_triage(
    coder_profile: str, quotas: dict[str, tuple[bool, float | None]], expected: str
) -> None:
    policy = RoutingPolicy()
    pick, _ = select_post_merge_triage(
        coder=policy.profiles.entry(coder_profile)[1],
        policy=policy,
        available=_available(),
        quota=_quota(quotas),
    )
    assert pick == expected


def test_select_post_merge_triage_unverified_and_unavailable() -> None:
    policy = RoutingPolicy()
    assert (
        select_post_merge_triage(
            coder=None,
            policy=policy,
            available=_available(no_mcp=("codex",)),
            quota=_quota({"antigravity": (False, 0.5)}),
        )[0]
        == "neon_high"
    )
    # Credential-store-unavailable Astra yields to verified Neon via lowest_ratio.
    unverified = QuotaSnapshot(
        by_agent={
            "codex": QuotaReading(status="unsupported", reason="credential_store_unavailable"),
            "antigravity": QuotaReading(pace_ratio=1.09),
        }
    )
    assert (
        select_post_merge_triage(
            coder=policy.profiles.opus_high,
            policy=policy,
            available=_available(),
            quota=unverified,
        )[0]
        == "neon_high"
    )
    with pytest.raises(ValueError, match="No usable post-merge triage agent"):
        select_post_merge_triage(
            coder=policy.profiles.astra_medium,
            policy=policy,
            available=_available("codex", "antigravity", "claude"),
            quota=_quota(),
        )
