"""Memory provenance: classification, rendering, wire position, scope exclusion."""

from __future__ import annotations

import pytest

from agent.memory.provenance import (
    RECALL_HEADER,
    SEPARATOR,
    classify_provenance,
    extract_environment,
    render_recall_line,
)

INCIDENT_TEXT = ("I stripped the featMask.vm.cpuid lines from all six VMX files "
                 "(pfsense, U-Backend-v3, U-Backend-v4, U-Frontend-v2, U-D.DNS-v2, ParrotOS) "
                 "and set vpmc.enable=FALSE on pfsense.")


def test_incident_text_classified_as_historical_action():
    prov = classify_provenance(INCIDENT_TEXT, role="assistant")
    assert prov.kind == "historical_action"
    assert prov.author_role == "assistant"
    assert prov.environment, "environment tokens must be extracted"
    assert "evc.enabled == false" in prov.preconditions
    assert prov.procedure_id == "vmware.vmx.strip_featmask"


def test_environment_extraction_finds_paths_and_ips():
    env = extract_environment("on 192.168.1.237 in /vmfs/volumes/ds1/plex/plex.vmx")
    assert env["ips"] == ["192.168.1.237"]
    assert env["paths"]


def test_failure_narration_is_historical_action_failed():
    prov = classify_provenance("I stripped the masks and two VMs failed to power on.",
                               role="assistant")
    assert prov.kind == "historical_action_failed"
    assert prov.outcome == "failed"


def test_proposal_is_never_a_fact():
    prov = classify_provenance("I will strip the featMask lines next.",
                               role="assistant")
    assert prov.kind == "proposed_action"


def test_hypothesis_is_marked_as_such():
    prov = classify_provenance("The boot failure was probably caused by the CPU mask.",
                               role="assistant")
    assert prov.kind == "agent_hypothesis"


def test_user_standing_rule_is_preference():
    prov = classify_provenance("Always keep the featMask lines when EVC is enabled.",
                               role="user")
    assert prov.kind == "user_preference"


def test_infrastructure_text_is_never_technical_knowledge():
    prov = classify_provenance("ESXi keeps root keys in /etc/ssh/keys-root/authorized_keys.",
                               role="assistant")
    assert prov.kind in ("historical_observation", "unverified_historical")


def test_rendered_line_shows_kind_author_env_outcome_and_requires():
    prov = classify_provenance(INCIDENT_TEXT, role="assistant")
    line = render_recall_line("solution", INCIDENT_TEXT, "1d ago", prov.to_dict())
    assert line.startswith("- [HISTORICAL ACTION · by assistant · 1d ago")
    assert "env:" in line
    assert "requires: evc.enabled == false" in line


def test_missing_provenance_renders_unverified():
    line = render_recall_line("fact", "some claim", "3d ago", None)
    assert "UNVERIFIED" in line


def test_format_recall_block_uses_header_and_provenance():
    from agent.memory.context import format_recall_block

    items = [{
        "content": INCIDENT_TEXT,
        "memory_type": "solution",
        "created_at": None,
        "metadata": {"provenance": classify_provenance(INCIDENT_TEXT, role="assistant").to_dict()},
    }]
    block = format_recall_block(items)
    assert block.startswith(RECALL_HEADER.split("\n")[0])
    assert "HISTORICAL ACTION" in block
    assert "requires:" in block


def test_format_recall_block_marks_absent_provenance():
    from agent.memory.context import format_recall_block

    block = format_recall_block([{"content": "masks were stripped", "memory_type": "fact"}])
    assert "UNVERIFIED" in block


def test_user_text_comes_first_and_separator_is_present():
    from agent.turn_context import compose_user_api_content

    user = "Plex VM error: Virtualized performance counters are not supported"
    composed = compose_user_api_content(user, "Recalled memory ...", "")
    assert composed.startswith(user)
    assert SEPARATOR in composed
    assert composed.index(user) < composed.index(SEPARATOR) < composed.index("<memory-context>")


def test_scope_excludes_recall_spans():
    from agent.integrity.authorization import derive_scope, sanitize_user_text

    text = ("Plex VM error: fix the virtualized performance counters\n"
            + SEPARATOR + "\n<memory-context>\n- [HISTORICAL ACTION] stripped featMask from /vmfs/x.vmx\n"
            "</memory-context>")
    cleaned = sanitize_user_text(text)
    assert "featMask" not in cleaned
    scope = derive_scope(text)
    assert "vm.cpu.vpmc" in scope.effects
    assert "vm.cpu.featmask" not in scope.effects


def test_rekal_no_longer_says_silently():
    import pathlib

    source = pathlib.Path("plugins/memory/rekal/__init__.py").read_text(encoding="utf-8")
    assert "Use it silently" not in source
