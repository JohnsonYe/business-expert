"""Tests for buz_expert.agents.chromadb_registry -- ChromaDB-backed AgentRegistry.

Covers:
  - Register and get round-trip
  - list_active filtering
  - update_status
  - remove
  - list_all

Uses a temporary ChromaDB directory for isolation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from buz_expert.agents.chromadb_registry import ChromaDBAgentRegistry
from buz_expert.models import AgentRegistration, AgentStatus


# ── Fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def registry(tmp_path: Path) -> ChromaDBAgentRegistry:
    """Create a ChromaDB agent registry with a temp directory."""
    return ChromaDBAgentRegistry(persist_dir=tmp_path / "registry")


def _make_registration(
    domain_id: str = "order-management",
    display_name: str = "Order Management",
    status: AgentStatus = AgentStatus.ACTIVE,
    description: str = "Handles orders",
    key_topics: list[str] | None = None,
) -> AgentRegistration:
    return AgentRegistration(
        domain_id=domain_id,
        display_name=display_name,
        status=status,
        description=description,
        key_topics=key_topics or ["orders", "fulfillment"],
        doc_count=2,
        chunk_count=5,
    )


# ── Register and get round-trip ─────────────────────────────────


class TestRegisterAndGet:
    """Test registering agents and retrieving them."""

    def test_register_and_get(self, registry: ChromaDBAgentRegistry) -> None:
        reg = _make_registration()
        registry.register(reg)

        result = registry.get("order-management")

        assert result is not None
        assert result.domain_id == "order-management"
        assert result.display_name == "Order Management"
        assert result.status == AgentStatus.ACTIVE
        assert result.description == "Handles orders"
        assert result.doc_count == 2
        assert result.chunk_count == 5

    def test_get_nonexistent_returns_none(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        result = registry.get("nonexistent")
        assert result is None

    def test_register_overwrites_existing(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        reg_v1 = _make_registration(description="Version 1")
        registry.register(reg_v1)

        reg_v2 = _make_registration(description="Version 2")
        registry.register(reg_v2)

        result = registry.get("order-management")
        assert result is not None
        assert result.description == "Version 2"

    def test_multiple_registrations(self, registry: ChromaDBAgentRegistry) -> None:
        registry.register(_make_registration(domain_id="orders", display_name="Orders"))
        registry.register(
            _make_registration(domain_id="payments", display_name="Payments")
        )

        orders = registry.get("orders")
        payments = registry.get("payments")

        assert orders is not None and orders.display_name == "Orders"
        assert payments is not None and payments.display_name == "Payments"

    def test_key_topics_preserved(self, registry: ChromaDBAgentRegistry) -> None:
        reg = _make_registration(key_topics=["topic-a", "topic-b", "topic-c"])
        registry.register(reg)

        result = registry.get("order-management")
        assert result is not None
        assert result.key_topics == ["topic-a", "topic-b", "topic-c"]


# ── list_active filtering ───────────────────────────────────────


class TestListActive:
    """Test that list_active returns only ACTIVE agents."""

    def test_list_active_only(self, registry: ChromaDBAgentRegistry) -> None:
        registry.register(_make_registration(domain_id="active-1", status=AgentStatus.ACTIVE))
        registry.register(
            _make_registration(domain_id="retired-1", status=AgentStatus.RETIRED)
        )
        registry.register(_make_registration(domain_id="active-2", status=AgentStatus.ACTIVE))

        active = registry.list_active()

        domain_ids = {a.domain_id for a in active}
        assert "active-1" in domain_ids
        assert "active-2" in domain_ids
        assert "retired-1" not in domain_ids

    def test_list_active_empty_registry(self, registry: ChromaDBAgentRegistry) -> None:
        active = registry.list_active()
        assert active == []

    def test_list_active_no_active_agents(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        registry.register(
            _make_registration(domain_id="retired", status=AgentStatus.RETIRED)
        )

        active = registry.list_active()
        assert active == []


# ── list_all ─────────────────────────────────────────────────────


class TestListAll:
    """Test that list_all returns all agents regardless of status."""

    def test_list_all(self, registry: ChromaDBAgentRegistry) -> None:
        registry.register(_make_registration(domain_id="active", status=AgentStatus.ACTIVE))
        registry.register(
            _make_registration(domain_id="retired", status=AgentStatus.RETIRED)
        )
        registry.register(
            _make_registration(domain_id="error", status=AgentStatus.ERROR)
        )

        all_agents = registry.list_all()
        assert len(all_agents) == 3

    def test_list_all_empty(self, registry: ChromaDBAgentRegistry) -> None:
        all_agents = registry.list_all()
        assert all_agents == []


# ── update_status ────────────────────────────────────────────────


class TestUpdateStatus:
    """Test updating agent status."""

    def test_update_active_to_retired(self, registry: ChromaDBAgentRegistry) -> None:
        registry.register(_make_registration(domain_id="orders", status=AgentStatus.ACTIVE))

        registry.update_status("orders", AgentStatus.RETIRED)

        result = registry.get("orders")
        assert result is not None
        assert result.status == AgentStatus.RETIRED

    def test_update_to_error_status(self, registry: ChromaDBAgentRegistry) -> None:
        registry.register(_make_registration(domain_id="orders", status=AgentStatus.ACTIVE))

        registry.update_status("orders", AgentStatus.ERROR)

        result = registry.get("orders")
        assert result is not None
        assert result.status == AgentStatus.ERROR

    def test_update_nonexistent_domain_no_error(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        # Should not raise, just log a warning
        registry.update_status("nonexistent", AgentStatus.RETIRED)

    def test_update_status_reflected_in_list_active(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        registry.register(_make_registration(domain_id="orders", status=AgentStatus.ACTIVE))
        assert len(registry.list_active()) == 1

        registry.update_status("orders", AgentStatus.RETIRED)
        assert len(registry.list_active()) == 0


# ── remove ──────────────────────────────────────────────────────


class TestRemove:
    """Test removing agent registrations."""

    def test_remove_existing(self, registry: ChromaDBAgentRegistry) -> None:
        registry.register(_make_registration(domain_id="orders"))

        registry.remove("orders")

        assert registry.get("orders") is None

    def test_remove_nonexistent_no_error(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        # Should not raise
        registry.remove("nonexistent")

    def test_remove_does_not_affect_others(
        self, registry: ChromaDBAgentRegistry
    ) -> None:
        registry.register(_make_registration(domain_id="orders"))
        registry.register(_make_registration(domain_id="payments"))

        registry.remove("orders")

        assert registry.get("orders") is None
        assert registry.get("payments") is not None
