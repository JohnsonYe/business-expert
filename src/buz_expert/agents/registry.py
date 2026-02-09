"""Agent registry protocol and data access."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from buz_expert.models import AgentRegistration, AgentStatus


@runtime_checkable
class AgentRegistry(Protocol):
    def register(self, registration: AgentRegistration) -> None: ...

    def get(self, domain_id: str) -> AgentRegistration | None: ...

    def list_active(self) -> list[AgentRegistration]: ...

    def list_all(self) -> list[AgentRegistration]: ...

    def update_status(self, domain_id: str, status: AgentStatus) -> None: ...

    def remove(self, domain_id: str) -> None: ...
