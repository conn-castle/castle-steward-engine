"""unify_questions_wait

Revision ID: a7b8c9d0e1f2
Revises: f6a7b8c9d0e1
Create Date: 2026-12-11 23:00:00.000000
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "a7b8c9d0e1f2"
down_revision: str | Sequence[str] | None = "f6a7b8c9d0e1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_SHARED_WAIT_KEYS = ("context", "links", "is_escalation", "version")


def _upgrade_wait(data: dict[str, Any]) -> dict[str, Any] | None:
    if (kind := data.get("type")) not in ("text", "choice"):
        return None
    opts = (
        [{**o, "note": o.get("note") or "none"} for o in (data.get("options") or ())]
        if kind == "choice"
        else []
    )
    q: dict[str, Any] = {
        "prompt": data["question"],
        "context": None,
        "options": opts,
        "allow_other": kind == "text",
    }
    shared = {k: data[k] for k in _SHARED_WAIT_KEYS if k in data}
    return {"type": "questions", "questions": [q], **shared}


def _upgrade_reply(data: dict[str, Any]) -> dict[str, Any] | None:
    if (kind := data.get("type")) == "text":
        return {"type": "questions", "answers": [{"choice": None, "text": data["text"]}]}
    if kind == "choice":
        ans = {"choice": data["choice"], "text": data.get("note")}
        return {"type": "questions", "answers": [ans]}
    return None


def upgrade() -> None:
    """Rewrite legacy `text` and `choice` waits/replies into unified `questions` payloads."""
    conn = op.get_bind()
    sel_w = sa.text("SELECT job_id, wait_id, wait_json, reply_json FROM waits")
    upd_w = sa.text("UPDATE waits SET wait_json=:w, reply_json=:r WHERE job_id=:j AND wait_id=:id")
    for jid, wid, wj, rj in conn.execute(sel_w).fetchall():
        nw, nr = _upgrade_wait(json.loads(wj)), _upgrade_reply(json.loads(rj)) if rj else None
        if nw is not None or nr is not None:
            w_out, r_out = json.dumps(nw) if nw else wj, json.dumps(nr) if nr else rj
            conn.execute(upd_w, {"w": w_out, "r": r_out, "j": jid, "id": wid})
    sel_e = sa.text(
        "SELECT id, type, payload_json FROM events "
        "WHERE type IN ('wait_opened', 'agent_wait_opened', 'reply_recorded')"
    )
    upd_e = sa.text("UPDATE events SET payload_json = :p WHERE id = :id")
    for eid, et, pj in conn.execute(sel_e).fetchall():
        payload = json.loads(pj)
        key, fn = ("reply", _upgrade_reply) if et == "reply_recorded" else ("wait", _upgrade_wait)
        if (updated := fn(payload[key])) is not None:
            payload[key] = updated
            conn.execute(upd_e, {"p": json.dumps(payload), "id": eid})


def downgrade() -> None:
    """Irreversible data migration."""
    raise NotImplementedError(
        "Irreversible data migration: QuestionsWait cannot losslessly downgrade to legacy "
        "text/choice shapes"
    )
