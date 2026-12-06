"""Local lineage validation and the routed target advance."""


import json
from persistence.core.errors import AuthorityRefusal
from persistence.core.canonical import canonical_json as _json
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders
import itertools


# A resolved local target's lineage is walked on the admission/publish path of every local turn:
# read every lineage row in one statement (chunked) instead of two point reads per hop, and every
# hop's continuation child in one grouped statement instead of one per hop.
_LINEAGE_IN_CHUNK = 500


def _lineage_rows(conn, ids):
    """``{id: row(end_reason, parent_session_id, model_config)}`` for *ids*; missing ids are absent."""
    rows = {}
    for chunk in _id_chunks(ids, _LINEAGE_IN_CHUNK):
        for row in conn.execute(
                "SELECT id, parent_session_id, end_reason, model_config FROM sessions"
                f" WHERE id IN ({_placeholders(chunk)})", tuple(chunk)):
            rows[row["id"]] = row
    return rows


def _chain_tips(conn, parent_ids, chain_step_sql):
    """``{parent_id: continuation child id}`` for *parent_ids*, in one grouped statement.

    ``chain_step_sql`` is ``_CHAIN_STEP_SQL`` verbatim: its ``WHERE parent.id = ?`` becomes an ``IN``
    and its per-parent ``LIMIT 1`` is dropped, keeping each parent's own ordering — the first row of a
    parent's group is exactly the row that statement's ``fetchone()`` returned for it.
    """
    tips = {}
    for chunk in _id_chunks(parent_ids, _LINEAGE_IN_CHUNK):
        sql = chain_step_sql
        if ("SELECT child.id" not in sql or "WHERE parent.id = ?" not in sql
                or "ORDER BY" not in sql or "LIMIT 1" not in sql):
            raise AuthorityRefusal("storage_unavailable")  # the shared step query changed shape
        sql = (sql.replace("SELECT child.id", "SELECT child.parent_session_id AS parent_id, child.id", 1)
                  .replace("WHERE parent.id = ?", f"WHERE parent.id IN ({_placeholders(chunk)})")
                  .replace("LIMIT 1", "")
                  .replace("ORDER BY", "ORDER BY parent.id,", 1))
        for row in conn.execute(sql, tuple(chunk)):
            tips.setdefault(row["parent_id"], row["id"])
    return tips


def validate_local_lineage(conn, receipt):
    from persistence.sqlite.conversation._store.compression import _CHAIN_STEP_SQL
    from persistence.authority.bindings import local_session_id
    if ('legacy_session_id' not in receipt and
            receipt['session_id'] != local_session_id(receipt['profile_id'], receipt['principal_id'], receipt['request_id'])):
        raise AuthorityRefusal('storage_unavailable')
    from persistence.sqlite.conversation._store.local_migration import legacy_lineage_root
    root = legacy_lineage_root(conn, receipt)
    lineage = receipt.get('lineage', [root])
    if (not isinstance(lineage, list) or not lineage or len(set(lineage)) != len(lineage)
            or lineage[0] != root or lineage[-1] != receipt['entry']['session_id']):
        raise AuthorityRefusal('storage_unavailable')
    rows = _lineage_rows(conn, lineage)
    parents = [sid for sid in lineage if (row := rows.get(sid)) is not None
               and row['end_reason'] != 'session_reset']
    tips = _chain_tips(conn, parents, _CHAIN_STEP_SQL) if parents else {}
    for parent_id, child_id in itertools.pairwise(lineage):
        parent = rows.get(parent_id)
        child = rows.get(child_id)
        if parent is None or child is None or child['parent_session_id'] != parent_id:
            raise AuthorityRefusal('storage_unavailable')
        if parent['end_reason'] == 'session_reset':
            valid = json.loads(child['model_config'] or '{}').get('_reset_from') == parent_id
        else:
            tip = tips.get(parent_id)
            valid = parent['end_reason'] == 'compression' and tip is not None and tip == child_id
        if not valid:
            raise AuthorityRefusal('storage_unavailable')
    if tips.get(lineage[-1]) is not None:
        raise AuthorityRefusal('storage_unavailable')
    return lineage[-1]


def _routed_entry(conn, route, tip):
    """*route*'s routing entry while it still targets *tip*, else None."""
    row = conn.execute("SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key=?", (route,)).fetchone()
    routed = json.loads(row[0]) if row else None
    return routed if routed is not None and routed['session_id'] == tip else None


def _commit_local_target(conn, receipt, routed):
    """Store *receipt* and its route's entry *routed* and bump the logical revision, in one transaction."""
    conn.execute("UPDATE gateway_routing SET entry_json=? WHERE scope='' AND session_key=?",
                 (_json(routed), receipt['route']))
    conn.execute('UPDATE state_meta SET value=? WHERE key=?', (_json(receipt), POLICY_PREFIX + receipt['session_id']))
    conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (receipt['session_id'],))


def advance_local_target(conn, parent_session_id, child_session_id, *, entry=None):
    parent = conn.execute('SELECT * FROM sessions WHERE id=?', (parent_session_id,)).fetchone()
    logical_id = parent['chat_id'] if parent else None
    if not logical_id:
        return
    key = POLICY_PREFIX + logical_id
    raw = conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
    if raw is None:
        from persistence.sqlite.conversation._store.local_migration import LEGACY_PREFIX
        legacy = conn.execute('SELECT 1 FROM state_meta WHERE key=?', (LEGACY_PREFIX + logical_id,)).fetchone()
        if logical_id.startswith('local-') or legacy:
            raise AuthorityRefusal('storage_unavailable')
        return
    try:
        receipt = json.loads(raw[0])
        if (receipt['session_id'] != logical_id or receipt['entry']['session_id'] != parent_session_id
                or receipt['principal_id'] != parent['user_id'] or receipt['route'] != parent['session_key']):
            raise AuthorityRefusal('storage_unavailable')
        routed = _routed_entry(conn, receipt['route'], parent_session_id)
        if routed is None:
            raise AuthorityRefusal('admission_conflict')
        candidate = dict(entry or routed, session_id=child_session_id)
        receipt['entry'] = candidate
        receipt['lineage'] = [*receipt.get('lineage', [logical_id]), child_session_id]
        validate_local_lineage(conn, receipt)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, AuthorityRefusal):
            raise
        raise AuthorityRefusal('storage_unavailable') from exc
    _commit_local_target(conn, receipt, candidate)
