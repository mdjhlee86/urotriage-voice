"""UroTriage Voice — Relate graph store (plan v3).

Single-owner access to one Relate store file. relate-db has
threadsafety 1: a connection may only be used by the thread that opened
it, and a second writable open of the same file is refused. So this
module owns the connection on a dedicated worker thread and every query
goes through that thread (one result box per call — a shared box would
mix up concurrent callers).

Two stores:
  * The COMMITTED store (repo-root ``urotriage.rl``) holds the ontology
    + SYNTHETIC demo sessions only. It is opened read-only by the
    keyless CLI and by fresh-clone checks. Never written by the server.
  * The RUNTIME store (repo-root ``urotriage-runtime.rl``, gitignored)
    is where live sessions are recorded. Created on first use by
    copying the committed store (or seeding fresh if there is none).
    No phone numbers are stored anywhere.

Decision data (which symptom maps to which group, which symptoms a
red flag requires, which scale a group uses) lives in the graph; the
small generic rules (lowest INDICATES priority wins; a flag fires when
ALL its REQUIRES are present) are Python. Parity tests compare the
graph answers against the deterministic code (engine.py).
"""

import os
import queue
import shutil
import threading

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_STORE_PATH = os.path.join(_REPO_ROOT, "urotriage.rl")
RUNTIME_STORE_PATH = os.path.join(_REPO_ROOT, "urotriage-runtime.rl")

_STORES = {}
_STORES_LOCK = threading.Lock()


def _ensure_runtime_store():
    """Create the runtime copy from the committed store (or seed fresh)."""
    if os.path.exists(RUNTIME_STORE_PATH):
        return
    if os.path.exists(DEFAULT_STORE_PATH):
        shutil.copyfile(DEFAULT_STORE_PATH, RUNTIME_STORE_PATH)
        return
    from relate_seed import seed
    seed(RUNTIME_STORE_PATH)


def get_store(path=None, read_only=False):
    """Return the (singleton) store for *path*.

    No path -> the runtime store (live sessions are recorded there, never
    in the committed file). Pass the committed path explicitly with
    read_only=True for the CLI / fresh-clone reads. A closed store is
    recreated on the next call.
    """
    if path is None:
        path = os.environ.get("UROTriage_RELATE_STORE") or RUNTIME_STORE_PATH
        if not read_only:
            _ensure_runtime_store()
    key = (os.path.abspath(path), bool(read_only))
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is not None and not store._closed:
            return store
        store = RelateStore(path, read_only=read_only)
        _STORES[key] = store
        return store


def get_runtime_store():
    """The writable store live sessions are recorded in."""
    return get_store()


def close_all_stores():
    """Close every cached store (used by tests)."""
    with _STORES_LOCK:
        stores = list(_STORES.values())
        _STORES.clear()
    for store in stores:
        try:
            store.close()
        except Exception:
            pass


class RelateStore:
    """One Relate connection, owned by a dedicated worker thread."""

    def __init__(self, path, read_only=False):
        self.path = path
        self.read_only = read_only
        self._conn = None
        self._closed = False
        self._queue = queue.Queue()
        self._open_event = threading.Event()
        self._open_error = None
        self._thread = threading.Thread(target=self._worker, daemon=True,
                                        name=f"relate-{os.path.basename(path)}")
        self._thread.start()
        if not self._open_event.wait(timeout=30):
            raise TimeoutError(f"timed out opening Relate store {path}")
        if self._open_error is not None:
            raise self._open_error

    # ---------------------------------------------------------- worker ---
    def _worker(self):
        try:
            import relate
            self._conn = relate.connect(self.path, read_only=self.read_only)
        except Exception as exc:  # noqa: BLE001 — surfaced to the opener
            self._open_error = exc
            self._open_event.set()
            return
        self._open_event.set()
        while True:
            item = self._queue.get()
            if item is None:
                break
            fn, box = item
            try:
                box["result"] = fn()
            except Exception as exc:  # noqa: BLE001 — returned to caller
                box["error"] = exc
            box["event"].set()
        try:
            self._conn.close()
        except Exception:
            pass
        self._conn = None

    def _submit(self, fn, timeout=30):
        if self._closed:
            raise RuntimeError("RelateStore is closed")
        box = {"event": threading.Event()}
        self._queue.put((fn, box))
        if not box["event"].wait(timeout=timeout):
            raise TimeoutError("Relate query timed out")
        if "error" in box:
            raise box["error"]
        return box.get("result")

    def close(self):
        if self._closed:
            return
        self._closed = True
        with _STORES_LOCK:
            for key, store in list(_STORES.items()):
                if store is self:
                    del _STORES[key]
        self._queue.put(None)
        self._thread.join(timeout=10)

    # ---------------------------------------------------------- raw io ---
    def _rows(self, query, params=None):
        return [dict(r) for r in
                self._conn.execute(query, params or {}).fetchall()]

    def _one(self, query, params=None):
        row = self._conn.execute(query, params or {}).single()
        return dict(row) if row is not None else None

    # ------------------------------------------------------- public API ---
    def classify_symptoms(self, symptoms):
        """Disease group for a symptom set (lowest INDICATES priority)."""
        return self._submit(lambda: self._classify(set(symptoms)))

    def _classify(self, symptoms):
        rows = self._rows(
            "MATCH (s:Symptom)-[r:INDICATES]->(g:DiseaseGroup) "
            "RETURN s.name AS sym, g.name AS grp, r.priority AS p")
        best, best_p = "other", None
        for row in rows:
            if row["sym"] in symptoms and (best_p is None or row["p"] < best_p):
                best, best_p = row["grp"], row["p"]
        return best

    def scales_for(self, category, symptoms):
        """Scales for a group (honours requires_symptom, e.g. OABSS)."""
        return self._submit(
            lambda: self._scales_for(category, set(symptoms)))

    def _scales_for(self, category, symptoms):
        rows = self._rows(
            "MATCH (g:DiseaseGroup {name: $g})-[r:MEASURED_BY]->(sc:Scale) "
            "RETURN sc.name AS name, r.ord AS o, r.requires_symptom AS req "
            "ORDER BY r.ord", {"g": category})
        return [r["name"] for r in rows
                if r["req"] is None or r["req"] in symptoms]

    def scale_items(self, scale):
        """Scale items, ordered by idx, with verbatim ko/en texts."""
        return self._submit(lambda: self._scale_items(scale))

    def _scale_items(self, scale):
        rows = self._rows(
            "MATCH (sc:Scale {name: $s})-[:HAS_ITEM]->(it:ScaleItem) "
            "RETURN it.idx AS idx, it.name AS name, it.name_en AS name_en, "
            "it.text_ko AS text_ko, it.text_en AS text_en, "
            "it.min AS mn, it.max AS mx ORDER BY it.idx", {"s": scale})
        return [{"idx": r["idx"], "name": r["name"], "name_en": r["name_en"],
                 "text_ko": r["text_ko"], "text_en": r["text_en"],
                 "min": r["mn"], "max": r["mx"]} for r in rows]

    def red_flags_for_symptom(self, symptom):
        """Candidate red flags for one symptom (HAS_REDFLAG, RED_FLAGS order)."""
        return self._submit(lambda: self._red_flags_for_symptom(symptom))

    def _red_flags_for_symptom(self, symptom):
        rows = self._rows(
            "MATCH (s:Symptom {name: $s})-[:HAS_REDFLAG]->(rf:RedFlag) "
            "RETURN rf.name AS name, rf.ord AS o ORDER BY rf.ord",
            {"s": symptom})
        return [r["name"] for r in rows]

    def red_flag_info(self, flag):
        """Red-flag node data + its REQUIRES symptom list."""
        return self._submit(lambda: self._red_flag_info(flag))

    def _red_flag_info(self, flag):
        row = self._one(
            "MATCH (rf:RedFlag {name: $f}) RETURN rf.name AS name, "
            "rf.ord AS ord, rf.ko AS ko, rf.reason_ko AS reason_ko, "
            "rf.reason_en AS reason_en, rf.kind AS kind, "
            "rf.requires_any AS requires_any, "
            "rf.requires_any_risk AS requires_any_risk, "
            "rf.action AS action", {"f": flag})
        if row is None:
            return None
        reqs = self._rows(
            "MATCH (rf:RedFlag {name: $f})-[:REQUIRES]->(s:Symptom) "
            "RETURN s.name AS name", {"f": flag})
        row["requires"] = [r["name"] for r in reqs]
        return row

    def fired_red_flags(self, symptoms, risk_factors=None):
        """Flags whose REQUIRES are all present (compound logic).

        A flag fires only when every REQUIRES symptom is in the set, plus
        at least one requires_any symptom (if any) and at least one
        requires_any_risk factor (if any). Flags with no REQUIRES edges
        (the six battery-only flags) never fire from symptoms alone.
        """
        return self._submit(
            lambda: self._fired_red_flags(set(symptoms),
                                          set(risk_factors or set())))

    def _fired_red_flags(self, symptoms, risk_factors):
        flags = self._rows(
            "MATCH (rf:RedFlag) RETURN rf.name AS name, rf.ord AS ord, "
            "rf.requires_any AS requires_any, "
            "rf.requires_any_risk AS requires_any_risk ORDER BY rf.ord")
        req_rows = self._rows(
            "MATCH (rf:RedFlag)-[:REQUIRES]->(s:Symptom) "
            "RETURN rf.name AS flag, s.name AS sym")
        req_map = {}
        for r in req_rows:
            req_map.setdefault(r["flag"], []).append(r["sym"])
        fired = []
        for f in flags:
            req = req_map.get(f["name"], [])
            if not req:
                continue
            if not all(r in symptoms for r in req):
                continue
            any_list = list(f["requires_any"] or [])
            if any_list and not any(a in symptoms for a in any_list):
                continue
            risk_list = list(f["requires_any_risk"] or [])
            if risk_list and not any(r in risk_factors for r in risk_list):
                continue
            fired.append(f["name"])
        return fired

    def actions_for_flag(self, flag):
        """Actions a red flag escalates to (ESCALATES_TO)."""
        return self._submit(lambda: self._actions_for_flag(flag))

    def _actions_for_flag(self, flag):
        rows = self._rows(
            "MATCH (rf:RedFlag {name: $f})-[:ESCALATES_TO]->(a:Action) "
            "RETURN a.name AS name", {"f": flag})
        return [r["name"] for r in rows]

    def explain_route(self, symptoms, category, scales):
        """Human-readable rationale lines for a routing decision."""
        return self._submit(
            lambda: self._explain_route(set(symptoms), category, scales))

    def _explain_route(self, symptoms, category, scales):
        lines = []
        rows = self._rows(
            "MATCH (s:Symptom)-[r:INDICATES]->(g:DiseaseGroup) "
            "RETURN s.name AS sym, g.name AS grp, r.priority AS p")
        hits = [r for r in rows if r["sym"] in symptoms]
        hits.sort(key=lambda r: (r["p"], r["sym"]))
        if hits:
            top = hits[0]
            lines.append(
                f"{', '.join(sorted(symptoms))} -> {category} "
                f"(via {top['sym']}, priority {top['p']}).")
        else:
            lines.append(
                f"{', '.join(sorted(symptoms)) or 'no symptoms'} -> "
                f"{category} (no indicating symptom; default).")
        if scales:
            lines.append(
                f"{category} is measured by {', '.join(scales)} "
                f"(from the graph).")
        fired = self._fired_red_flags(symptoms, set())
        for flag in fired:
            info = self._red_flag_info(flag)
            req = ", ".join(info["requires"])
            lines.append(
                f"Red flag {flag} fires: requires {req} — all present. "
                f"Action: {info['action']}.")
        return lines

    def record_session(self, session_id, lang, symptoms, category,
                       fired_flags, action, scale_answers, synthetic=False):
        """Record a session (Session -GAVE-> Answer -TO-> ScaleItem).

        Idempotent per session id: a previous recording is removed first.
        Unknown symptoms / groups / items are skipped (never created).
        """
        return self._submit(lambda: self._record_session(
            session_id, lang, set(symptoms), category,
            list(fired_flags), action, list(scale_answers), synthetic))

    def _record_session(self, session_id, lang, symptoms, category,
                        fired_flags, action, scale_answers, synthetic):
        self._conn.execute(
            "MATCH (s:Session {id: $id})-[:GAVE]->(a:Answer) "
            "DETACH DELETE a", {"id": session_id})
        self._conn.execute(
            "MATCH (s:Session {id: $id}) DETACH DELETE s",
            {"id": session_id})
        self._conn.execute(
            "CREATE (:Session {id: $id, lang: $lang, synthetic: $syn})",
            {"id": session_id, "lang": lang, "syn": bool(synthetic)})
        for sym in sorted(symptoms):
            self._conn.execute(
                "MATCH (s:Session {id: $id}), (sy:Symptom {name: $n}) "
                "CREATE (s)-[:HAS_SYMPTOM]->(sy)",
                {"id": session_id, "n": sym})
        if category:
            self._conn.execute(
                "MATCH (s:Session {id: $id}), (g:DiseaseGroup {name: $g}) "
                "CREATE (s)-[:CLASSIFIED_AS]->(g)",
                {"id": session_id, "g": category})
        for flag in fired_flags:
            self._conn.execute(
                "MATCH (s:Session {id: $id}), (f:RedFlag {name: $f}) "
                "CREATE (s)-[:TRIGGERED]->(f)",
                {"id": session_id, "f": flag})
        if action:
            self._conn.execute(
                "MATCH (s:Session {id: $id}), (a:Action {name: $a}) "
                "CREATE (s)-[:RESULTED_IN]->(a)",
                {"id": session_id, "a": action})
        for scale, answers in scale_answers:
            for idx, value in enumerate(answers):
                if value is None:
                    continue
                self._conn.execute(
                    "MATCH (s:Session {id: $id}), "
                    "(it:ScaleItem {scale: $sc, idx: $i}) "
                    "CREATE (s)-[:GAVE]->(:Answer {value: $v})-[:TO]->(it)",
                    {"id": session_id, "sc": scale, "i": idx, "v": value})

    def session_explanation(self, session_id):
        """The 3-hop 'why' queries for a recorded session."""
        return self._submit(lambda: self._session_explanation(session_id))

    def _session_explanation(self, session_id):
        why_emergency = self._rows(
            "MATCH (s:Session {id: $id})-[:HAS_SYMPTOM]->(sym:Symptom)"
            "-[:HAS_REDFLAG]->(rf:RedFlag)-[:ESCALATES_TO]->(a:Action) "
            "WHERE (s)-[:TRIGGERED]->(rf) "
            "RETURN sym.name AS symptom, rf.name AS flag, a.name AS action",
            {"id": session_id})
        why_scale = self._rows(
            "MATCH (s:Session {id: $id})-[:CLASSIFIED_AS]->(g:DiseaseGroup)"
            "-[:MEASURED_BY]->(sc:Scale)-[:HAS_ITEM]->(it:ScaleItem) "
            "RETURN g.name AS grp, sc.name AS scale, it.idx AS idx, "
            "it.name AS item ORDER BY sc.name, it.idx",
            {"id": session_id})
        answers = self._rows(
            "MATCH (s:Session {id: $id})-[:GAVE]->(ans:Answer)"
            "-[:TO]->(it:ScaleItem) "
            "RETURN it.scale AS scale, it.idx AS idx, it.name AS item, "
            "ans.value AS value ORDER BY it.scale, it.idx",
            {"id": session_id})
        return {"why_emergency": why_emergency,
                "why_scale": why_scale, "answers": answers}

    def store_stats(self):
        """Node / relationship counts (for README + verification)."""
        return self._submit(self._store_stats)

    def _store_stats(self):
        row = self._one(
            "MATCH (n) OPTIONAL MATCH (n)-[r]->() "
            "RETURN count(DISTINCT n) AS nodes, count(r) AS rels")
        labels = self._rows(
            "MATCH (n) RETURN labels(n) AS labels, count(n) AS c")
        by_label = {}
        for r in labels:
            labs = list(r["labels"] or [])
            by_label[labs[0] if labs else "?"] = r["c"]
        return {"nodes": row["nodes"], "relationships": row["rels"],
                "by_label": by_label}
