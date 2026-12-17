"""One contract, run against every store, so a new store proves itself by passing it."""

from datetime import date, timedelta

import pytest

from swapkit.core.llm import ScriptedLLM
from swapkit.memory import MemoryStore, NoteStore, memories, open_memory


@pytest.fixture(params=["files", "sqlite"])
def store(request, tmp_path):
    section = {
        "backend": request.param,
        "files": {"directory": str(tmp_path / "{agent}")},
        "sqlite": {"path": str(tmp_path / "memory.db")},
    }
    made = open_memory(section, agent="assistant")
    yield made
    if hasattr(made, "close"):
        made.close()


def test_registry_lists_both_stores():
    assert {"files", "sqlite"} <= set(memories.names())


def test_is_a_memory_store(store):
    assert isinstance(store, MemoryStore)
    assert isinstance(store, NoteStore)


def test_save_appends_and_replace_overwrites(store):
    store.save("Prefers aisle seats", topic="travel")
    store.save("Flies from Hyderabad", topic="travel")
    assert store.read("travel") == "Prefers aisle seats\nFlies from Hyderabad\n"
    store.save("Only trains now", topic="travel", replace=True)
    assert store.read("travel") == "Only trains now\n"
    assert store.topics() == ["travel"]


def test_search_finds_the_matching_line(store):
    store.save("Allergic to peanuts", topic="health")
    store.save("Works on robotics projects", topic="work")
    hits = store.search("peanut allergy")
    assert hits and hits[0].topic == "health"
    assert "peanuts" in hits[0].text
    assert store.search("") == []


def test_secrets_are_not_kept(store):
    store.save("key is sk-abcdefghijklmnopqrstuvwxyz123456", topic="keys")
    assert "sk-" not in store.read("keys")


def test_save_can_keep_an_older_date(store):
    old = date(2026, 1, 2)
    store.save("Prefers aisle seats", topic="travel", modified=old)
    store.save("Likes tea", topic="drinks")
    assert {n.topic: n.modified for n in store.notes()} == {"travel": old, "drinks": date.today()}


def test_index_and_fingerprint_follow_the_notes(store):
    before = store.fingerprint()
    store.save("Likes tea", topic="drinks", summary="What to pour")
    assert "drinks" in store.index() and "What to pour" in store.index()
    assert store.fingerprint() != before


def test_bad_topic_and_missing_note(store):
    with pytest.raises(ValueError):
        store.save("x", topic="Bad Topic")
    with pytest.raises(KeyError):
        store.read("nothing")
    with pytest.raises(KeyError):
        store.delete("nothing")


def test_consolidate_drops_expired_lines(store):
    past = (date.today() - timedelta(days=1)).isoformat()
    store.save(f"In Lisbon this week (expires: {past})", topic="trip")
    store.save("Likes window light", topic="home")
    store.save(f"Old fact (expires: {past})\nStill true", topic="mixed")
    report = store.consolidate()
    assert report.expired_lines == 2
    assert store.topics() == ["home", "mixed"]
    assert store.read("mixed") == "Still true\n"


def test_consolidate_with_llm_plan(store):
    store.save("Likes tea", topic="drinks")
    store.save("Likes green tea", topic="drinks-2")
    plan = (
        '{"write": [{"name": "drinks", "summary": "drinks", "content": "Likes green tea\\n"}],'
        ' "delete": ["drinks-2"]}'
    )
    report = store.consolidate(llm=ScriptedLLM([plan]))
    assert report.consolidated and report.problem == ""
    assert store.topics() == ["drinks"]
    assert store.read("drinks") == "Likes green tea\n"


def test_bad_llm_plan_falls_back_to_expiry(store):
    store.save("Likes tea", topic="drinks")
    report = store.consolidate(llm=ScriptedLLM(['{"write": [], "delete": ["nope"]}']))
    assert not report.consolidated
    assert "plan not used" in report.problem
    assert store.topics() == ["drinks"]


def test_plan_that_deletes_everything_is_refused(store):
    store.save("Likes tea", topic="drinks")
    report = store.consolidate(llm=ScriptedLLM(['{"write": [], "delete": ["drinks"]}']))
    assert not report.consolidated
    assert store.topics() == ["drinks"]


def test_each_agent_has_its_own_notes(tmp_path):
    section = {
        "backend": "sqlite",
        "sqlite": {"path": str(tmp_path / "m.db")},
    }
    planner, worker = open_memory(section, agent="planner"), open_memory(section, agent="worker")
    planner.save("plan fact", topic="a")
    assert worker.topics() == []
    files = {"backend": "files", "files": {"directory": str(tmp_path / "f" / "{agent}")}}
    open_memory(files, agent="planner").save("x", topic="a")
    assert open_memory(files, agent="worker").topics() == []


def test_agents_with_similar_names_share_one_database_but_no_notes(tmp_path):
    section = {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "m.db")}}
    names = ["trip", "trip-fts", "trip_fts", "trip-fts-data", "trip_fts_data", "trip_2d_fts"]
    names += ["trip-a", "trip_a", "trip a", "Trip", "trip_", "trip-é"]
    stores = {name: open_memory(section, agent=name) for name in names}
    for name, store in stores.items():
        store.save(f"secret of <{name}>", topic="own")
    for name, store in stores.items():
        assert store.read("own").strip() == f"secret of <{name}>"
        assert [hit.text for hit in store.search("secret")] == [f"secret of <{name}>"]


def test_a_plain_agent_name_keeps_the_table_it_always_had(tmp_path):
    section = {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "m.db")}}
    store = open_memory(section, agent="planner2")
    store.save("x", topic="a")
    assert store.db.execute("SELECT topic FROM notes_planner2").fetchall() == [("a",)]


def test_files_index_lists_summaries(tmp_path):
    store = memories.create("files", directory=str(tmp_path))
    store.save("Prefers aisle seats", topic="travel", summary="Travel preferences")
    assert "travel" in store.index() and "Travel preferences" in store.index()
