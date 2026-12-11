import tempfile
import unittest
from pathlib import Path

from change_notes import (
    ChangeNoteError,
    load_notes,
    missing_change_notes,
    normalize_note,
    note_html,
    unreleased_versions,
)


class NormalizeNoteTests(unittest.TestCase):
    def test_keeps_what_why_action_and_collapses_whitespace(self):
        note = normalize_note(
            {"what": ["Adds  z90\nrows.", "New column."], "why": " Support z90. ",
             "action": "Filter on zone_set."},
            "f",
        )
        self.assertEqual(
            note,
            {"what": ["Adds z90 rows.", "New column."], "why": "Support z90.",
             "action": "Filter on zone_set."},
        )

    def test_rejects_incomplete_or_unknown_notes(self):
        for raw, message in (
            ({"what": "x"}, "'why'"),
            ({"why": "y"}, "'what'"),
            ({"what": [], "why": "y"}, "empty list"),
            ({"what": "x", "why": "  "}, "'why'"),
            ({"what": "x", "why": "y", "action": ""}, "'action'"),
            ({"what": "x", "why": "y", "reason": "z"}, "unknown key"),
            ("just text", "mapping"),
        ):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ChangeNoteError, message):
                    normalize_note(raw, "f")


class LoadNotesTests(unittest.TestCase):
    def _write(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "notes.yml"
        path.write_text(text)
        return path

    def test_reads_single_notes_lists_and_unquoted_dates(self):
        path = self._write(
            "a.csv:\n  what: A.\n  why: B.\n"
            "b.csv:\n  - version: 2026-12-01\n    what: C.\n    why: D.\n"
            "  - what: E.\n    why: F.\n"
        )
        notes = load_notes(path)
        self.assertEqual(notes["a.csv"], [{"what": "A.", "why": "B."}])
        self.assertEqual(notes["b.csv"][0]["version"], "2026-12-01")
        self.assertNotIn("version", notes["b.csv"][1])

    def test_rejects_two_notes_for_one_version(self):
        path = self._write(
            "a.csv:\n  - what: A.\n    why: B.\n  - what: C.\n    why: D.\n"
        )
        with self.assertRaisesRegex(ChangeNoteError, "more than one note"):
            load_notes(path)

    def test_empty_file_has_no_notes(self):
        self.assertEqual(load_notes(self._write("")), {})


class UnreleasedVersionTests(unittest.TestCase):
    INFO = {
        "version": "v3",
        "md5": "c",
        "history": [{"version": "v1", "md5": "a"}, {"version": "v2", "md5": "b"}],
    }

    def test_versions_after_the_released_one(self):
        versions = [e["version"] for e in unreleased_versions(self.INFO, "a")]
        self.assertEqual(versions, ["v2", "v3"])

    def test_new_or_unmatched_files_have_only_their_current_version(self):
        for released_md5 in (None, "zzz"):
            with self.subTest(released_md5=released_md5):
                versions = [e["version"] for e in unreleased_versions(self.INFO, released_md5)]
                self.assertEqual(versions, ["v3"])

    def test_missing_notes_name_each_unnoted_version(self):
        info = dict(self.INFO, changes={"what": "x", "why": "y"})
        files = {"kept.csv": info, "new.csv": {"version": "v1", "md5": "n"}}
        self.assertEqual(
            missing_change_notes(files, ["new.csv"], ["kept.csv"], {"kept.csv": {"md5": "a"}}),
            ["new.csv (v1)", "kept.csv (v2)"],
        )


class NoteHtmlTests(unittest.TestCase):
    def test_escapes_text_and_omits_empty_action(self):
        rendered = note_html({"what": "<b>", "why": "a & b"})
        self.assertIn("&lt;b&gt;", rendered)
        self.assertIn("a &amp; b", rendered)
        self.assertNotIn("What to do", rendered)


if __name__ == "__main__":
    unittest.main()
