import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "update_data_manifest.py"
SPEC = importlib.util.spec_from_file_location("update_data_manifest", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

# A filename with a single seeded source.
SINGLE_SOURCE_FILE = "fuel_prices.parquet"
# A filename with multiple seeded sources.
MULTI_SOURCE_FILE = "plant_region_map.csv"


class ManifestTests(unittest.TestCase):
    def _make_data_dir(self, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data_dir = Path(tmp.name) / "data"
        data_dir.mkdir()
        for name, content in files.items():
            (data_dir / name).write_text(content)
        return data_dir

    def _run(self, data_dir, date_str):
        manifest_path = data_dir / "manifest.json"
        MODULE.update_manifest(data_dir, manifest_path, date_str)
        return json.loads(manifest_path.read_text())

    def test_collection_readme_is_not_a_data_file(self):
        # publish_zenodo.py renders README.md into the Zenodo description, so
        # it must not be tracked (or versioned) as a data element.
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a", "README.md": "# Docs"})
        first = self._run(data_dir, "2026-08-11")
        self.assertNotIn("README.md", first["files"])

        (data_dir / "README.md").write_text("# Docs, edited")
        second = self._run(data_dir, "2026-08-12")
        self.assertNotIn("README.md", second["files"])
        self.assertEqual(second["data_version"], "2026.08.11")

    def test_initial_run_seeds_sources_and_sets_version(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a", "unknown.csv": "b"})
        manifest = self._run(data_dir, "2026-08-11")
        self.assertEqual(manifest["manifest_version"], 1)
        self.assertEqual(manifest["data_version"], "2026.08.11")

        seeded = manifest["files"][SINGLE_SOURCE_FILE]
        self.assertEqual(seeded["version"], "2026-08-11")
        self.assertEqual(seeded["md5"], MODULE.md5_of(data_dir / SINGLE_SOURCE_FILE))
        self.assertEqual(seeded["history"], [])
        self.assertEqual(len(seeded["sources"]), 1)
        self.assertEqual(seeded["sources"][0]["source"], MODULE.SOURCES[SINGLE_SOURCE_FILE][0]["source"])
        self.assertIn("source_url", seeded["sources"][0])

        unknown = manifest["files"]["unknown.csv"]
        self.assertEqual(unknown["sources"], [{"source": "Unknown - document me"}])

    def test_multi_source_file_seeds_all_sources(self):
        data_dir = self._make_data_dir({MULTI_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        sources = manifest["files"][MULTI_SOURCE_FILE]["sources"]
        expected = MODULE.SOURCES[MULTI_SOURCE_FILE]
        self.assertEqual(len(sources), len(expected))
        for i, src in enumerate(sources):
            self.assertEqual(src["source"], expected[i]["source"])
            self.assertEqual(src.get("source_url"), expected[i].get("source_url"))

    def test_change_bumps_version_appends_history_and_advances_data_version(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        first = self._run(data_dir, "2026-08-11")
        (data_dir / SINGLE_SOURCE_FILE).write_text("aa")
        second = self._run(data_dir, "2026-09-03")

        self.assertEqual(second["data_version"], "2026.09.03")
        entry = second["files"][SINGLE_SOURCE_FILE]
        self.assertEqual(entry["version"], "2026-09-03")
        self.assertEqual(entry["last_updated"], "2026-09-03")
        self.assertEqual(len(entry["history"]), 1)
        self.assertEqual(entry["history"][0]["version"], "2026-08-11")
        self.assertEqual(entry["history"][0]["md5"], first["files"][SINGLE_SOURCE_FILE]["md5"])

    def test_source_edits_are_preserved_on_change(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        manifest["files"][SINGLE_SOURCE_FILE]["sources"].append(
            {"source": "A hand-added second source", "source_url": "https://example.com/x"}
        )
        manifest["files"][SINGLE_SOURCE_FILE]["sources"][0]["source"] = "Custom edited text"
        (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

        (data_dir / SINGLE_SOURCE_FILE).write_text("different")
        result = self._run(data_dir, "2026-10-01")
        sources = result["files"][SINGLE_SOURCE_FILE]["sources"]
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["source"], "Custom edited text")
        self.assertEqual(sources[1]["source"], "A hand-added second source")
        self.assertEqual(sources[1]["source_url"], "https://example.com/x")

    def test_scripts_are_seeded_for_known_files_only(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a", "unknown.csv": "b"})
        manifest = self._run(data_dir, "2026-08-11")
        self.assertEqual(
            manifest["files"][SINGLE_SOURCE_FILE]["scripts"],
            MODULE.SCRIPTS[SINGLE_SOURCE_FILE],
        )
        self.assertNotIn("scripts", manifest["files"]["unknown.csv"])

    def test_script_edits_are_preserved_on_change(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        manifest["files"][SINGLE_SOURCE_FILE]["scripts"] = ["custom_builder.py"]
        (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

        (data_dir / SINGLE_SOURCE_FILE).write_text("different")
        result = self._run(data_dir, "2026-10-01")
        self.assertEqual(
            result["files"][SINGLE_SOURCE_FILE]["scripts"], ["custom_builder.py"]
        )

    def test_scripts_are_backfilled_onto_unchanged_entries(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        del manifest["files"][SINGLE_SOURCE_FILE]["scripts"]
        (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

        result = self._run(data_dir, "2026-08-11")
        self.assertEqual(
            result["files"][SINGLE_SOURCE_FILE]["scripts"],
            MODULE.SCRIPTS[SINGLE_SOURCE_FILE],
        )

    def test_seeded_scripts_exist_in_the_repository(self):
        repo_root = SCRIPT.parents[1]
        for filename, scripts in MODULE.SCRIPTS.items():
            self.assertTrue(scripts, f"SCRIPTS[{filename}] is empty")
            for script in scripts:
                self.assertTrue(
                    (repo_root / script).is_file(),
                    f"SCRIPTS[{filename}] names a missing file: {script}",
                )

    def test_no_change_preserves_data_version_and_versions(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        self._run(data_dir, "2026-08-11")
        second = self._run(data_dir, "2026-12-31")

        self.assertEqual(second["data_version"], "2026.08.11")
        self.assertEqual(second["files"][SINGLE_SOURCE_FILE]["version"], "2026-08-11")
        self.assertEqual(second["files"][SINGLE_SOURCE_FILE]["history"], [])

    def test_manifest_excludes_itself_and_output_is_deterministic(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        self._run(data_dir, "2026-08-11")
        manifest = self._run(data_dir, "2026-08-11")

        self.assertNotIn("manifest.json", manifest["files"])

        def stable_body(m):
            body = {k: v for k, v in m.items() if k != "generated_at_utc"}
            return json.dumps(body, indent=2, sort_keys=True)

        first = stable_body(json.loads((data_dir / "manifest.json").read_text()))
        self.assertEqual(first, stable_body(manifest))

    def test_old_single_field_format_is_migrated(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        # Rewrite the manifest in the old (single source/source_url) format.
        old = {"manifest_version": 1, "data_version": "2026.08.11", "files": {}}
        for name, ent in manifest["files"].items():
            s0 = ent["sources"][0]
            old["files"][name] = {
                "source": s0["source"],
                "source_url": s0.get("source_url", ""),
                "last_updated": ent["last_updated"],
                "version": ent["version"],
                "md5": ent["md5"],
                "history": ent["history"],
            }
        (data_dir / "manifest.json").write_text(json.dumps(old, indent=2))

        result = self._run(data_dir, "2026-08-11")
        entry = result["files"][SINGLE_SOURCE_FILE]
        self.assertNotIn("source", entry)
        self.assertNotIn("source_url", entry)
        self.assertEqual(len(entry["sources"]), 1)
        self.assertEqual(entry["sources"][0]["source"], manifest["files"][SINGLE_SOURCE_FILE]["sources"][0]["source"])
        # data_version preserved (no content changed)
        self.assertEqual(result["data_version"], "2026.08.11")

    def test_md5_change_regardless_of_history_metadata(self):
        data_dir = self._make_data_dir({"stable.csv": "x"})
        first = self._run(data_dir, "2026-08-11")
        (data_dir / "stable.csv").write_text("xx")
        second = self._run(data_dir, "2026-08-11")
        self.assertEqual(second["files"]["stable.csv"]["version"], "2026-08-11")
        self.assertEqual(len(second["files"]["stable.csv"]["history"]), 1)
        self.assertEqual(
            second["files"]["stable.csv"]["history"][0]["md5"],
            first["files"]["stable.csv"]["md5"],
        )

    def test_empty_or_null_source_normalized_to_placeholder(self):
        norm = MODULE._normalize_sources([{"source": None}, {"source": ""}, {"source": "   "}])
        self.assertEqual(norm, [{"source": "Unknown - document me"}] * 3)

    def test_placeholder_sources_backfilled_from_seed_on_rerun(self):
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        # Simulate an older manifest that predates documented provenance.
        manifest["files"][SINGLE_SOURCE_FILE]["sources"] = [
            {"source": "Unknown - document me"}
        ]
        (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

        result = self._run(data_dir, "2026-08-11")
        sources = result["files"][SINGLE_SOURCE_FILE]["sources"]
        self.assertEqual(sources[0]["source"], MODULE.SOURCES[SINGLE_SOURCE_FILE][0]["source"])
        self.assertIn("source_url", sources[0])

    def test_hand_edited_sources_not_overwritten_by_backfill(self):
        # A real (non-placeholder) source must be preserved on rerun.
        data_dir = self._make_data_dir({SINGLE_SOURCE_FILE: "a"})
        manifest = self._run(data_dir, "2026-08-11")
        custom = {"source": "Custom documented source", "source_url": "https://example.com/x"}
        manifest["files"][SINGLE_SOURCE_FILE]["sources"] = [custom]
        (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

        result = self._run(data_dir, "2026-08-11")
        self.assertEqual(result["files"][SINGLE_SOURCE_FILE]["sources"], [custom])

    def test_date_argument_validation(self):
        self.assertEqual(MODULE._validated_iso_date("2026-08-11"), "2026-08-11")
        for bad in ("2026-13-45", "08-11-2026", "not-a-date", "2026-02-30", "", "20260811"):
            with self.assertRaises(Exception):
                MODULE._validated_iso_date(bad)


class GitTrackedTests(unittest.TestCase):
    def _make_git_collection(self, directory):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data_dir = root / directory
        data_dir.mkdir()
        (data_dir / SINGLE_SOURCE_FILE).write_text("a")
        (data_dir / "scratch.csv").write_text("b")
        subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
        subprocess.run(
            ["git", "-C", str(root), "add", f"{directory}/{SINGLE_SOURCE_FILE}"],
            check=True,
        )
        return data_dir

    def test_new_untracked_file_is_skipped_per_collection(self):
        data_dir = self._make_git_collection("resource_profiles")
        manifest_path = data_dir / "manifest.json"
        MODULE.update_manifest(data_dir, manifest_path, "2026-08-11")
        manifest = json.loads(manifest_path.read_text())
        self.assertIn(SINGLE_SOURCE_FILE, manifest["files"])
        self.assertNotIn("scratch.csv", manifest["files"])

    def test_include_untracked_restores_scan_all(self):
        data_dir = self._make_git_collection("existing_resource_groups")
        manifest_path = data_dir / "manifest.json"
        MODULE.update_manifest(
            data_dir, manifest_path, "2026-08-11", include_untracked=True
        )
        manifest = json.loads(manifest_path.read_text())
        self.assertIn("scratch.csv", manifest["files"])

    def test_missing_ignored_release_artifact_is_retained(self):
        data_dir = self._make_git_collection("data")
        manifest_path = data_dir / "manifest.json"
        (data_dir.parent / ".gitignore").write_text("/data/profiles.parquet\n")
        artifact = data_dir / "profiles.parquet"
        artifact.write_bytes(b"profiles")
        MODULE.update_manifest(data_dir, manifest_path, "2026-08-11", include_untracked=True)
        before = json.loads(manifest_path.read_text())
        artifact.unlink()
        MODULE.update_manifest(data_dir, manifest_path, "2026-08-12")
        after = json.loads(manifest_path.read_text())
        self.assertEqual(after["files"][artifact.name], before["files"][artifact.name])
        self.assertEqual(after["data_version"], before["data_version"])
        (data_dir / "scratch.csv").unlink()
        MODULE.update_manifest(data_dir, manifest_path, "2026-08-12")
        after = json.loads(manifest_path.read_text())
        self.assertNotIn("scratch.csv", after["files"])
        self.assertIn(artifact.name, after["files"])

    def test_manifested_untracked_file_remains_managed(self):
        data_dir = self._make_git_collection("data")
        manifest_path = data_dir / "manifest.json"
        MODULE.update_manifest(data_dir, manifest_path, "2026-08-11")
        subprocess.run(
            ["git", "-C", str(data_dir.parent), "rm", "--cached", "data/" + SINGLE_SOURCE_FILE],
            check=True,
            capture_output=True,
        )
        (data_dir / SINGLE_SOURCE_FILE).write_text("changed")
        MODULE.update_manifest(data_dir, manifest_path, "2026-08-12")
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["files"][SINGLE_SOURCE_FILE]["version"], "2026-08-12")


NOTE = {"what": ["Adds a zone_set column."], "why": "Support z90.", "action": "Filter it."}


class ChangeNoteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name) / "data"
        self.data_dir.mkdir()
        self.manifest_path = self.data_dir / "manifest.json"
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("a")
        MODULE.update_manifest(
            self.data_dir, self.manifest_path, "2026-08-11", require_notes=True
        )

    def _update(self, date_str, notes=None, **kwargs):
        MODULE.update_manifest(
            self.data_dir, self.manifest_path, date_str,
            notes=notes, require_notes=True, **kwargs,
        )
        return json.loads(self.manifest_path.read_text())["files"]

    def test_first_run_needs_no_notes(self):
        files = json.loads(self.manifest_path.read_text())["files"]
        self.assertNotIn("changes", files[SINGLE_SOURCE_FILE])

    def test_changed_file_without_note_writes_nothing(self):
        before = self.manifest_path.read_text()
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        (self.data_dir / "new.csv").write_text("n")
        with self.assertRaises(MODULE.MissingChangeNotes) as raised:
            self._update("2026-08-12")
        self.assertIn(f"{SINGLE_SOURCE_FILE}, new.csv", str(raised.exception))
        self.assertEqual(self.manifest_path.read_text(), before)

    def test_dry_run_reports_missing_notes_without_raising(self):
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        self._update("2026-08-12", dry_run=True)

    def test_note_is_stored_and_moves_to_history_with_its_version(self):
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        files = self._update("2026-08-12", {SINGLE_SOURCE_FILE: [NOTE]})
        self.assertEqual(files[SINGLE_SOURCE_FILE]["changes"], NOTE)

        (self.data_dir / SINGLE_SOURCE_FILE).write_text("c")
        later = {"what": "Rebuilt.", "why": "New source."}
        files = self._update("2026-08-13", {SINGLE_SOURCE_FILE: [later]})
        entry = files[SINGLE_SOURCE_FILE]
        self.assertEqual(entry["changes"], later)
        self.assertEqual(entry["history"][-1]["version"], "2026-08-12")
        self.assertEqual(entry["history"][-1]["changes"], NOTE)
        self.assertNotIn("changes", entry["history"][0])

    def test_version_note_backfills_an_earlier_version(self):
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        current = {"what": "Rebuilt.", "why": "New source."}
        backfill = dict(NOTE, version="2026-08-11")
        files = self._update(
            "2026-08-12", {SINGLE_SOURCE_FILE: [current, backfill]}
        )
        entry = files[SINGLE_SOURCE_FILE]
        self.assertEqual(entry["changes"], current)
        self.assertEqual(entry["history"][0]["changes"], NOTE)

    def test_one_note_covers_changes_recorded_on_the_same_day(self):
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        files = self._update("2026-08-12", {SINGLE_SOURCE_FILE: [NOTE]})
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("c")
        later = {"what": "Fixed the same-day build.", "why": "Bug."}
        files = self._update("2026-08-12", {SINGLE_SOURCE_FILE: [later]})
        entry = files[SINGLE_SOURCE_FILE]
        self.assertEqual(entry["history"][-1]["version"], "2026-08-12")
        self.assertEqual(entry["history"][-1]["changes"], later)
        self.assertEqual(entry["changes"], later)

    def test_note_on_unchanged_file_documents_its_current_version(self):
        files = self._update("2026-08-12", {SINGLE_SOURCE_FILE: [NOTE]})
        self.assertEqual(files[SINGLE_SOURCE_FILE]["changes"], NOTE)
        self.assertEqual(files[SINGLE_SOURCE_FILE]["version"], "2026-08-11")

    def test_notes_for_unknown_files_or_versions_are_errors(self):
        for notes, message in (
            ({"typo.csv": [NOTE]}, "not in this collection"),
            ({SINGLE_SOURCE_FILE: [dict(NOTE, version="1999-01-01")]}, "no manifest version"),
        ):
            with self.subTest(notes=notes):
                with self.assertRaisesRegex(MODULE.ChangeNoteError, message):
                    self._update("2026-08-12", notes)

    def test_cli_reads_notes_from_yaml(self):
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        notes_path = self.data_dir.parent / "notes.yml"
        notes_path.write_text(
            f"{SINGLE_SOURCE_FILE}:\n  what: Rebuilt.\n  why: New source.\n"
        )
        args = [
            "--data-dir", str(self.data_dir), "--manifest", str(self.manifest_path),
            "--date", "2026-08-12", "--notes", str(notes_path), "--include-untracked",
        ]
        MODULE.main(args)
        files = json.loads(self.manifest_path.read_text())["files"]
        self.assertEqual(
            files[SINGLE_SOURCE_FILE]["changes"], {"what": "Rebuilt.", "why": "New source."}
        )

    def test_cli_without_notes_stops_on_a_change(self):
        (self.data_dir / SINGLE_SOURCE_FILE).write_text("b")
        args = [
            "--data-dir", str(self.data_dir), "--manifest", str(self.manifest_path),
            "--date", "2026-08-12", "--include-untracked",
        ]
        with self.assertRaises(SystemExit) as raised:
            MODULE.main(args)
        self.assertIn("--notes", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
