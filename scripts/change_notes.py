"""Change notes for manifest file versions.

Every new version of a released data file should say what changed, why, and
what users need to do differently. The note is stored in the manifest entry
for that version under ``changes`` and moves into ``history`` with the rest of
the entry when the file changes again:

.. code-block:: json

    "changes": {
      "what": ["Adds a zone_set column with z134 and z90 rows."],
      "why": "PowerGenome cases can now use either ReEDS zone set.",
      "action": "Filter on zone_set before joining to generators."
    }

``what`` is a string or a list of strings (rendered as bullets), ``why`` is a
string, and ``action`` is optional. ``scripts/update_data_manifest.py`` reads
notes from a YAML file (``--notes``) and requires one for every file it adds
or changes. ``scripts/publish_zenodo.py`` prints the notes for every version
since the last release in the Zenodo description and refuses a production
release when one is missing.

A notes file maps file names to one note, or to a list of notes. A note can
name the manifest ``version`` it documents, which is how a version recorded
before notes existed gets one; changes recorded on the same day share a
version, and one note covers all of them. Without ``version`` a note documents
the version recorded by the current run (or the current version of an
unchanged file):

.. code-block:: yaml

    fuel_prices.parquet:
      what:
        - Adds a zone_set column; z90 regions are new.
      why: Support for the ReEDS z90 zone set.
      action: Filter on zone_set, or select regions from one zone set.
    plant_region_map.csv:
      - version: "2026-12-01"
        what: Assigns plants to z134 and z90 regions.
        why: ...
"""

from __future__ import annotations

import html
from pathlib import Path

import yaml

NOTE_FIELDS = ("what", "why", "action")
INPUT_FIELDS = (*NOTE_FIELDS, "version")


class ChangeNoteError(ValueError):
    """A change note or notes file is malformed."""


def _text(value, label: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChangeNoteError(f"{label}: '{field}' must be a non-empty string")
    return " ".join(value.split())


def normalize_note(raw, label: str) -> dict:
    """Validate a note and return it with only the stored fields.

    Raises :class:`ChangeNoteError` when ``what`` or ``why`` is missing or empty,
    ``action`` is empty, or the note has an unknown key.
    """
    if not isinstance(raw, dict):
        raise ChangeNoteError(f"{label}: a change note must be a mapping")
    unknown = sorted(set(raw) - set(INPUT_FIELDS))
    if unknown:
        raise ChangeNoteError(
            f"{label}: unknown key(s) {', '.join(unknown)}; "
            f"allowed: {', '.join(INPUT_FIELDS)}"
        )
    what = raw.get("what")
    if isinstance(what, list):
        if not what:
            raise ChangeNoteError(f"{label}: 'what' must not be an empty list")
        what = [_text(item, label, "what") for item in what]
    else:
        what = _text(what, label, "what")
    note = {"what": what, "why": _text(raw.get("why"), label, "why")}
    if raw.get("action") is not None:
        note["action"] = _text(raw.get("action"), label, "action")
    return note


def load_notes(path: Path) -> dict[str, list[dict]]:
    """Read a YAML notes file into ``{filename: [note, ...]}``.

    Each returned note keeps its optional ``version`` (as a string) beside the
    stored fields, so the caller can attach it to the right manifest version.
    """
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ChangeNoteError(f"{path}: not valid YAML ({exc})") from None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ChangeNoteError(f"{path}: must map file names to change notes")
    notes: dict[str, list[dict]] = {}
    for filename, value in raw.items():
        items = value if isinstance(value, list) else [value]
        if not items:
            raise ChangeNoteError(f"{path}: {filename} has an empty list of notes")
        parsed = []
        seen_versions = set()
        for index, item in enumerate(items):
            label = f"{path}: {filename}" + (f" [{index}]" if len(items) > 1 else "")
            note = normalize_note(item, label)
            version = item.get("version")
            if version is not None:
                # YAML reads an unquoted 2026-12-01 as a date; keep the ISO text.
                version = str(version).strip()
                note["version"] = version
            if version in seen_versions:
                raise ChangeNoteError(
                    f"{label}: more than one note for version {version or '(current)'}"
                )
            seen_versions.add(version)
            parsed.append(note)
        notes[str(filename)] = parsed
    return notes


def stored_note(note: dict) -> dict:
    """The fields of a note that are written to the manifest."""
    return {key: note[key] for key in NOTE_FIELDS if key in note}


def version_entries(info: dict) -> list[dict]:
    """A file's versions, oldest first: each history entry, then the current one."""
    return [*(info.get("history") or []), info]


def unreleased_versions(info: dict, released_md5: str | None) -> list[dict]:
    """Versions a release adds on top of the last released one, oldest first.

    For a file that was released before, these are the versions recorded after
    the one whose md5 was released. If that md5 is not in the file's history,
    only the current version counts. A file new to this release (``released_md5``
    is None) has only its current version.
    """
    entries = version_entries(info)
    if released_md5 is None:
        return entries[-1:]
    for index in range(len(entries) - 1, -1, -1):
        if entries[index].get("md5") == released_md5:
            return entries[index + 1 :]
    return entries[-1:]


def missing_change_notes(
    files: dict,
    added: list[str],
    updated: list[str],
    released_files: dict[str, dict] | None,
) -> list[str]:
    """``file (version)`` labels for unreleased versions that have no note."""
    released_files = released_files or {}
    missing = []
    for name in [*added, *updated]:
        released_md5 = (released_files.get(name) or {}).get("md5") if name in updated else None
        for entry in unreleased_versions(files[name], released_md5):
            if not entry.get("changes"):
                missing.append(f"{name} ({entry.get('version') or 'unknown version'})")
    return missing


def note_html(note: dict) -> str:
    """Render one stored note as HTML for the Zenodo description."""
    esc = html.escape
    what = note.get("what")
    if isinstance(what, list):
        what_html = "<ul>" + "".join(f"<li>{esc(item)}</li>" for item in what) + "</ul>"
    else:
        what_html = f" {esc(what or '')}"
    parts = [f"<strong>What changed:</strong>{what_html}"]
    parts.append(f"<br><strong>Why:</strong> {esc(note.get('why') or '')}")
    if note.get("action"):
        parts.append(f"<br><strong>What to do:</strong> {esc(note['action'])}")
    return "".join(parts)


def versions_html(entries: list[dict]) -> str:
    """Notes for a list of versions as a nested list; empty when none have notes."""
    items = []
    for entry in entries:
        note = entry.get("changes")
        version = html.escape(entry.get("version") or "unknown version")
        if note:
            items.append(f"<li>Version <code>{version}</code>: {note_html(note)}</li>")
        else:
            items.append(f"<li>Version <code>{version}</code>: <em>no change note.</em></li>")
    return "<ul>" + "".join(items) + "</ul>" if items else ""
