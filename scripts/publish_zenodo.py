#!/usr/bin/env python3
"""Publish PowerGenome-data data files listed in data/manifest.json to Zenodo.

Each data collection (section) in the manifest is published to its own Zenodo
deposit:

  * ``core``                     -- files under ``data/`` ("PowerGenome Input Data")
  * ``profiles``                 -- files under ``resource_profiles/`` (hourly
                                    generation profiles for new-build renewable
                                    resources; PowerGenome ``RESOURCE_GROUP_PROFILES``)
  * ``existing_resource_groups`` -- files under ``existing_resource_groups/``
                                    (resource group files for existing renewables;
                                    PowerGenome ``RESOURCE_GROUPS``)

The flat top-level ``files`` object in the core manifest is the core section;
each other collection keeps its own ``manifest.json`` at the top of its data
folder (``resource_profiles/manifest.json``,
``existing_resource_groups/manifest.json``). For backward compatibility, a
collection without a local manifest falls back to a top-level ``sections``
object in the core manifest. Sections with no files are skipped, so a deposit
is only created once a collection actually has data.

Each release is driven by its collection's manifest:
  * The Zenodo release version is that manifest's "data_version" with a
    sequential per-day suffix, e.g. "2026.08.24.v1", "2026.08.24.v2",
    so multiple releases on the same date get distinct version numbers.
    Every collection versions independently, so updating profiles does not
    bump the core deposit's version (and vice versa).
  * The Zenodo description is generated from the manifest: a change note
    listing files added, updated, and removed in this release, plus one
    file/version/last-updated/sources table per data element, using each
    file's own "version" key (the date that data element was last updated).
    Files are grouped by license.
  * Only files whose md5 changed since the last release are uploaded. The
    first release (no prior state) uploads all manifest files. Files
    previously released but no longer in the manifest are removed from the
    draft so Zenodo mirrors the manifest.
  * Before releasing, the script checks that a git tag is reachable from HEAD
    and that every Python script declared in each manifest file's "scripts"
    list (or named in its source descriptions, for undeclared files) is
    unchanged since that tag. The tag is recorded in the Zenodo description
    next to each script. Releases are blocked when the tag is missing, a
    script drifted, or a declared script path is not tracked, unless
    --allow-script-drift is passed.

Release state (per-section data_version, deposition id, per-file md5s, publish
status) is stored in .zenodo.json in the project root, under a "releases"
object at ``releases.<section>.environments.<sandbox|production>``. Flat collection
records and the legacy single-deposit "zenodo_release" object are migrated in
memory on load and written on the next normal state save. Both environments'
lineages are retained independently. .zenodo.json contains no secrets and
is safe to commit. If a draft was created but not yet published, the draft is
resumed on the next run instead of creating a duplicate.

Files missing a "license" or carrying only placeholder sources ("Unknown -
document me") are flagged: a warning in the sandbox, and a refusal in
production unless --allow-undocumented is passed.

Each file added or updated since the last release must have a change note
("changes": what changed, why, and what users need to do) on every manifest
version recorded since then, and each removed file a removal note. The notes
are listed under each file in the description's change list. Missing notes
are a warning in the sandbox and a refusal in production unless
--allow-missing-change-notes is passed. See scripts/change_notes.py.

Defaults to the Zenodo sandbox. Production requires --production or
USE_PRODUCTION=true. Publishing requires --publish; without it a draft is
created/updated and the draft URL is printed.

The API token is read from the environment: ZENODO_SANDBOX_API_KEY for the
sandbox and ZENODO_API_KEY for production. Tokens may be loaded from a local
dotenv file (default .env) via --dotenv-path.

By default all collections with files are released on every run; pass one or
more --collection <name> flags (core, profiles, existing_resource_groups) to
limit the run to specific deposits.
"""

import argparse
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from change_notes import (
    missing_change_notes,
    unreleased_versions,
    version_entries,
    versions_html,
)

try:
    import requests
except ImportError:  # pragma: no cover - depends on environment
    sys.exit("This script requires the 'requests' package: pip install requests")

try:
    import markdown
except ImportError:  # pragma: no cover - depends on environment
    markdown = None

SANDBOX_BASE = "https://sandbox.zenodo.org/api"
PRODUCTION_BASE = "https://zenodo.org/api"
MAX_FILES = 100
MAX_TOTAL_BYTES = 50 * 1024 * 1024 * 1024
PROJECT_ROOT = None
STATE_PATH = None

# HTTP status codes that indicate a transient server/proxy problem worth
# retrying (mirrors PUDL's zenodo_data_release.py).
RETRYABLE_STATUS_CODES = {
    408,  # Request Timeout
    500,  # Internal Server Error
    502,  # Bad Gateway
    503,  # Service Unavailable
    504,  # Gateway Timeout
    520,  # Web server returned an unknown error (proxy)
    522,  # Connection timed out (proxy)
    524,  # A timeout occurred (proxy)
}

# As of 01/2026 Zenodo rejects Python requests with no custom user agent.
# Identify this project so Zenodo can see where the requests originate.
USER_AGENT = (
    "PowerGenome-data/publish_zenodo.py (https://github.com/gschivley/PowerGenome-data)"
)

# Each collection's manifest is uploaded into its own deposit alongside the data
# files, so a download carries per-file provenance (data version, license,
# upstream sources) with it instead of only living in git. PowerGenome's
# ``download_zenodo`` reads this copy first and falls back to GitHub when the
# deposit predates it.
MANIFEST_FILENAME = "manifest.json"

# One Zenodo deposit per data collection (manifest section). ``data_dir`` is
# relative to the repo root. Files are uploaded to the deposit bucket with
# their plain filenames (Zenodo's bucket API only supports flat filenames, no
# subdirectories); because each collection has its own deposit, filenames can
# never collide across collections.
COLLECTIONS = {
    "core": {
        "data_dir": "data",
        "title": "PowerGenome Input Data",
    },
    "profiles": {
        "data_dir": "resource_profiles",
        "title": "PowerGenome Renewable Resource Profiles",
    },
    "existing_resource_groups": {
        "data_dir": "existing_resource_groups",
        "title": "PowerGenome Existing Renewable Resource Groups",
    },
}
CORE_SECTION = "core"


def log(msg: str) -> None:
    print(f"[zenodo] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Environment / helpers
# ---------------------------------------------------------------------------


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_base(use_production: bool) -> str:
    override = os.getenv("ZENODO_BASE")
    if override:
        return override.rstrip("/")
    return PRODUCTION_BASE if use_production else SANDBOX_BASE


def load_token(use_production: bool) -> str:
    if use_production:
        token = os.getenv("ZENODO_API_KEY")
        if not token:
            sys.exit(
                "A production token is required. Set ZENODO_API_KEY in the "
                "environment or a local .env file (see --dotenv-path)."
            )
        return token
    token = os.getenv("ZENODO_SANDBOX_API_KEY")
    if not token:
        sys.exit(
            "A sandbox token is required. Set ZENODO_SANDBOX_API_KEY in the "
            "environment or a local .env file (see --dotenv-path)."
        )
    return token


def md5_for_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_user_name() -> str:
    try:
        return subprocess.check_output(
            ["git", "config", "user.name"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Manifest + state
# ---------------------------------------------------------------------------


def _validate_manifest(manifest: dict, manifest_path: Path) -> None:
    if "data_version" not in manifest or not isinstance(manifest.get("files"), dict):
        sys.exit(
            f"Manifest {manifest_path} must have 'data_version' and a 'files' object."
        )
    sections = manifest.get("sections")
    if sections is not None:
        if not isinstance(sections, dict):
            sys.exit(f"Manifest {manifest_path}: 'sections' must be an object.")
        for name, section in sections.items():
            if name not in COLLECTIONS:
                sys.exit(
                    f"Manifest {manifest_path}: unknown section {name!r}; "
                    f"known sections: {', '.join(sorted(COLLECTIONS))}."
                )
            if not isinstance(section, dict) or not isinstance(
                section.get("files"), dict
            ):
                sys.exit(
                    f"Manifest {manifest_path}: section {name!r} must be an object "
                    "with a 'files' object."
                )


def load_manifest(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest(manifest, manifest_path)
    return manifest


def collection_manifest_path(
    project_root: Path, section: str, flag_manifest: Path
) -> Path:
    """Manifest path for one collection.

    The core collection uses the ``--manifest`` flag (default
    ``data/manifest.json``). Every other collection has its own
    ``manifest.json`` at the top of its data folder.
    """
    if section == CORE_SECTION:
        return flag_manifest
    return project_root / COLLECTIONS[section]["data_dir"] / "manifest.json"


def resolve_flag_manifest(args, project_root: Path) -> Path:
    """Absolute path to the ``--manifest`` file (the core collection's)."""
    flag_manifest = Path(args.manifest).expanduser()
    if not flag_manifest.is_absolute():
        flag_manifest = project_root / flag_manifest
    return flag_manifest


def load_manifests(args, project_root: Path) -> dict[str, dict]:
    """Per-collection manifests: ``{section: {"data_version", "files"}}``.

    Reads ``<folder>/manifest.json`` for each collection. As a fallback for
    the older single-file layout, a collection without a local manifest is
    populated from ``sections.<name>`` in the core manifest.
    """
    flag_manifest = resolve_flag_manifest(args, project_root)
    core = load_manifest(flag_manifest)

    manifests = {CORE_SECTION: core}
    for name in COLLECTIONS:
        if name == CORE_SECTION:
            continue
        local = collection_manifest_path(project_root, name, flag_manifest)
        if local.exists():
            manifests[name] = load_manifest(local)
        else:
            section = (core.get("sections") or {}).get(name) or {}
            manifests[name] = {
                "data_version": core["data_version"],
                "files": section.get("files") or {},
            }
    return manifests


def load_state() -> dict:
    if STATE_PATH.exists():
        return normalize_release_state(
            json.loads(STATE_PATH.read_text(encoding="utf-8"))
        )
    return {}


def normalize_release_state(state: dict) -> dict:
    """Copy state into the environment layout without changing release payloads.

    Validate every collection before any remote mutation, including unselected
    collections: an ambiguous record must never silently start a new lineage.
    Collection records take precedence over the legacy core fallback.
    """

    def invalid(path: str) -> None:
        sys.exit(
            f"Invalid Zenodo release state at {path}. Expected release records under "
            "releases.<section>.environments.<sandbox|production> with matching "
            "environment fields (legacy flat records default to sandbox). "
            "Repair .zenodo.json before releasing; no remote changes were made."
        )

    if not isinstance(state, dict):
        invalid("root")
    releases = state.get("releases", {})
    if not isinstance(releases, dict):
        invalid("releases")
    releases = dict(releases)
    if CORE_SECTION not in releases and "zenodo_release" in state:
        releases[CORE_SECTION] = state["zenodo_release"]

    normalized = {}
    for section, record in releases.items():
        path = f"releases.{section}"
        if not isinstance(record, dict):
            invalid(path)
        if "environments" in record:
            # Mixing flat fields with the new container is ambiguous.
            if set(record) != {"environments"}:
                invalid(path)
            environments = record["environments"]
            if not isinstance(environments, dict):
                invalid(f"{path}.environments")
        elif record:
            environment = record.get("environment", "sandbox")
            if environment not in ("sandbox", "production"):
                invalid(f"{path}.environment")
            environments = {environment: record}
        else:
            environments = {}
        for environment, payload in environments.items():
            if (
                environment not in ("sandbox", "production")
                or not isinstance(payload, dict)
                or payload.get("environment", environment) != environment
                or "environments" in payload
            ):
                invalid(f"{path}.environments.{environment}")
        normalized[section] = {
            "environments": {
                environment: dict(payload)
                for environment, payload in environments.items()
            }
        }
    result = dict(state)
    result.pop("zenodo_release", None)
    result["releases"] = normalized
    return result


def section_release(state: dict, section: str, environment: str = "sandbox") -> dict:
    """Return only the target environment's release, accepting historical layouts."""
    if environment not in ("sandbox", "production"):
        sys.exit(f"Unknown Zenodo environment: {environment}")
    releases = normalize_release_state(state)["releases"]
    return releases.get(section, {}).get("environments", {}).get(environment, {})


def section_metadata(state: dict, section: str) -> dict:
    """Zenodo metadata for one collection: shared top-level defaults with
    per-section overrides from ``metadata.sections.<section>``."""
    project_metadata = state.get("metadata", {}) if isinstance(state, dict) else {}
    if not isinstance(project_metadata, dict):
        project_metadata = {}
    overrides = {}
    sections = project_metadata.get("sections")
    if isinstance(sections, dict) and isinstance(sections.get(section), dict):
        overrides = sections[section]
    merged = {k: v for k, v in project_metadata.items() if k != "sections"}
    merged.update(overrides)
    # Title/description/version are per-deposit and regenerated every release;
    # a stray value in shared metadata (legacy state, hand edits) must not leak
    # into another deposit. An explicit per-section override still wins.
    for per_release_field in ("title", "description", "version"):
        if per_release_field not in overrides:
            merged.pop(per_release_field, None)
    return merged


def default_creators() -> list[dict]:
    name = git_user_name()
    if not name:
        sys.exit(
            "No creators configured. Add a 'creators' list to .zenodo.json "
            "(see .zenodo.json metadata format) or set git user.name."
        )
    parts = name.split()
    last = parts[-1]
    first = " ".join(parts[:-1])
    return [{"name": f"{last}, {first}"}]


# ---------------------------------------------------------------------------
# Description generation from the manifest
# ---------------------------------------------------------------------------

LICENSE_LABELS = {
    "cc-zero": "CC0 (public domain dedication)",
    "cc-by-4.0": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "public-domain": "Public domain (U.S. government)",
}


def describe_file(
    filename: str,
    info: dict,
    note: str | None = None,
    scripts: list[str] | None = None,
    code_tag: str | None = None,
    changed_scripts: set[str] | None = None,
) -> str:
    esc = html.escape
    sources = info.get("sources") or []
    source_items = []
    for source in sources:
        text = esc(source.get("source") or "")
        url = source.get("source_url")
        if url:
            source_items.append(
                f'<li><strong>Source:</strong> <a href="{esc(url)}">{esc(url)}</a> &mdash; {text}</li>'
            )
        else:
            source_items.append(f"<li><strong>Source:</strong> {text}</li>")
    sources_html = (
        "<ul>" + "".join(source_items) + "</ul>"
        if source_items
        else "<em>No source documented.</em>"
    )
    license_key = info.get("license") or ""
    license_label = (
        LICENSE_LABELS.get(license_key) or esc(license_key) or "Not specified"
    )
    note_html = f"<p><strong>Note:</strong> {esc(note)}</p>" if note else ""
    script_rows = ""
    if scripts:
        items = []
        for script in scripts:
            label = f"<code>{esc(script)}</code>"
            if code_tag:
                label += f" @ <code>{esc(code_tag)}</code>"
            if changed_scripts and script in changed_scripts:
                label += " <strong>(changed since tag)</strong>"
            items.append(f"<li>{label}</li>")
        script_rows = (
            "<tr><th>Scripts</th><td><ul>" + "".join(items) + "</ul></td></tr>"
        )
    version = info.get("version") or "Unknown"
    last_updated = info.get("last_updated") or "Unknown"
    # In the current manifest schema version == last_updated; only show the
    # row when they diverge so the table doesn't repeat itself.
    updated_row = (
        f"<tr><th>Last updated</th><td>{esc(last_updated)}</td></tr>"
        if last_updated != version
        else ""
    )
    return (
        f"<h3><code>{esc(filename)}</code></h3>"
        f"<table>"
        f"<tr><th>Data element version</th><td>{esc(version)}</td></tr>"
        f"{updated_row}"
        f"<tr><th>md5</th><td><code>{esc(info.get('md5') or 'Unknown')}</code></td></tr>"
        f"<tr><th>License</th><td>{esc(license_label)}</td></tr>"
        f"{script_rows}"
        f"</table>"
        f"{note_html}{sources_html}"
    )


def manifest_meta_hash(
    manifest: dict, readme_html: str = "", provenance: dict | None = None
) -> str:
    """Stable hash of all description-relevant collection metadata."""
    relevant = {
        "files": {
            name: {
                key: info.get(key)
                for key in (
                    "version",
                    "last_updated",
                    "license",
                    "sources",
                    "scripts",
                    "md5",
                )
            }
            for name, info in manifest["files"].items()
        },
        "readme_html": readme_html,
        "code_tag": (provenance or {}).get("tag"),
        "scripts": {
            script: info.get("changed")
            for script, info in (provenance or {}).get("scripts", {}).items()
        },
    }
    # Change notes are in the description too. Add the key only when some file
    # has a note, so manifests from before notes existed keep their earlier hash.
    notes = {
        name: [entry.get("changes") for entry in version_entries(info)]
        for name, info in manifest["files"].items()
        if any(entry.get("changes") for entry in version_entries(info))
    }
    if notes:
        relevant["changes"] = notes
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def normalize_released_files(raw: dict) -> dict[str, dict]:
    """Normalize legacy md5-only state to full per-file release entries."""
    return {
        name: dict(value) if isinstance(value, dict) else {"md5": value}
        for name, value in (raw or {}).items()
    }


def readme_to_html(data_dir: Path) -> str:
    """Render a collection's ``README.md`` as HTML for the Zenodo description.

    Returns ``""`` when the collection has no README. The rendered HTML is the
    descriptive body of the record, shown below the file-change note.
    """
    readme_path = data_dir / "README.md"
    if not readme_path.is_file():
        return ""
    if markdown is None:
        return f"<pre>{html.escape(readme_path.read_text(encoding='utf-8'))}</pre>"
    return markdown.markdown(
        readme_path.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "sane_lists"],
    )


def undocumented_files(manifest_files: dict) -> list[str]:
    """Files missing a license or carrying only placeholder sources."""
    bad = []
    for name, info in sorted(manifest_files.items()):
        if not info.get("license"):
            bad.append(name)
            continue
        sources = info.get("sources") or []
        if not sources or all(
            not str(s.get("source", "")).strip()
            or str(s.get("source", "")).strip() == "Unknown - document me"
            for s in sources
        ):
            bad.append(name)
    return bad


def release_missing_notes(
    files: dict,
    added: list[str],
    updated: list[str],
    removed: list[str],
    initial: bool,
    released_files: dict[str, dict] | None,
    removal_notes: dict[str, str] | None,
) -> list[str]:
    """Changes in a release that have no note, as readable labels.

    Added and updated files need a ``changes`` note on every version recorded
    since the last release; removed files need a removal note. The first
    release of a collection needs none.
    """
    if initial:
        return []
    missing = missing_change_notes(files, added, updated, released_files)
    missing += [
        f"{name} (removed)" for name in removed if not (removal_notes or {}).get(name)
    ]
    return missing


def licensing_paragraph(files: dict) -> str:
    """CC0 compilation preamble + files grouped by their per-file license."""
    esc = html.escape
    groups: dict[str, list[str]] = {}
    for name, info in sorted(files.items()):
        groups.setdefault(info.get("license") or "", []).append(name)
    parts = []
    for key in sorted(groups, key=lambda k: (not k, k)):
        label = LICENSE_LABELS.get(key) or key or "Not specified"
        names = ", ".join(f"<code>{esc(n)}</code>" for n in groups[key])
        parts.append(f"<p><strong>{esc(label)}:</strong> {names}.</p>")
    return (
        "<p><strong>Licensing:</strong> this compilation as a whole is released under "
        "Creative Commons Zero (CC0, public domain dedication). Because the files "
        "assemble public data from a variety of sources, each file retains the "
        "license of its underlying source. Files grouped by license:</p>"
        + "".join(parts)
    )


def previous_released_version(info: dict, released_md5: str | None) -> str | None:
    """Version of a manifest file that was last released.

    The manifest history can hold versions that were never published, so
    prefer the history entry whose md5 matches the released file. Fall back
    to the most recent history entry when the released md5 is unknown or not
    in the history.
    """
    history = info.get("history") or []
    if released_md5:
        for entry in reversed(history):
            if entry.get("md5") == released_md5:
                return entry.get("version")
    return history[-1].get("version") if history else None


def build_description(
    manifest: dict,
    section: str,
    files: dict,
    added: list[str],
    updated: list[str],
    removed: list[str],
    initial: bool,
    readme_html: str = "",
    removed_details: dict[str, dict] | None = None,
    removal_notes: dict[str, str] | None = None,
    provenance: dict | None = None,
    released_files: dict[str, dict] | None = None,
) -> str:
    data_version = manifest["data_version"]
    title = COLLECTIONS[section]["title"]
    esc = html.escape
    removed_details = removed_details or {}
    removal_notes = removal_notes or {}
    provenance = provenance or {}
    code_tag = provenance.get("tag")
    changed_scripts = {
        script
        for script, info in provenance.get("scripts", {}).items()
        if info.get("changed")
    }

    def names_html(names: list[str]) -> str:
        return "".join(f"<li><code>{esc(name)}</code></li>" for name in names)

    if initial:
        change_note = (
            f"<p>This is the <strong>initial release</strong> of this dataset. "
            f"All {len(files)} files are new in this version.</p>"
        )
    else:
        changes_html = []
        if added:
            added_items = [
                f"<li><code>{esc(name)}</code>"
                f"{versions_html(unreleased_versions(files[name], None))}</li>"
                for name in added
            ]
            changes_html.append(
                "<p><strong>Files added in this release:</strong></p><ul>"
                + "".join(added_items)
                + "</ul>"
            )
        if updated:
            updated_items = []
            for name in updated:
                info = files[name]
                released_md5 = (released_files or {}).get(name, {}).get("md5")
                previous = previous_released_version(info, released_md5)
                suffix = (
                    f" ({esc(previous)} &rarr; {esc(info.get('version') or 'Unknown')})"
                    if previous
                    else ""
                )
                notes = versions_html(unreleased_versions(info, released_md5))
                updated_items.append(f"<li><code>{esc(name)}</code>{suffix}{notes}</li>")
            changes_html.append(
                "<p><strong>Files updated in this release:</strong></p><ul>"
                + "".join(updated_items)
                + "</ul>"
            )
        if removed:
            changes_html.append(
                f"<p><strong>Files removed in this release:</strong></p><ul>{names_html(removed)}</ul>"
            )
        change_note = (
            "".join(changes_html) or "<p><em>No file changes in this release.</em></p>"
        )

    drift_note = ""
    if changed_scripts:
        drift_note = (
            "<p><strong>Note:</strong> the following scripts have changed since "
            f"code tag <code>{esc(code_tag)}</code> and were used to build this "
            "release: "
            + ", ".join(f"<code>{esc(s)}</code>" for s in sorted(changed_scripts))
            + ".</p>"
        )

    missing_scripts = {
        path
        for paths in (provenance.get("missing") or {}).values()
        for path in paths
    }
    missing_note = ""
    if missing_scripts:
        missing_note = (
            "<p><strong>Note:</strong> these declared script paths were not found "
            "in the repository, so their version could not be verified: "
            + ", ".join(f"<code>{esc(s)}</code>" for s in sorted(missing_scripts))
            + ".</p>"
        )

    file_sections = "\n".join(
        describe_file(
            filename,
            info,
            scripts=provenance.get("files", {}).get(filename),
            code_tag=code_tag,
            changed_scripts=changed_scripts,
        )
        for filename, info in sorted(files.items())
    )
    removed_sections = "\n".join(
        describe_file(name, removed_details.get(name, {}), removal_notes.get(name))
        for name in removed
    )
    removed_block = (
        "<p><strong>Removed files, last released state:</strong></p>" + removed_sections
        if removed_sections
        else ""
    )

    code_note = (
        f" and code tag <code>{esc(code_tag)}</code>" if code_tag else ""
    )
    return (
        f"<p>{esc(title)}: PowerGenome input data assembled from public sources. "
        "This release corresponds to a PowerGenome-data manifest at data version "
        f"<code>{esc(data_version)}</code>{code_note}.</p>"
        f"{change_note}"
        f"{drift_note}"
        f"{missing_note}"
        f"{readme_html}"
        f"{licensing_paragraph(files)}"
        f"{removed_block}"
        "<p>Each data element's own version key records when that element was "
        "last updated; the per-file sources below document where it came from.</p>"
        f"{file_sections}"
    )


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------


def make_session(token: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "User-Agent": USER_AGENT,
        }
    )
    return session


def retry_request(
    session: requests.Session,
    method: str,
    url: str,
    *,
    max_tries: int = 6,
    request_timeout: float | None = None,
    retry_delay: float = 1.0,
    data_factory: Callable[[], BinaryIO] | None = None,
    **kwargs,
) -> requests.Response:
    """Retry a request with exponential backoff.

    Retries transient failures: connection errors, timeouts, and the HTTP
    status codes in ``RETRYABLE_STATUS_CODES``. ``data_factory`` yields a
    fresh binary stream for each attempt (used for uploads, where a failed
    attempt may have consumed part of the stream and the handle cannot be
    rewound). When ``request_timeout`` is None the timeout grows
    exponentially (``2**attempt`` seconds). The wait between attempts is
    ``retry_delay * 2**attempt`` seconds.
    """
    response: requests.Response | None = None
    for attempt in range(1, max_tries + 1):
        attempt_kwargs = dict(kwargs)
        payload: BinaryIO | None = None
        timeout_value = request_timeout if request_timeout is not None else 2**attempt
        try:
            if data_factory:
                payload = data_factory()
                attempt_kwargs["data"] = payload
            response = session.request(
                method=method,
                url=url,
                timeout=timeout_value,
                **attempt_kwargs,
            )
            if response.status_code in RETRYABLE_STATUS_CODES:
                raise requests.HTTPError(
                    f"Retryable status {response.status_code} from {url}",
                    response=response,
                )
            return response
        except (requests.RequestException, OSError) as exc:
            if attempt == max_tries:
                raise
            wait = retry_delay * 2**attempt
            log(
                f"request {method} {url} failed (attempt {attempt}/{max_tries}): "
                f"{exc}; retrying in {wait:.0f}s"
            )
            time.sleep(wait)
        finally:
            if payload:
                payload.close()
    if response is None:
        raise RuntimeError(
            f"Failed to complete request to {url} after {max_tries} tries"
        )
    return response


def raise_for_status(response: requests.Response, action: str) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text.strip()
        raise SystemExit(
            f"{action} failed with HTTP {response.status_code}: {detail}"
        ) from exc


def next_release_version(
    session: requests.Session,
    base_url: str,
    data_version: str,
    conceptrecid,
    local_versions: list[str] | None = None,
) -> str:
    """Return the Zenodo version string for a release of ``data_version``.

    The base is the manifest data_version (e.g. "2026.08.14") with a
    sequential per-day suffix so multiple releases on the same date never
    share a version number (e.g. "2026.08.14.v1", "2026.08.14.v2", ...).
    The suffix is one more than the larger of two counts, each counting the
    releases that already carry this data_version (bare or ``.vN``-suffixed):
    the versions published on Zenodo for this concept (via the
    eventually-consistent records search) and the release versions recorded
    locally in ``releases.<section>.environments.<environment>.versions``. The local
    history closes the window where a fast follow-up release would not yet be
    indexed by Zenodo's search, preventing two releases from reusing a
    suffix. A brand-new deposition (no concept yet) gets ".v1".
    """

    def matches(version: str) -> bool:
        return version == data_version or version.startswith(f"{data_version}.")

    local_count = sum(1 for v in (local_versions or []) if matches(v))
    remote_count = 0
    if conceptrecid:
        query = urllib.parse.quote(f'conceptrecid:"{conceptrecid}"')
        response = retry_request(
            session,
            "GET",
            f"{base_url}/records/?q={query}&all_versions=true&size=100",
            request_timeout=120,
        )
        raise_for_status(response, "Listing published versions")
        for hit in response.json().get("hits", {}).get("hits", []):
            version = (hit.get("metadata") or {}).get("version")
            if version and matches(version):
                remote_count += 1
    return f"{data_version}.v{max(local_count, remote_count) + 1}"


def create_deposition(session: requests.Session, base_url: str) -> dict:
    response = retry_request(
        session,
        "POST",
        f"{base_url}/deposit/depositions",
        json={},
        headers={"Content-Type": "application/json"},
        request_timeout=120,
    )
    raise_for_status(response, "Creating deposition")
    return response.json()


def get_deposition(
    session: requests.Session, base_url: str, deposition_id: str
) -> dict:
    response = retry_request(
        session,
        "GET",
        f"{base_url}/deposit/depositions/{deposition_id}",
        request_timeout=120,
    )
    raise_for_status(response, f"Fetching deposition {deposition_id}")
    return response.json()


def create_new_version(session: requests.Session, base_url: str, record: str) -> dict:
    response = retry_request(
        session,
        "POST",
        f"{base_url}/deposit/depositions/{record}/actions/newversion",
        request_timeout=120,
    )
    raise_for_status(response, "Creating new version draft")
    payload = response.json()
    draft_url = payload.get("links", {}).get("latest_draft")
    if draft_url:
        draft_response = retry_request(session, "GET", draft_url, request_timeout=120)
        raise_for_status(draft_response, "Fetching new draft deposition")
        return draft_response.json()
    return payload


def upload_file(
    session: requests.Session,
    bucket_url: str,
    path: Path,
    key: str | None = None,
    retries: int = 3,
    retry_delay: float = 5.0,
) -> dict:
    checksum = md5_for_file(path)
    # Zenodo's bucket API only supports flat filenames. URL-encode the name so
    # spaces / special characters survive the PUT path.
    key = urllib.parse.quote(key or path.name)
    url = f"{bucket_url}/{key}"
    if path.stat().st_size == 0:
        raise ValueError(f"Upload source for {path.name} has zero bytes")
    response = retry_request(
        session,
        "PUT",
        url,
        max_tries=retries + 1,
        request_timeout=3600,
        retry_delay=retry_delay,
        data_factory=lambda: path.open("rb"),
    )
    raise_for_status(response, f"Uploading {key}")

    payload = response.json()
    remote_checksum = payload.get("checksum", "")
    if remote_checksum.startswith("md5:"):
        remote_checksum = remote_checksum.split(":", 1)[1]
    if remote_checksum and remote_checksum != checksum:
        raise SystemExit(
            f"Checksum mismatch for {path.name}: local {checksum}, remote {payload.get('checksum')}"
        )
    return {
        "filename": path.name,
        "local_md5": checksum,
        "remote_checksum": payload.get("checksum"),
        "response": payload,
    }


def delete_file(session: requests.Session, file_url: str, filename: str) -> None:
    response = retry_request(session, "DELETE", file_url, request_timeout=120)
    raise_for_status(response, f"Deleting {filename} from draft")


def set_metadata(
    session: requests.Session, base_url: str, deposition_id: str, metadata: dict
) -> dict:
    response = retry_request(
        session,
        "PUT",
        f"{base_url}/deposit/depositions/{deposition_id}",
        json={"metadata": metadata},
        headers={"Content-Type": "application/json"},
        request_timeout=120,
    )
    raise_for_status(response, "Updating metadata")
    return response.json()


def publish_deposition(
    session: requests.Session, base_url: str, deposition_id: str
) -> dict:
    response = retry_request(
        session,
        "POST",
        f"{base_url}/deposit/depositions/{deposition_id}/actions/publish",
        request_timeout=120,
    )
    # The publish action isn't safely retriable: if a request times out after
    # Zenodo already processed it server-side, a retried POST to the same
    # actions/publish URL 404s, since a deposition that's already published no
    # longer has a pending publish action -- even though the publish itself
    # succeeded. Rather than fail on that specific 404, check whether the
    # deposition is actually already published before giving up.
    if response.status_code == 404:
        log(
            f"publish action for {deposition_id} returned 404 -- an earlier "
            "attempt's response may have been lost (e.g. to a timeout) after "
            "the publish actually succeeded. Checking current deposition state..."
        )
        deposition = get_deposition(session, base_url, deposition_id)
        if deposition.get("submitted"):
            return deposition
    raise_for_status(response, "Publishing deposition")
    return response.json()


def pre_reserved_doi(payload: dict) -> str | None:
    return payload.get("metadata", {}).get("prereserve_doi", {}).get("doi")


def draft_page_url(base_url: str, deposition_id: str) -> str:
    host = (
        "https://zenodo.org"
        if base_url == PRODUCTION_BASE
        else "https://sandbox.zenodo.org"
    )
    return f"{host}/deposit/{deposition_id}"


def existing_draft_files(
    session: requests.Session, deposition: dict
) -> dict[str, tuple[str, str]]:
    """Map of filename -> (file id, md5) for files already present in a draft.

    The current Zenodo deposit-files API removes a file by its internal ``id``
    (a UUID present in each file object); deleting by filename returns 500.
    A filename fallback is kept for API variants without an explicit ``id``.
    """
    response = retry_request(
        session, "GET", deposition["links"]["files"], request_timeout=120
    )
    raise_for_status(response, "Listing draft files")
    mapping: dict[str, tuple[str, str]] = {}
    for item in response.json():
        name = item.get("key") or item.get("filename")
        file_id = item.get("id") or name
        checksum = item.get("checksum", "")
        if checksum.startswith("md5:"):
            checksum = checksum.split(":", 1)[1]
        mapping[name] = (file_id, checksum)
    return mapping


# ---------------------------------------------------------------------------
# Release logic
# ---------------------------------------------------------------------------


def validate_constraints(files_by_name: dict[str, Path]) -> None:
    total_bytes = sum(path.stat().st_size for path in files_by_name.values())
    if len(files_by_name) > MAX_FILES:
        sys.exit(
            f"Zenodo allows at most {MAX_FILES} files per record; manifest has {len(files_by_name)}."
        )
    if total_bytes > MAX_TOTAL_BYTES:
        sys.exit(
            f"Zenodo allows at most 50 GB per record; total is {total_bytes / 1e9:.1f} GB."
        )


def uncommitted_release_files(
    manifest_files: dict,
    data_dir: Path,
    manifest_path: Path | None = None,
) -> list[str]:
    """Report release files (including the shipped manifest) that differ from HEAD."""
    paths = [data_dir / name for name in manifest_files]
    dirty = []
    try:
        if manifest_path is not None:
            # git status omits ignored files and fails for paths outside the repo.
            tracked = subprocess.run(
                [
                    "git",
                    "--literal-pathspecs",
                    "ls-files",
                    "--error-unmatch",
                    "--",
                    str(manifest_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if tracked.returncode == 0:
                paths.append(manifest_path)
            else:
                dirty.append(f"?? {manifest_path}")
        out = subprocess.check_output(
            ["git", "--literal-pathspecs", "status", "--porcelain", "--"]
            + [str(p) for p in paths],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return dirty
    return dirty + [line for line in out.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Script provenance (git tag checks)
# ---------------------------------------------------------------------------

SCRIPT_TOKEN_RE = re.compile(r"[\w./-]+")


def _source_texts(info: dict) -> list[str]:
    """Prose strings from a manifest file entry that may name scripts."""
    texts = []
    for source in info.get("sources") or []:
        if isinstance(source, dict):
            text = source.get("source")
            if text:
                texts.append(str(text))
    if not texts and info.get("source"):
        texts.append(str(info["source"]))
    return texts


def _tracked_python_files(project_root: Path) -> list[Path]:
    """Repo-relative paths of all tracked ``.py`` files."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [Path(line) for line in out.splitlines() if line.strip().endswith(".py")]


def _script_tokens(text: str) -> list[str]:
    """Candidate script/path tokens in prose.

    Only tokens that look like a ``.py`` file or a path (contains ``/``) are
    returned; URL fragments are ignored.
    """
    tokens = []
    for token in SCRIPT_TOKEN_RE.findall(text):
        token = token.rstrip(".,;:()[]\"'")
        if not token:
            continue
        if "://" in token or token.startswith("http"):
            continue
        if token.endswith(".py") or "/" in token:
            tokens.append(token)
    return tokens


def _is_test_script(path: str) -> bool:
    """True for test/helper files that are not data-generation scripts."""
    p = Path(path)
    return (
        "tests" in p.parts
        or p.name.startswith("test_")
        or p.name == "conftest.py"
    )


def _resolve_script_token(
    token: str, tracked: list[Path], by_basename: dict[str, list[str]]
) -> list[str]:
    """Resolve a prose token to tracked repo-relative script paths.

    Returns ``[]`` when the token does not clearly name a tracked script. A
    bare basename must be unambiguous; a path-like token may name a file or a
    directory (in which case all tracked scripts under it are returned, minus
    test files).
    """
    if token.startswith("./"):
        token = token[2:]
    if token.endswith(".py"):
        if "/" in token:
            return [token] if token in {str(p) for p in tracked} else []
        matches = by_basename.get(Path(token).name, [])
        return matches if len(matches) == 1 else []
    if "/" in token:
        prefix = token.rstrip("/") + "/"
        return sorted(
            str(p)
            for p in tracked
            if str(p).startswith(prefix) and not _is_test_script(str(p))
        )
    return []


def _declared_scripts(info: dict) -> list[str]:
    """Repo-relative script paths explicitly declared on a manifest entry.

    The ``scripts`` field is the authoritative provenance source; an absent or
    empty list means the entry has not been declared and prose is used instead.
    """
    raw = info.get("scripts")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item).strip()
        if text.startswith("./"):
            text = text[2:]
        if text and text not in out:
            out.append(text)
    return out


def _resolve_declared_script(
    token: str, tracked: list[Path], by_basename: dict[str, list[str]]
) -> list[str]:
    """Resolve a declared script path to tracked repo-relative paths.

    An exact tracked path wins; otherwise a bare basename is accepted when it is
    unambiguous. A declaration that matches nothing is left unresolved so the
    caller can report it rather than silently skipping the check.
    """
    tracked_set = {str(p) for p in tracked}
    if token in tracked_set:
        return [token]
    if "/" not in token:
        matches = by_basename.get(Path(token).name, [])
        if len(matches) == 1:
            return matches
    return []


def unresolved_declared_scripts(
    manifest_files: dict, project_root: Path
) -> dict[str, list[str]]:
    """Map filename -> declared script paths that are not tracked in the repo.

    A typo in a ``scripts`` declaration would otherwise disable the provenance
    check for that file without any signal, so callers treat these as errors.
    """
    tracked = _tracked_python_files(project_root)
    by_basename: dict[str, list[str]] = {}
    for path in tracked:
        by_basename.setdefault(path.name, []).append(str(path))
    result: dict[str, list[str]] = {}
    for filename, info in manifest_files.items():
        declared = _declared_scripts(info)
        if not declared:
            continue
        missing = [
            token
            for token in declared
            if not _resolve_declared_script(token, tracked, by_basename)
        ]
        if missing:
            result[filename] = missing
    return result


def referenced_scripts(manifest_files: dict, project_root: Path) -> dict[str, list[str]]:
    """Map manifest filename -> repo-relative paths of scripts that built it.

    Each file's declared ``scripts`` list is authoritative when non-empty.
    Otherwise the prose in ``sources`` (or the legacy ``source`` field) is
    scanned, so older manifests keep working. Only tracked repository Python
    files are considered, so upstream paths in prose are ignored.
    """
    tracked = _tracked_python_files(project_root)
    by_basename: dict[str, list[str]] = {}
    for path in tracked:
        by_basename.setdefault(path.name, []).append(str(path))
    result: dict[str, list[str]] = {}
    for filename, info in manifest_files.items():
        scripts: list[str] = []
        declared = _declared_scripts(info)
        if declared:
            # A non-empty declaration is authoritative even when nothing
            # resolves; falling back to prose would mask the bad path.
            for token in declared:
                for script in _resolve_declared_script(token, tracked, by_basename):
                    if script not in scripts:
                        scripts.append(script)
            if scripts:
                result[filename] = scripts
            continue
        for text in _source_texts(info):
            for token in _script_tokens(text):
                for script in _resolve_script_token(token, tracked, by_basename):
                    if script not in scripts:
                        scripts.append(script)
        if scripts:
            result[filename] = scripts
    return result


def latest_reachable_tag(project_root: Path) -> str | None:
    """Name of the nearest git tag reachable from HEAD, or ``None``.

    Uses ``git describe --tags --abbrev=0``, which returns the closest
    reachable tag by commit distance (the "latest version" of the code).
    """
    try:
        out = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out or None


def script_changed_since_tag(script: str, tag: str, project_root: Path) -> bool:
    """True when the tracked script differs from its state at ``tag``.

    Compares both the index and working tree against the tag, so staged and
    unstaged edits are both flagged.
    """
    try:
        for extra_args in ((), ("--cached",)):
            result = subprocess.run(
                ["git", "diff", "--quiet", *extra_args, tag, "--", script],
                cwd=project_root,
                stderr=subprocess.DEVNULL,
            )
            if result.returncode != 0:
                return True
        return False
    except FileNotFoundError:
        return False


def check_script_provenance(manifest_files: dict, project_root: Path) -> dict:
    """Check referenced scripts against the latest reachable git tag.

    Returns ``{"tag": str | None, "scripts": {script: {"changed": bool}},
    "files": {filename: [scripts]}, "missing": {filename: [declared paths]}}``.
    ``changed`` is False when no tag exists (callers must still block on the
    missing tag).
    """
    files = referenced_scripts(manifest_files, project_root)
    tag = latest_reachable_tag(project_root)
    scripts: dict[str, dict] = {}
    for script_list in files.values():
        for script in script_list:
            if script not in scripts:
                scripts[script] = {
                    "changed": bool(tag)
                    and script_changed_since_tag(script, tag, project_root)
                }
    return {
        "tag": tag,
        "scripts": scripts,
        "files": files,
        "missing": unresolved_declared_scripts(manifest_files, project_root),
    }


def provenance_block_reason(provenance: dict, allow_drift: bool) -> str | None:
    """Reason a release must be blocked by the script-provenance check, or None."""
    tag = provenance.get("tag")
    if not tag:
        return (
            "no git tag is reachable from HEAD; create a version tag "
            "(e.g. `git tag v1.0.0`) before releasing"
        )
    missing = provenance.get("missing") or {}
    if missing and not allow_drift:
        details = "; ".join(
            f"{filename}: {', '.join(paths)}" for filename, paths in sorted(missing.items())
        )
        return (
            "manifest 'scripts' entries do not match any tracked file "
            f"({details}); fix the paths or re-run with --allow-script-drift"
        )
    changed = [
        script
        for script, info in provenance.get("scripts", {}).items()
        if info.get("changed")
    ]
    if changed and not allow_drift:
        return (
            f"referenced scripts changed since tag {tag}: {', '.join(changed)}. "
            "Tag the new code version, or re-run with --allow-script-drift."
        )
    return None


def build_release_description(
    manifest: dict,
    section: str,
    files: dict,
    added: list[str],
    updated: list[str],
    removed: list[str],
    initial: bool,
    base_metadata: dict,
    readme_html: str = "",
    removed_details: dict[str, dict] | None = None,
    removal_notes: dict[str, str] | None = None,
    provenance: dict | None = None,
    released_files: dict[str, dict] | None = None,
) -> str:
    """Full Zenodo description for a deposit.

    Layout: generated title + file-change note, then the collection's
    ``README.md`` rendered as HTML (the descriptive body, if present), then
    the licensing paragraph and per-file tables. Any custom prose supplied via
    ``metadata.sections.<section>.description`` is prepended as a leading
    paragraph.
    """
    description = build_description(
        manifest,
        section,
        files,
        added,
        updated,
        removed,
        initial,
        readme_html,
        removed_details,
        removal_notes,
        provenance,
        released_files,
    )
    custom_description = base_metadata.get("description")
    if custom_description:
        description = f"{custom_description}\n{description}"
    return description


def release_section(
    args,
    session: requests.Session,
    base_url: str,
    environment: str,
    manifest: dict,
    section: str,
    manifest_files: dict,
    data_dir: Path,
    project_root: Path,
    state: dict,
    manifest_path: Path | None = None,
) -> dict:
    """Create/update/publish the Zenodo deposit for one manifest section.

    ``manifest_path`` is the collection's ``manifest.json``; when given it is
    uploaded with the data so the published record is self-describing. It is
    not part of the manifest's file list, so it never shows up in release diffs
    or tracked release state.

    Returns ``{"section": ..., "summary": ..., "release": ..., "metadata": ...}``
    where ``summary`` is the per-section run report, ``release`` is the new
    state to persist under ``releases.<section>.environments.<environment>``,
    and ``metadata`` is the Zenodo metadata that was set (or would be set)
    for the deposit.
    """
    data_version = manifest["data_version"]

    released = section_release(state, section, environment)
    previously_published = bool(released.get("published"))
    # Only diff against md5s of a previous *published* release. An unpublished
    # draft is resumed by re-uploading everything (idempotent bucket overwrite).
    released_files = (
        normalize_released_files(released.get("files", {}))
        if previously_published
        else {}
    )
    deposition_id = released.get("deposition_id")
    # Allow resuming a specific draft (e.g. one created by an earlier run that
    # died mid-upload before state was saved). Files already in the draft with
    # a matching checksum are skipped, so this only uploads what's missing.
    override = getattr(args, "deposition_id", None)
    if override:
        deposition_id = str(override)

    # Local file existence + manifest md5 verification.
    local_paths: dict[str, Path] = {}
    local_md5s: dict[str, str] = {}
    for filename in manifest_files:
        local_path = data_dir / filename
        if not local_path.exists():
            sys.exit(
                f"[{section}] manifest lists {filename} but {local_path} does not exist on disk."
            )
        actual = md5_for_file(local_path)
        local_md5s[filename] = actual
        expected = manifest_files[filename].get("md5")
        if expected and actual != expected:
            sys.exit(
                f"[{section}] manifest md5 mismatch for {filename}: manifest says {expected}, "
                f"file has {actual}. Run update_data_manifest.py before releasing."
            )
        local_paths[filename] = local_path
    validate_constraints(local_paths)

    # The manifest itself travels with the deposit. Its checksum is compared
    # against the draft like any other file, so a resume does not re-upload it.
    upload_paths = dict(local_paths)
    if manifest_path is not None:
        if manifest_path.is_file():
            if MANIFEST_FILENAME in upload_paths:
                sys.exit(
                    f"[{section}] {MANIFEST_FILENAME} is reserved for the collection manifest."
                )
            upload_paths[MANIFEST_FILENAME] = manifest_path
            local_md5s[MANIFEST_FILENAME] = md5_for_file(manifest_path)
        else:
            log(
                f"[{section}] manifest {manifest_path} not found; the deposit "
                "will not carry per-file provenance"
            )
            manifest_path = None

    # Determine which files were updated in this release.
    added = [name for name in manifest_files if name not in released_files]
    updated = [
        name
        for name, info in manifest_files.items()
        if name in released_files and released_files[name].get("md5") != info.get("md5")
    ]
    changed = added + updated
    removed = [key for key in released_files if key not in manifest_files]
    initial = not released_files
    readme_html = readme_to_html(data_dir)
    provenance = check_script_provenance(manifest_files, project_root)
    metadata_hash = manifest_meta_hash(manifest, readme_html, provenance)
    metadata_changed = released.get("manifest_meta_hash") != metadata_hash

    log(f"[{section}] data version: {data_version}")
    if added:
        log(f"[{section}] files added ({len(added)}): {', '.join(added)}")
    if updated:
        log(f"[{section}] files updated ({len(updated)}): {', '.join(updated)}")
    if removed:
        log(
            f"[{section}] files dropped from manifest ({len(removed)}): {', '.join(removed)}"
        )
    if not changed and not removed:
        log(
            f"[{section}] no file changes detected since last release; "
            "the description/version may still be updated"
        )

    # Nothing to do if this exact version was already published unchanged.
    if (
        previously_published
        and data_version == released.get("data_version")
        and not changed
        and not removed
        and not metadata_changed
    ):
        log(
            f"[{section}] version {data_version} is already published on Zenodo "
            f"(deposition {deposition_id}); nothing to do."
        )
        return {
            "section": section,
            "summary": {
                "section": section,
                "mode": "published",
                "environment": environment,
                "data_version": data_version,
                "release_version": released.get("release_version"),
                "deposition_id": deposition_id,
                "doi": released.get("doi"),
                "skipped": True,
            },
            "release": released,
            "metadata": section_metadata(state, section),
        }

    # Refuse to publish files whose source documentation is incomplete
    # (production only; sandbox warns).
    undocumented = undocumented_files(manifest_files)
    if undocumented:
        message = "files missing a license or with placeholder sources: " + ", ".join(
            undocumented
        )
        if environment == "production" and not getattr(
            args, "allow_undocumented", False
        ):
            sys.exit(
                f"[{section}] Refusing production release: {message}. Document them in "
                "the manifest, or re-run with --allow-undocumented."
            )
        log(f"[{section}] warning: {message}")

    # Every added, updated or removed file needs a change note, so the record
    # says what changed and why (production only; sandbox warns). The first
    # release of a collection has nothing to compare against.
    unnoted = release_missing_notes(
        manifest_files,
        added,
        updated,
        removed,
        initial,
        released_files,
        released.get("removal_notes")
        or section_metadata(state, section).get("removal_notes"),
    )
    if unnoted:
        message = "versions without a change note: " + ", ".join(unnoted)
        if environment == "production" and not getattr(
            args, "allow_missing_change_notes", False
        ):
            sys.exit(
                f"[{section}] Refusing production release: {message}. Add notes with "
                "update_data_manifest.py --notes (removed files take a removal note), "
                "or re-run with --allow-missing-change-notes."
            )
        log(f"[{section}] warning: {message}")

    # Publishing files that aren't in git history leaves a record with no
    # reproducible commit behind it. Refuse unless --allow-dirty is passed.
    dirty = uncommitted_release_files(manifest_files, data_dir, manifest_path)
    if dirty and not getattr(args, "allow_dirty", False):
        log(f"[{section}] uncommitted changes vs git HEAD in release files:")
        for line in dirty:
            log(f"  {line}")
        sys.exit(
            f"[{section}] release files differ from git HEAD. Commit the changes first, or "
            "re-run with --allow-dirty. Publishing an uncommitted release leaves "
            "no reproducible commit for the Zenodo record."
        )

    # Referenced scripts must be traceable to a tagged code version. Refuse
    # when no tag exists or a script changed since the tag, unless
    # --allow-script-drift is passed (the description then marks the drift).
    block_reason = provenance_block_reason(
        provenance, getattr(args, "allow_script_drift", False)
    )
    if block_reason:
        log(f"[{section}] script provenance check failed: {block_reason}")
        sys.exit(f"[{section}] {block_reason}")

    # Resolve the target draft.
    if deposition_id and not previously_published:
        log(f"[{section}] resuming unpublished draft {deposition_id}")
        deposition = get_deposition(session, base_url, str(deposition_id))
    elif deposition_id:
        log(f"[{section}] creating new version from deposition {deposition_id}")
        deposition = create_new_version(session, base_url, str(deposition_id))
    else:
        log(f"[{section}] creating a new deposition")
        deposition = create_deposition(session, base_url)

    deposition_id = str(deposition["id"])
    bucket_url = deposition["links"]["bucket"]
    release_version = next_release_version(
        session,
        base_url,
        data_version,
        deposition.get("conceptrecid"),
        released.get("versions") if isinstance(released, dict) else None,
    )
    log(f"[{section}] release version: {release_version}")

    # Remove files no longer part of the manifest (covers released-then-dropped
    # files and any leftovers in a resumed draft / previous version).
    present = existing_draft_files(session, deposition)
    for key, (file_id, _checksum) in present.items():
        if key in upload_paths:
            continue
        file_url = deposition["links"]["files"] + "/" + file_id
        log(f"[{section}] removing {key} (no longer in manifest)")
        delete_file(session, file_url, key)

    # Upload files whose local checksum differs from what the draft already
    # holds (skips files unchanged since a prior draft copy / new-version).
    uploads = []
    for index, (filename, local_path) in enumerate(upload_paths.items()):
        local_md5 = local_md5s[filename]
        _, draft_checksum = present.get(filename, (None, None))
        if draft_checksum == local_md5:
            log(f"[{section}] already up to date in draft, skipping: {filename}")
            continue
        log(
            f"[{section}] uploading {filename} ({local_path.stat().st_size / 1e6:.1f} MB)"
        )
        result = upload_file(
            session,
            bucket_url,
            local_path,
            key=filename,
            retries=args.upload_retries,
            retry_delay=args.upload_retry_delay,
        )
        result["filename"] = filename
        uploads.append(result)
        if index < len(upload_paths) - 1 and args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    # Build + update metadata.
    base_metadata = section_metadata(state, section)
    description = build_release_description(
        manifest,
        section,
        manifest_files,
        added,
        updated,
        removed,
        initial,
        base_metadata,
        readme_html=readme_html,
        removed_details={name: released_files[name] for name in removed},
        removal_notes=released.get("removal_notes")
        or base_metadata.get("removal_notes"),
        provenance=provenance,
        released_files=released_files,
    )
    creators = base_metadata.get("creators") or default_creators()
    metadata = dict(base_metadata)
    # removal_notes feed the description only; Zenodo does not accept the key.
    metadata.pop("removal_notes", None)
    # Core keeps its long-standing title unless explicitly overridden.
    metadata.update(
        {
            "title": base_metadata.get("title") or COLLECTIONS[section]["title"],
            "upload_type": base_metadata.get("upload_type") or "dataset",
            "access_right": base_metadata.get("access_right") or "open",
            "creators": creators,
            "version": release_version,
            "description": description,
        }
    )

    updated = set_metadata(session, base_url, deposition_id, metadata)

    # Publish (only with --publish) or leave as draft.
    published = False
    publish_payload = {}
    if args.publish:
        log(f"[{section}] publishing deposition {deposition_id}")
        publish_payload = publish_deposition(session, base_url, deposition_id)
        published = True
    else:
        log(
            f"[{section}] draft only (no --publish); draft: {draft_page_url(base_url, deposition_id)}"
        )

    summary = {
        "section": section,
        "mode": "publish" if published else "draft",
        "environment": environment,
        "data_version": data_version,
        "release_version": release_version,
        "deposition_id": deposition_id,
        "draft_url": draft_page_url(base_url, deposition_id),
        "pre_reserved_doi": pre_reserved_doi(updated) or pre_reserved_doi(deposition),
        "doi": publish_payload.get("doi") if published else None,
        "record_url": (
            (
                publish_payload.get("links", {}).get("record_html")
                or publish_payload.get("links", {}).get("html")
            )
            if published
            else None
        ),
        "updated_files": [u["filename"] for u in uploads],
        "removed_files": removed,
        "check_uploads": uploads,
    }

    # Track released version strings per environment so a fast follow-up
    # release never reuses a suffix even while Zenodo's search index lags.
    prior_versions = released.get("versions", []) if isinstance(released, dict) else []
    versions = list(prior_versions)
    if published and release_version not in versions:
        versions.append(release_version)
    new_release = {
        "environment": environment,
        "data_version": data_version,
        "release_version": release_version,
        "deposition_id": deposition_id,
        "published": published,
        "doi": publish_payload.get("doi") if published else None,
        "versions": versions,
        "manifest_meta_hash": metadata_hash,
        "removal_notes": released.get("removal_notes", {}),
        "files": {
            name: {
                key: info.get(key)
                for key in ("md5", "version", "last_updated", "license", "sources")
                if info.get(key) is not None
            }
            for name, info in manifest_files.items()
        },
    }

    return {
        "section": section,
        "summary": summary,
        "release": new_release,
        "metadata": metadata,
    }


def requested_sections(args) -> list[str]:
    """Manifest sections to process, honoring repeated ``--collection`` flags.

    With no ``--collection`` flags every collection is processed (in registry
    order). Names are validated by argparse ``choices``.
    """
    if not getattr(args, "collection", None):
        return list(COLLECTIONS)
    return list(args.collection)


def run_release(args) -> None:
    global PROJECT_ROOT, STATE_PATH
    PROJECT_ROOT = Path.cwd()
    STATE_PATH = PROJECT_ROOT / ".zenodo.json"

    load_dotenv(Path(args.dotenv_path).expanduser())
    use_production = args.use_production or truthy_env("USE_PRODUCTION")
    environment = "production" if use_production else "sandbox"
    token = load_token(use_production)
    session = make_session(token)
    base_url = resolve_base(use_production)

    manifests = load_manifests(args, PROJECT_ROOT)
    flag_manifest = resolve_flag_manifest(args, PROJECT_ROOT)
    sections = {
        section: section_manifest["files"]
        for section, section_manifest in manifests.items()
        if section in requested_sections(args)
    }
    for section in requested_sections(args):
        if section not in sections:
            log(f"[{section}] not present in manifest; skipping")

    state = normalize_release_state(load_state())
    save_state = args.publish or args.save_state

    results = []
    for section, manifest_files in sections.items():
        if not manifest_files:
            log(f"[{section}] no files in manifest section; skipping")
            continue
        data_dir = PROJECT_ROOT / COLLECTIONS[section]["data_dir"]
        if not data_dir.is_dir():
            sys.exit(
                f"[{section}] data directory {data_dir} does not exist but the "
                "manifest section lists files."
            )
        results.append(
            release_section(
                args,
                session,
                base_url,
                environment,
                manifests[section],
                section,
                manifest_files,
                data_dir,
                PROJECT_ROOT,
                state,
                manifest_path=collection_manifest_path(
                    PROJECT_ROOT, section, flag_manifest
                ),
            )
        )

    if not results:
        log("no manifest sections with files; nothing to do.")
        return

    # Persist release state (after a successful publish, or on resume so the
    # draft can be continued; changed-file diff only applies when published).
    if save_state:
        project_metadata = state.get("metadata", {}) if isinstance(state, dict) else {}
        if not isinstance(project_metadata, dict):
            project_metadata = {}
        project_metadata = dict(project_metadata)
        # Description/version in stored metadata are per-deposit; keep the
        # shared fields (creators, license, access_right, ...) only.
        for per_release_field in ("title", "description", "version"):
            project_metadata.pop(per_release_field, None)
        # Merge only the target environment, retaining inactive lineages and
        # normalized legacy core state even when core was not selected.
        new_state = normalize_release_state(state)
        for result in results:
            collection = new_state["releases"].setdefault(
                result["section"], {"environments": {}}
            )
            collection["environments"][environment] = result["release"]
        new_state["metadata"] = project_metadata
        STATE_PATH.write_text(
            json.dumps(new_state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        log(f"state written to {STATE_PATH}")

    summaries = [result["summary"] for result in results]
    if any(not s.get("skipped") and s["mode"] == "draft" for s in summaries):
        log(
            "Not all deposits published. Run again with --publish to publish the drafts, "
            "or download from the draft URLs in the summary."
        )
    print(json.dumps({"collections": summaries}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="publish_zenodo.py",
        description="Publish/update data/manifest.json collections to Zenodo, one deposit per section (sandbox by default).",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifest.json",
        help=(
            "Path to the core collection manifest (default: data/manifest.json). "
            "The profiles and existing_resource_groups collections are read from "
            "<folder>/manifest.json."
        ),
    )
    parser.add_argument(
        "--dotenv-path",
        default=".env",
        help="Optional dotenv file supplying ZENODO_SANDBOX_API_KEY / ZENODO_API_KEY.",
    )
    parser.add_argument(
        "--use-production",
        "--production",
        dest="use_production",
        action="store_true",
        help="Use production Zenodo instead of the sandbox.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish the deposition (irreversible in production). Default is draft-only.",
    )
    parser.add_argument(
        "--save-state",
        action="store_true",
        help="Write .zenodo.json even when only creating a draft. Always written on publish.",
    )
    parser.add_argument(
        "--deposition-id",
        help=(
            "Resume this specific Zenodo deposition id instead of creating a new "
            "one (or using the id from saved state). Useful when a previous run "
            "died mid-upload before state was saved; files already in the draft "
            "with a matching checksum are skipped."
        ),
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Delay between file uploads (default 1.0).",
    )
    parser.add_argument(
        "--upload-retries",
        type=int,
        default=3,
        help=(
            "Number of retries for a failed file upload (default 3). Transient "
            "failures (connection errors, timeouts, HTTP 5xx) are retried with "
            "exponential backoff."
        ),
    )
    parser.add_argument(
        "--upload-retry-delay",
        type=float,
        default=5.0,
        help="Base delay in seconds between upload retries (default 5.0; doubles each retry).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Publish even when release files differ from git HEAD.",
    )
    parser.add_argument(
        "--allow-script-drift",
        action="store_true",
        help=(
            "Allow releasing when referenced scripts have changed since the "
            "latest git tag or a declared script path is not tracked. The "
            "description marks those scripts. A reachable tag is still required."
        ),
    )
    parser.add_argument(
        "--allow-undocumented",
        action="store_true",
        help=(
            "Proceed even when files lack a license or have placeholder sources "
            "(only needed for production releases; the sandbox only warns)."
        ),
    )
    parser.add_argument(
        "--allow-missing-change-notes",
        action="store_true",
        help=(
            "Proceed even when files added, updated or removed since the last "
            "release lack a change note (only needed for production releases; "
            "the sandbox only warns)."
        ),
    )
    parser.add_argument(
        "--collection",
        action="append",
        choices=list(COLLECTIONS),
        metavar="COLLECTION",
        help=(
            "Only release this collection; repeatable (e.g. --collection profiles). "
            "Default: release every collection in the manifest. Choices: "
            + ", ".join(sorted(COLLECTIONS))
            + "."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the release plan without calling the Zenodo API.",
    )
    return parser


def print_change_notes(
    args, section: str, files: dict, state: dict, environment: str
) -> bool:
    """Print each change since the last release with its note status.

    Returns True when missing notes would block a production release.
    """
    released = section_release(state, section, environment)
    released_files = (
        normalize_released_files(released.get("files", {}))
        if released.get("published")
        else {}
    )
    if not released_files:
        print(f"  change notes: first {environment} release; none required")
        return False
    added = [name for name in files if name not in released_files]
    updated = [
        name
        for name, info in files.items()
        if name in released_files and released_files[name].get("md5") != info.get("md5")
    ]
    removed = [name for name in released_files if name not in files]
    if not (added or updated or removed):
        print(f"  change notes: no file changes since the last {environment} release")
        return False
    removal_notes = released.get("removal_notes") or section_metadata(
        state, section
    ).get("removal_notes")
    unnoted = release_missing_notes(
        files, added, updated, removed, False, released_files, removal_notes
    )
    print(f"  changes since the last {environment} release:")
    for kind, names in (("added", added), ("updated", updated)):
        for name in sorted(names):
            released_md5 = (
                released_files[name].get("md5") if kind == "updated" else None
            )
            for entry in unreleased_versions(files[name], released_md5):
                label = f"{name} ({entry.get('version') or 'unknown version'})"
                status = "noted" if label not in unnoted else "NO CHANGE NOTE"
                print(f"    {kind:<8}{label}: {status}")
    for name in sorted(removed):
        status = "NO REMOVAL NOTE" if f"{name} (removed)" in unnoted else "noted"
        print(f"    removed {name}: {status}")
    if not unnoted:
        return False
    if environment == "production" and not getattr(
        args, "allow_missing_change_notes", False
    ):
        print(
            f"  ERROR: {len(unnoted)} change(s) without a note would block a "
            "production release"
        )
        return True
    print(f"  WARNING: {len(unnoted)} change(s) without a note")
    return False


def dry_run(args) -> None:
    project_root = Path.cwd()
    manifests = load_manifests(args, project_root)
    flag_manifest = resolve_flag_manifest(args, project_root)
    sections = requested_sections(args)
    print(f"data version: {manifests[CORE_SECTION]['data_version']}")
    blocked = False
    state_path = project_root / ".zenodo.json"
    state = (
        normalize_release_state(json.loads(state_path.read_text(encoding="utf-8")))
        if state_path.exists()
        else {}
    )
    environment = (
        "production"
        if getattr(args, "use_production", False) or truthy_env("USE_PRODUCTION")
        else "sandbox"
    )
    notes_blocked = False
    for section in sections:
        if section not in manifests:
            print(f"\n[{section}] not present in manifest; skipping")
            continue
        section_manifest = manifests[section]
        files = section_manifest["files"]
        config = COLLECTIONS[section]
        data_dir = project_root / config["data_dir"]
        print(
            f"\n[{section}] {config['title']} ({config['data_dir']}/) "
            f"[data version {section_manifest['data_version']}]"
        )
        if not files:
            print("  (no files in this manifest section; deposit skipped)")
            continue
        if not data_dir.is_dir():
            print(f"  ERROR: data directory {data_dir} does not exist")
            continue
        print(f"  manifest files: {len(files)}")
        for name, info in sorted(files.items()):
            missing = not (data_dir / name).exists()
            print(
                f"  {'MISSING ' if missing else 'ok      '}{name}  (version {info.get('version')})"
            )
        total = sum(
            (data_dir / n).stat().st_size for n in files if (data_dir / n).exists()
        )
        print(f"  total bytes: {total / 1e6:.1f} MB")
        if print_change_notes(args, section, files, state, environment):
            notes_blocked = True
        manifest_path = collection_manifest_path(project_root, section, flag_manifest)
        print(
            f"  ships with deposit: {MANIFEST_FILENAME}"
            if manifest_path.is_file()
            else f"  WARNING: {manifest_path} not found; the deposit would carry "
            "no per-file provenance"
        )
        provenance = check_script_provenance(files, project_root)
        tag = provenance.get("tag")
        print(f"  code tag: {tag or 'NONE (no reachable git tag)'}")
        for script, info in sorted(provenance["scripts"].items()):
            status = "changed since tag" if info["changed"] else "unchanged"
            print(f"    {script} @ {tag or 'NONE'} ({status})")
        for filename, paths in sorted((provenance.get("missing") or {}).items()):
            for path in paths:
                print(f"    {path} @ {tag or 'NONE'} (not tracked, declared by {filename})")
        block_reason = provenance_block_reason(
            provenance, getattr(args, "allow_script_drift", False)
        )
        if block_reason:
            print(f"  ERROR: {block_reason}")
            blocked = True
    if blocked:
        sys.exit("script provenance check failed; see errors above")
    if notes_blocked:
        sys.exit("change notes are missing for a production release; see errors above")


def main() -> None:
    args = build_parser().parse_args()
    if args.dry_run:
        dry_run(args)
        return
    run_release(args)


if __name__ == "__main__":
    main()
