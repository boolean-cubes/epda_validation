"""Unified controlled-series grouping and canonical deduplication for HamLib metadata."""

from collections import defaultdict
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

from condensedmatter import (
    LINEAR_BOUNDS,
    classify as classify_lattice,
    deduplicate_lattice_series,
    lattice_dimension,
)
from scrape_metadata import ACCEPTED, MANIFEST, column_keys, find_counts

ENCODED_ELECTRONIC = re.compile(r"/ham_(BK|JW|parity)(.*)")
HYDROGEN_FILE = re.compile(
    r"ES_H(?P<atoms>\d+)_(?P<motif>linear|ring|sheet|pyramid)_(?P<bond>R[\d.]+)_(?P<basis>.+?)(?:_ham)?\.hdf5"
)
VIBRATIONAL_ENERGY = re.compile(r"/enc_(gray|stdbinary|unary)_dvalues_(d-level-\d+|\d+(?:-\d+)*)")

CONTROLLED_ROLES = {
    "primary",
    "variant",
    "optional_negative_control",
    "vibrational_poly_cutoff",
    "cross_geometry",
}

PRIMARY_CM_SPECS = {
    ("tfim", "1D-grid", "pbc", "chain", "h-0", "", ""): (
        "tfim_1d_pbc_h0", "Diagonal-only spin chain (x=0^n, |X|=1, p_0=k)"
    ),
    ("tfim", "1D-grid", "pbc", "chain", "h-1", "", ""): (
        "tfim_1d_pbc_h1", "1D periodic spin chain; mixed x=0 and unique x=e_i"
    ),
    ("tfim", "2D-triag", "pbc", "equal sides", "h-1", "", ""): (
        "tfim_2d_triag_pbc_h1", "6-regular triangular lattice saturating M/n=4"
    ),
    ("heisenberg", "1D-grid", "pbc", "chain", "h-1", "", ""): (
        "heisenberg_1d_pbc_h1", "1D periodic spin chain; XX+YY pairs (p_x=2) + Z terms"
    ),
    ("heisenberg", "2D-triag", "pbc", "equal sides", "h-1", "", ""): (
        "heisenberg_2d_triag_pbc_h1", "6-regular triangular lattice saturating M/n=10"
    ),
    ("fermihubbard", "1D-grid", "pbc", "chain", "U-4", "jw", ""): (
        "fermihubbard_1d_pbc_U4_jw", "1D periodic fermionic chain; BK/JW/parity identical"
    ),
    ("fermihubbard", "2D-triag", "pbc", "equal sides", "U-4", "jw", ""): (
        "fermihubbard_2d_triag_pbc_U4_jw", "6-regular fermionic lattice near/at 7.5n+1"
    ),
    ("bosehubbard", "1D-grid", "pbc", "chain", "U-10", "gray", "4"): (
        "bosehubbard_1d_pbc_U10_gray_d4", "Local bosonic encoding (d=4, Gray); ~17.5 terms/qubit"
    ),
    ("bosehubbard", "1D-grid", "pbc", "chain", "U-10", "gray", "8"): (
        "bosehubbard_1d_pbc_U10_gray_d8", "Local bosonic encoding (d=8, Gray); ~98 terms/qubit"
    ),
    ("bosehubbard", "1D-grid", "pbc", "chain", "U-10", "unary", "4"): (
        "bosehubbard_1d_pbc_U10_unary_d4", "Same physics as gray d=4, unary encoding contrast"
    ),
}
PRIMARY_HYDROGEN_KEY = ("linear", "R1.0", "sto-6g")
PRIMARY_HYDROGEN_ID = "hydrogen_linear_R1.0_sto6g_jw"


@dataclass(frozen=True)
class Instance:
    qubits: int
    terms: int
    one_norm: float | None
    file: str
    dataset: str
    csv_path: str


@dataclass
class SeriesGroup:
    group_id: str
    collection: str
    model: str
    role: str
    records: list[Instance]
    expected_exponent: int | None = None
    structural_cap: str | None = None
    cap_fn: object = None
    structural_note: str = ""
    params: dict = field(default_factory=dict)
    dedup_count: int = 1
    collapsed_variants: list[str] = field(default_factory=list)
    invalid_rows: int = 0
    duplicate_rows: int = 0
    zero_term_rows: int = 0
    metadata_rows: int = 0
    dimension: int | None = None
    boundary: str | None = None

    @property
    def is_unique_per_n(self):
        return len(self.records) == len({r.qubits for r in self.records})


@dataclass
class GroupingResult:
    groups: list[SeriesGroup]
    source_urls: dict[str, str | None]
    scrape_errors: list[dict]
    audit: dict


def _parse_one_norm(row, ids):
    key = ids.get("onenorm") or ids.get("1norm") or ids.get("norm")
    if not key:
        return None
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def read_csv_instances(paths, root=None):
    """Read Instance rows from CSV paths, validating unique (File, Dataset) identities."""
    records = []
    counts = dict(
        metadata_rows=0, invalid_rows=0, duplicate_rows=0, zero_term_rows=0
    )
    seen = {}
    for path in paths:
        rel_path = path.relative_to(root).as_posix() if root is not None else path.name
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            q_key, t_key = find_counts(headers)
            if not q_key or not t_key:
                raise ValueError(f"Metadata columns missing from CSV: {path}")
            ids = column_keys(headers)
            file_col = ids.get("file")
            ds_col = ids.get("dataset")
            for row in reader:
                counts["metadata_rows"] += 1
                try:
                    qubits, terms = int(row[q_key]), int(row[t_key])
                    if qubits <= 0 or terms < 0:
                        raise ValueError
                except (ValueError, TypeError):
                    counts["invalid_rows"] += 1
                    continue

                file_id = (row.get(file_col) or "").strip() if file_col else ""
                dataset_id = (row.get(ds_col) or "").strip() if ds_col else ""
                if file_id and dataset_id:
                    identity = (file_id, dataset_id)
                    previous = seen.get(identity)
                    if previous is not None:
                        if previous[:2] != (qubits, terms):
                            raise ValueError(
                                f"Conflicting counts for {identity} in "
                                f"{previous[2]}:{previous[3]} and {path}:{reader.line_num}"
                            )
                        counts["duplicate_rows"] += 1
                        continue
                    seen[identity] = (qubits, terms, path, reader.line_num)

                one_norm = _parse_one_norm(row, ids)
                records.append(Instance(qubits, terms, one_norm, file_id, dataset_id, rel_path))
                counts["zero_term_rows"] += terms == 0
    return counts, records


def _manifest_csvs(collection_dir):
    manifest_path = collection_dir / MANIFEST
    manifest = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = sorted({
            collection_dir / entry["path"] for entry in manifest["files"]
            if entry["status"] in ACCEPTED
        })
    else:
        paths = sorted(
            p for p in collection_dir.rglob("*")
            if p.is_file() and p.suffix.casefold() == ".csv"
        )
    groups = defaultdict(list)
    for path in paths:
        if not path.resolve().is_relative_to(collection_dir.resolve()):
            raise ValueError(f"Metadata path leaves directory: {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if all(find_counts(next(csv.reader(stream), []))):
                groups[path.parent.relative_to(collection_dir).as_posix()].append(path)
            elif manifest is not None:
                raise ValueError(f"Metadata columns missing from manifest-listed file: {path}")
    return dict(sorted(groups.items())), manifest


def match_electronic_encodings(records):
    """Match BK/JW/parity triplets by (file, variant); return JW for identical triplets."""
    buckets = defaultdict(dict)
    unmatched = 0
    for record in records:
        match = ENCODED_ELECTRONIC.fullmatch(record.dataset)
        if not record.file or not match:
            unmatched += 1
            continue
        encoding, variant = match.groups()
        buckets[record.file, variant][encoding] = record

    matched = []
    incomplete = inconsistent = 0
    for encodings in buckets.values():
        if encodings.keys() != {"BK", "JW", "parity"}:
            incomplete += 1
        elif len({(r.qubits, r.terms) for r in encodings.values()}) != 1:
            inconsistent += 1
        else:
            matched.append(encodings["JW"])
    stats = dict(
        encoded_rows=len(records),
        identical_triplets=len(matched),
        missing_encoding=incomplete,
        count_mismatch=inconsistent,
        unmatched_rows=unmatched,
    )
    return matched, stats


def _slug(text):
    return re.sub(r"[^a-zA-Z0-9.]+", "_", text).strip("_").lower()


def _electronic_bound_fn(n, m):
    # Conservative structural upper bound check is handled as O(n^4); exact constant varies by encoding.
    return True


def _load_chemistry_groups(chem_dir):
    dir_files, manifest = _manifest_csvs(chem_dir)
    groups = []
    elec_audit = {}
    vib_audit = {}
    totals = dict(directories=len(dir_files), metadata_rows=0, invalid_rows=0, duplicate_rows=0, zero_term_rows=0)

    hydrogen_records = []
    hydrogen_counts = dict(metadata_rows=0, invalid_rows=0, duplicate_rows=0, zero_term_rows=0)
    hydrogen_triplets = dict(encoded_rows=0, identical_triplets=0, missing_encoding=0, count_mismatch=0, unmatched_rows=0)

    for rel_dir, paths in sorted(dir_files.items()):
        counts, records = read_csv_instances(paths, root=chem_dir)
        for key in ("metadata_rows", "invalid_rows", "duplicate_rows", "zero_term_rows"):
            totals[key] += counts[key]

        if rel_dir.startswith("electronic/hydrogen_data/"):
            matched, stats = match_electronic_encodings(records)
            hydrogen_records.extend(matched)
            for k in hydrogen_counts:
                hydrogen_counts[k] += counts[k]
            for k in hydrogen_triplets:
                hydrogen_triplets[k] += stats[k]
            continue

        if rel_dir in {"electronic/standard", "electronic/transition_metals"}:
            matched, stats = match_electronic_encodings(records)
            elec_audit[rel_dir] = stats
            short = rel_dir.split("/", 1)[1]
            groups.append(SeriesGroup(
                group_id=f"electronic_{short}_jw",
                collection="chemistry",
                model=rel_dir,
                role="heterogeneous_reference",
                records=sorted(matched, key=lambda r: (r.qubits, r.file, r.dataset)),
                expected_exponent=4,
                structural_cap="O(n^4)",
                structural_note="Heterogeneous cross-molecule pool (5 sizes per molecule); JW representative of identical BK/JW/parity triplets",
                params=dict(encoding="JW", pool="cross-molecule"),
                dedup_count=3 if stats["identical_triplets"] and not stats["missing_encoding"] and not stats["count_mismatch"] else 1,
                collapsed_variants=["BK", "parity"] if stats["identical_triplets"] else [],
                **counts,
            ))
            continue

        if rel_dir == "electronic/bond_breaking":
            matched, stats = match_electronic_encodings(records)
            elec_audit[rel_dir] = stats
            by_mol = defaultdict(list)
            for record in matched:
                by_mol[record.file].append(record)
            for mol_file, members in sorted(by_mol.items()):
                stem = _slug(mol_file.removesuffix(".hdf5"))
                groups.append(SeriesGroup(
                    group_id=f"bond_breaking_{stem}_jw",
                    collection="chemistry",
                    model="electronic/bond_breaking",
                    role="parameter_sweep",
                    records=sorted(members, key=lambda r: (r.qubits, r.dataset)),
                    expected_exponent=None,
                    structural_cap="O(n^4)",
                    structural_note="Fixed-n bond-length parameter sweep (not a qubit-scaling family)",
                    params=dict(molecule=mol_file, encoding="JW"),
                    dedup_count=3,
                    collapsed_variants=["BK", "parity"],
                ))
            continue

        if rel_dir == "vibrational":
            energy_fixed = defaultdict(list)
            energy_uniform = defaultdict(list)
            dipoles = 0
            unclassified = 0
            for record in records:
                match = VIBRATIONAL_ENERGY.fullmatch(record.dataset)
                if match and record.file:
                    enc, trunc = match.groups()
                    if trunc.startswith("d-level-"):
                        scheme = "d-level"
                    else:
                        parts = trunc.split("-")
                        scheme = f"modes-{len(parts)}"
                        if len(set(parts)) == 1:
                            energy_uniform[enc, int(parts[0])].append(record)
                    energy_fixed[record.file, enc, scheme].append(record)
                elif record.dataset.startswith("/mu_"):
                    dipoles += 1
                else:
                    unclassified += 1

            vib_audit = dict(
                energy_hamiltonians=sum(len(v) for v in energy_fixed.values()),
                dipole_operators=dipoles,
                unclassified_rows=unclassified,
                fixed_molecule_series=len(energy_fixed),
                uniform_d_pools=len(energy_uniform),
            )

            for (mol_file, enc, scheme), members in sorted(energy_fixed.items()):
                mol_slug = _slug(mol_file.removesuffix(".hdf5").removeprefix("all-vib-"))
                is_exp_enc = enc in {"gray", "stdbinary"}
                role = "optional_negative_control" if is_exp_enc else "vibrational_poly_cutoff"
                note = (
                    f"Fixed molecule & {scheme}; {enc} encoding grows exponentially in n with local cutoff d"
                    if is_exp_enc
                    else f"Fixed molecule & {scheme}; unary encoding grows polynomially in n with local cutoff d"
                )
                groups.append(SeriesGroup(
                    group_id=f"vib_{mol_slug}_{enc}_{_slug(scheme)}",
                    collection="chemistry",
                    model="vibrational",
                    role=role,
                    records=sorted(members, key=lambda r: (r.qubits, r.dataset)),
                    expected_exponent=None,
                    structural_cap="exp(n) in d" if is_exp_enc else "poly(n) in d",
                    structural_note=note,
                    params=dict(molecule=mol_file, encoding=enc, scheme=scheme, axis="cutoff"),
                ))

            for (enc, d_val), members in sorted(energy_uniform.items()):
                groups.append(SeriesGroup(
                    group_id=f"vib_uniform_d{d_val}_{enc}",
                    collection="chemistry",
                    model="vibrational",
                    role="heterogeneous_reference",
                    records=sorted(members, key=lambda r: (r.qubits, r.file, r.dataset)),
                    expected_exponent=None,
                    structural_note="Cross-molecule uniform-cutoff pool (multiple molecules per qubit count; non-monotonic across molecules)",
                    params=dict(encoding=enc, cutoff=str(d_val), axis="mode_count"),
                ))

    # Regroup all hydrogen_data files across directories by (motif, bond, basis).
    elec_audit["electronic/hydrogen_data"] = hydrogen_triplets
    by_hydrogen = defaultdict(list)
    for record in hydrogen_records:
        match = HYDROGEN_FILE.fullmatch(record.file)
        if not match:
            continue
        by_hydrogen[match.group("motif"), match.group("bond"), match.group("basis")].append(record)

    for (motif, bond, basis), members in sorted(by_hydrogen.items()):
        basis_slug = _slug(basis).replace("_", "")
        group_id = f"hydrogen_{motif}_{bond}_{basis_slug}_jw"
        if (motif, bond, basis) == PRIMARY_HYDROGEN_KEY:
            group_id = PRIMARY_HYDROGEN_ID
            role = "primary"
            note = "Controlled linear H_N chain (fixed geometry, spacing R1.0, STO-6G, JW); BK/JW/parity identical"
        elif motif == "linear":
            role = "variant"
            note = f"Controlled linear H_N chain (fixed geometry, spacing {bond}, {basis}, JW)"
        else:
            role = "cross_geometry"
            note = f"4-size {motif} H_N cluster series (spacing {bond}, {basis}, JW)"
        groups.append(SeriesGroup(
            group_id=group_id,
            collection="chemistry",
            model="electronic/hydrogen_data",
            role=role,
            records=sorted(members, key=lambda r: r.qubits),
            expected_exponent=4,
            structural_cap="O(n^4)",
            structural_note=note,
            params=dict(motif=motif, bond=bond, basis=basis, encoding="JW"),
            dedup_count=3,
            collapsed_variants=["BK", "parity"],
        ))

    audit = dict(
        totals=totals,
        electronic=elec_audit,
        vibrational=vib_audit,
        hydrogen_groups=len(by_hydrogen),
        scrape_errors=manifest["errors"] if manifest else [],
    )
    source_url = manifest["root_url"] if manifest else None
    return groups, source_url, audit


def _cm_group_id(model, series):
    lattice_label = "1d" if series.lattice == "1D-grid" else series.lattice.lower().replace("-", "_")
    parts = [model, lattice_label, series.boundary]
    if series.shape.startswith("fixed width "):
        parts.append("w" + series.shape.removeprefix("fixed width "))
    parts.append(series.coupling.replace("-", ""))
    if series.encoding:
        parts.append(series.encoding)
    if series.cutoff:
        parts.append(f"d{series.cutoff}")
    return "_".join(parts)


def _load_condensedmatter_groups(cm_dir):
    dir_files, manifest = _manifest_csvs(cm_dir)
    groups = []
    model_audits = {}
    totals = dict(directories=len(dir_files), metadata_rows=0, invalid_rows=0, duplicate_rows=0, zero_term_rows=0)

    for rel_dir, paths in sorted(dir_files.items()):
        model = rel_dir.rsplit("/", 1)[-1].removeprefix("condensedmatter_")
        counts, records = read_csv_instances(paths, root=cm_dir)
        for key in ("metadata_rows", "invalid_rows", "duplicate_rows", "zero_term_rows"):
            totals[key] += counts[key]

        by_series = defaultdict(list)
        unclassified = 0
        for record in records:
            series = classify_lattice(record.dataset)
            if series is None:
                unclassified += 1
            else:
                by_series[series].append(record)

        canonical, dedup_audit = deduplicate_lattice_series(model, by_series)
        bound = LINEAR_BOUNDS.get(model)
        bound_violations = (
            sum(not bound[1](r.qubits, r.terms) for members in by_series.values() for r in members)
            if bound else None
        )
        model_audits[model] = {
            **counts,
            **dedup_audit,
            "unclassified_rows": unclassified,
            "bound": bound[0] if bound else None,
            "bound_violations": bound_violations,
        }

        for series, members, collapsed in canonical:
            spec_key = (model, series.lattice, series.boundary, series.shape, series.coupling, series.encoding, series.cutoff)
            if spec_key in PRIMARY_CM_SPECS:
                group_id, note = PRIMARY_CM_SPECS[spec_key]
                role = "primary"
            else:
                group_id = _cm_group_id(model, series)
                note = f"Controlled {model} lattice series"
                if collapsed:
                    note += f"; identical (n, M) across {1 + len(collapsed)} coupling/encoding variants"
                role = "variant"

            cap_label = bound[0] if bound else "O(n) at fixed d & enc"
            cap_fn = bound[1] if bound else None
            groups.append(SeriesGroup(
                group_id=group_id,
                collection="condensedmatter",
                model=model,
                role=role,
                records=sorted(members, key=lambda r: r.qubits),
                expected_exponent=1,
                structural_cap=cap_label,
                cap_fn=cap_fn,
                structural_note=note,
                params=series._asdict(),
                dedup_count=1 + len(collapsed),
                collapsed_variants=collapsed,
                dimension=lattice_dimension(series.lattice, series.shape),
                boundary=series.boundary,
            ))

    audit = dict(
        totals=totals,
        models=model_audits,
        scrape_errors=manifest["errors"] if manifest else [],
    )
    source_url = manifest["root_url"] if manifest else None
    return groups, source_url, audit


def load_all_groups(metadata_root=Path("metadata")):
    """Load all controlled and reference groups from cached chemistry and condensedmatter metadata."""
    groups = []
    source_urls = {}
    scrape_errors = []
    audit = {}

    chem_dir = metadata_root / "chemistry"
    if chem_dir.is_dir():
        chem_groups, chem_url, chem_audit = _load_chemistry_groups(chem_dir)
        groups.extend(chem_groups)
        source_urls["chemistry"] = chem_url
        scrape_errors.extend(chem_audit["scrape_errors"])
        audit["chemistry"] = chem_audit

    cm_dir = metadata_root / "condensedmatter"
    if cm_dir.is_dir():
        cm_groups, cm_url, cm_audit = _load_condensedmatter_groups(cm_dir)
        groups.extend(cm_groups)
        source_urls["condensedmatter"] = cm_url
        scrape_errors.extend(cm_audit["scrape_errors"])
        audit["condensedmatter"] = cm_audit

    if not groups:
        raise ValueError(f"No chemistry or condensedmatter metadata found under {metadata_root}")

    # Enforce strict uniqueness invariant for all controlled groups.
    for group in groups:
        if group.role in CONTROLLED_ROLES and not group.is_unique_per_n:
            raise ValueError(
                f"Controlled group {group.group_id} ({group.role}) has multiple instances at the same nqubits."
            )

    # Sort primary first, then variants, then negative controls, then reference/other.
    role_order = {
        "primary": 0,
        "variant": 1,
        "cross_geometry": 2,
        "optional_negative_control": 3,
        "vibrational_poly_cutoff": 4,
        "heterogeneous_reference": 5,
        "parameter_sweep": 6,
    }
    groups.sort(key=lambda g: (role_order.get(g.role, 99), g.group_id))
    return GroupingResult(groups=groups, source_urls=source_urls, scrape_errors=scrape_errors, audit=audit)
