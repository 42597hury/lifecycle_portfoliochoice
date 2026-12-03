"""
policy_io.py -- Save and load lifecycle policy-function outputs.

This module is designed for outputs from:
    C_mat, S_mat, B_mat, diagnostics = run_lifecycle_solver(...)

Files written to a bundle directory:
    policy_arrays.npz   (C_mat, S_mat, B_mat)
    diagnostics.pkl     (optional, lossless Python object)
    metadata.json       (human-readable summary + shapes/dtypes)
"""

from __future__ import annotations

import json
import os
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from lifecycle.wealth_grid import (
    DEFAULT_WEALTH_GRID_FILE,
    wealth_grid_hash,
    wealth_grid_spacing_stats,
)


def _atomic_replace(tmp_path: Path, final_path: Path) -> None:
    """Atomic rename helper. On Windows os.replace is atomic for same-volume
    moves; on POSIX it's atomic by spec. Required so a kill mid-write leaves
    the *previous* good file intact (or no file) rather than a half-written
    corrupt one — this matters for multi-second saves of large .npz bundles
    where a SIGKILL during write_zip leaves a non-zip header.
    """
    os.replace(str(tmp_path), str(final_path))


def _atomic_savez_compressed(final_path: Path, **arrays: np.ndarray) -> None:
    """np.savez_compressed wrapper with atomic rename via .tmp sibling.

    np.savez_compressed auto-appends ``.npz`` when given a path that doesn't
    end in ``.npz``; we route the write through a file object so the
    actual temp filename stays exactly ``<final>.npz.tmp`` (no second
    extension), then os.replace into final_path.
    """
    tmp = final_path.with_suffix(final_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _atomic_replace(tmp, final_path)


def _atomic_savez(final_path: Path, **arrays: np.ndarray) -> None:
    """np.savez (uncompressed) wrapper with atomic rename via .tmp sibling."""
    tmp = final_path.with_suffix(final_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _atomic_replace(tmp, final_path)


def _atomic_save(final_path: Path, arr: np.ndarray) -> None:
    """np.save wrapper with atomic rename via .tmp sibling.

    np.save would normally append ``.npy`` to a path that doesn't end in
    ``.npy``; we want the temp file to NOT be confused with the final
    .npy, so we route np.save through a file object opened on the tmp
    path (file-object mode skips the auto-suffix logic).
    """
    tmp = final_path.with_suffix(final_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        with tmp.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _atomic_replace(tmp, final_path)


def _atomic_write_bytes(final_path: Path, data: bytes) -> None:
    tmp = final_path.with_suffix(final_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    _atomic_replace(tmp, final_path)


def _atomic_write_text(final_path: Path, text: str, encoding: str = "utf-8") -> None:
    _atomic_write_bytes(final_path, text.encode(encoding))


def _dictify_namedtuples(value: Any) -> Any:
    """Recursively replace NamedTuple instances with plain dicts.

    Why: bundles are pickled, and a NamedTuple pickles its class identity
    (module + qualname). Storing the data as plain dicts removes any
    dependency on Python module structure, so bundles unpickle without
    needing the lifecycle.* (or legacy `model`) modules to be importable.
    """
    if hasattr(value, "_asdict") and hasattr(value, "_fields"):
        return {k: _dictify_namedtuples(v) for k, v in value._asdict().items()}
    if isinstance(value, dict):
        return {k: _dictify_namedtuples(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_dictify_namedtuples(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_dictify_namedtuples(v) for v in value)
    return value


def _to_jsonable(value: Any) -> Any:
    """Convert values to JSON-friendly representations."""
    if hasattr(value, "_asdict"):
        return {k: _to_jsonable(v) for k, v in value._asdict().items()}
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        arr_meta = {
            "kind": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        # Keep small arrays fully reproducible in metadata while avoiding
        # huge JSON payloads for large solver diagnostics.
        if value.size <= 256:
            arr_meta["values"] = value.tolist()
        return arr_meta
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return repr(value)


def save_policy_bundle(
    output_dir: str | Path,
    C_mat: np.ndarray,
    S_mat: np.ndarray,
    B_mat: np.ndarray,
    diagnostics: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
    compress: bool = True,
    wealth_grid: np.ndarray | None = None,
) -> Path:
    """
    Save policy outputs to disk for reuse.

    Parameters
    ----------
    output_dir
        Directory to write files into.
    C_mat, S_mat, B_mat
        Policy arrays from run_lifecycle_solver.
    diagnostics
        Diagnostics dict from run_lifecycle_solver (optional).
    run_config
        Run-time configuration snapshot (optional), e.g. calibration,
        discretization, solver settings, and VAR configuration.
    overwrite
        If False, raises FileExistsError when target files exist.
    compress
        If True, use np.savez_compressed. If False, use np.savez.

    Returns
    -------
    Path
        The bundle directory path.
    """
    C_mat = np.asarray(C_mat)
    S_mat = np.asarray(S_mat)
    B_mat = np.asarray(B_mat)

    if C_mat.shape != S_mat.shape or C_mat.shape != B_mat.shape:
        raise ValueError(
            "Policy arrays must have identical shapes. "
            f"Got C={C_mat.shape}, S={S_mat.shape}, B={B_mat.shape}"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    arrays_path = out / "policy_arrays.npz"
    diag_path = out / "diagnostics.pkl"
    meta_path = out / "metadata.json"
    wealth_grid_path = out / DEFAULT_WEALTH_GRID_FILE

    paths = [arrays_path, meta_path]
    if diagnostics is not None:
        paths.append(diag_path)
    if wealth_grid is not None:
        paths.append(wealth_grid_path)
    if not overwrite:
        existing = [p for p in paths if p.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing files: "
                + ", ".join(str(p) for p in existing)
            )

    # Validate wealth grid BEFORE writing any artefact so we never produce a
    # partial bundle on bad input.
    wealth_grid_arr = None
    if wealth_grid is not None:
        wealth_grid_arr = np.ascontiguousarray(wealth_grid, dtype=np.float64)
        if wealth_grid_arr.ndim != 1:
            raise ValueError(
                f"wealth_grid must be one-dimensional; got {wealth_grid_arr.shape}."
            )
        if wealth_grid_arr.size != C_mat.shape[-1]:
            raise ValueError(
                f"wealth_grid size {wealth_grid_arr.size} does not match "
                f"policy wealth axis {C_mat.shape[-1]}."
            )

    # All writes go through atomic .tmp + os.replace so an interrupt mid-
    # write (SIGKILL, reboot, OOM) leaves the *previous* good bundle
    # intact rather than a half-written zip that fails to load on resume.
    if compress:
        _atomic_savez_compressed(
            arrays_path, C_mat=C_mat, S_mat=S_mat, B_mat=B_mat,
        )
    else:
        _atomic_savez(
            arrays_path, C_mat=C_mat, S_mat=S_mat, B_mat=B_mat,
        )

    if wealth_grid_arr is not None:
        _atomic_save(wealth_grid_path, wealth_grid_arr)

    if diagnostics is not None:
        diag_payload = pickle.dumps(
            _dictify_namedtuples(diagnostics),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        _atomic_write_bytes(diag_path, diag_payload)

    # Wealth-dynamics spec — drawn from run_config.solver_config if present;
    # otherwise tagged "ccv_log" (the only spec the JAX solver accepts).
    # Storing this at the top of the metadata makes it cheap to verify at
    # load time that the simulator/diagnostics are run under the same spec
    # the solver used.
    spec = "ccv_log"
    if run_config is not None:
        sc = run_config.get("solver_config") if isinstance(run_config, dict) else None
        if isinstance(sc, dict):
            spec = sc.get("wealth_dynamics_spec", spec)
        elif sc is not None and hasattr(sc, "wealth_dynamics_spec"):
            spec = getattr(sc, "wealth_dynamics_spec", spec)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "array_file": arrays_path.name,
        "diagnostics_file": diag_path.name if diagnostics is not None else None,
        "shape": list(C_mat.shape),
        "dtype_C": str(C_mat.dtype),
        "dtype_S": str(S_mat.dtype),
        "dtype_B": str(B_mat.dtype),
        "compressed": bool(compress),
        "wealth_dynamics_spec": str(spec),
    }
    if wealth_grid_arr is not None:
        grid_hash = wealth_grid_hash(wealth_grid_arr)
        grid_kind = None
        grid_source = None
        if diagnostics is not None:
            grid_kind = diagnostics.get("wealth_grid_kind")
            grid_source = diagnostics.get("wealth_grid_source")
        if grid_kind is None and run_config is not None:
            disc_cfg = run_config.get("discretization_config") if isinstance(run_config, dict) else None
            if isinstance(disc_cfg, dict):
                grid_kind = "custom" if disc_cfg.get("wealth_grid_path") is not None else "log1p"
                grid_source = disc_cfg.get("wealth_grid_path")
        grid_kind = "custom" if grid_kind is None else str(grid_kind)
        stats = wealth_grid_spacing_stats(wealth_grid_arr)
        metadata.update({
            "wealth_grid_file": wealth_grid_path.name,
            "wealth_grid_hash": grid_hash,
            "wealth_grid_kind": grid_kind,
            "wealth_grid_source": None if grid_source is None else str(grid_source),
            "wealth_grid_min": float(wealth_grid_arr[0]),
            "wealth_grid_max": float(wealth_grid_arr[-1]),
            "wealth_grid_n": int(wealth_grid_arr.size),
            "wealth_grid_min_diff64": stats["min_diff64"],
            "wealth_grid_min_diff32": stats["min_diff32"],
            "wealth_grid_min_rel_diff32": stats["min_rel_diff32"],
            "wealth_grid_n_nonpositive_diff32": stats["n_nonpositive_diff32"],
        })
    if diagnostics is not None:
        metadata["diagnostics_summary"] = _to_jsonable(diagnostics)
    if run_config is not None:
        metadata["run_config"] = _to_jsonable(run_config)

    _atomic_write_text(meta_path, json.dumps(metadata, indent=2))

    return out


def load_policy_bundle(
    bundle_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None, dict[str, Any]]:
    """
    Load policy arrays and diagnostics from a saved bundle.

    Returns
    -------
    tuple
        (C_mat, S_mat, B_mat, diagnostics_or_none, metadata_dict)
    """
    bundle = Path(bundle_dir)
    arrays_path = bundle / "policy_arrays.npz"
    diag_path = bundle / "diagnostics.pkl"
    meta_path = bundle / "metadata.json"

    if not arrays_path.exists():
        raise FileNotFoundError(f"Missing policy arrays file: {arrays_path}")

    with np.load(arrays_path, allow_pickle=False) as data:
        C_mat = data["C_mat"]
        S_mat = data["S_mat"]
        B_mat = data["B_mat"]

    diagnostics = None
    if diag_path.exists():
        try:
            with diag_path.open("rb") as f:
                diagnostics = pickle.load(f)
        except Exception as exc:
            warnings.warn(
                f"Could not load diagnostics from {diag_path.name}: {exc}. "
                "Continuing with arrays + metadata only."
            )

    metadata: dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

    # State-ordering guard: warn if the bundle was produced under a different
    # state_indices than the current lifecycle.var default.  Prevents silent
    # column mislabelling when an old (y_1, spr, cy) bundle is loaded after the
    # 2026-04-30 reorder default to (cy, spr, y_1).
    try:
        from lifecycle.var import build_nominal_system1_var_config as _bn
        import inspect as _inspect
        _default_state_indices = list(
            _inspect.signature(_bn).parameters["state_indices"].default
        )
        _bundle_var_cfg = (
            metadata.get("run_config", {}).get("var_config", {}) if metadata else {}
        )
        _bundle_state_indices = _bundle_var_cfg.get("state_indices")
        if (
            _bundle_state_indices is not None
            and list(_bundle_state_indices) != _default_state_indices
        ):
            warnings.warn(
                f"Bundle '{bundle.name}' was solved with state_indices="
                f"{list(_bundle_state_indices)}, but the current lifecycle.var default is "
                f"{_default_state_indices}. The bundle's state_grid columns are in "
                f"the OLD order; do not mix with arrays from a freshly-built "
                f"Precompute under the current default. Re-solve to migrate."
            )
    except Exception:
        # Guard is advisory; never block a load on an inspection failure.
        pass

    return C_mat, S_mat, B_mat, diagnostics, metadata


def _sanitize_label(label: str) -> str:
    """Convert a human-readable label to a safe filename stem."""
    safe = label.strip().lower()
    for ch in (" ", "+", "/", "\\"):
        safe = safe.replace(ch, "_")
    # collapse repeated underscores
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_")


def save_sim_data(
    bundle_dir: str | Path,
    sim_data: dict[str, Any],
    label: str,
    sim_config: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Save simulation output arrays and metadata into a bundle's sims/ folder.

    Parameters
    ----------
    bundle_dir
        The solver bundle directory (must already exist with policy_arrays.npz).
    sim_data
        Dict returned by ``simulate_lifecycle()``.
    label
        Human-readable name, e.g. ``"baseline"`` or ``"high dp + high yield"``.
    sim_config
        Simulation configuration snapshot (seed, n_simulations, etc.).
    overwrite
        If False, raises FileExistsError when target files exist.

    Returns
    -------
    Path
        The .npz file that was written.
    """
    bundle = Path(bundle_dir)
    if not (bundle / "policy_arrays.npz").exists():
        raise FileNotFoundError(
            f"No policy_arrays.npz in {bundle}. Save solver output first."
        )

    sims_dir = bundle / "sims"
    sims_dir.mkdir(exist_ok=True)
    # Also create figs/ directory for future use
    (bundle / "figs").mkdir(exist_ok=True)

    safe = _sanitize_label(label)
    arrays_path = sims_dir / f"{safe}.npz"
    meta_path = sims_dir / f"{safe}_meta.json"

    if not overwrite:
        existing = [p for p in (arrays_path, meta_path) if p.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing sim files: "
                + ", ".join(str(p) for p in existing)
            )

    # Separate numpy arrays from non-array entries
    array_kw = {}
    non_array = {}
    for k, v in sim_data.items():
        if isinstance(v, np.ndarray):
            array_kw[k] = v
        else:
            non_array[k] = v

    _atomic_savez_compressed(arrays_path, **array_kw)

    metadata = {
        "label": label,
        "safe_label": safe,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bundle_dir": str(bundle),
        "array_keys": sorted(array_kw.keys()),
        "array_shapes": {k: list(v.shape) for k, v in array_kw.items()},
        "non_array_fields": _to_jsonable(non_array),
    }
    if sim_config is not None:
        metadata["sim_config"] = _to_jsonable(sim_config)

    _atomic_write_text(meta_path, json.dumps(metadata, indent=2))

    return arrays_path


def load_sim_data(
    bundle_dir: str | Path,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Load a saved simulation from a bundle's sims/ folder.

    Returns
    -------
    tuple
        (sim_data_dict, sim_metadata)
    """
    bundle = Path(bundle_dir)
    safe = _sanitize_label(label)
    arrays_path = bundle / "sims" / f"{safe}.npz"
    meta_path = bundle / "sims" / f"{safe}_meta.json"

    if not arrays_path.exists():
        available = list_sims(bundle)
        raise FileNotFoundError(
            f"No sim '{label}' (file: {safe}.npz) in {bundle / 'sims'}. "
            f"Available sims: {available}"
        )

    sim_data: dict[str, Any] = {}
    with np.load(arrays_path, allow_pickle=False) as data:
        for k in data.files:
            sim_data[k] = data[k]

    metadata: dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

    # Restore non-array fields (e.g. 'label')
    if "non_array_fields" in metadata:
        for k, v in metadata["non_array_fields"].items():
            if k not in sim_data:
                sim_data[k] = v

    return sim_data, metadata


def list_sims(bundle_dir: str | Path) -> list[str]:
    """
    List available simulation labels in a bundle's sims/ folder.

    Returns
    -------
    list[str]
        Labels derived from filenames (e.g. ``["baseline", "high_dp_high_yield"]``).
    """
    sims_dir = Path(bundle_dir) / "sims"
    if not sims_dir.exists():
        return []
    return sorted(
        p.stem for p in sims_dir.glob("*.npz")
    )
