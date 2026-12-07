"""Shared bundle-rehydration helpers for verify/* diagnostics.

The VAR builders in lifecycle.var cover the three real-yields systems
(System 1 / System 2 / Full) on the 3-axis financial state (cape, spr, y_1).
Bundles produced by an older model version with a different state vector
cannot be reloaded: the precompute and FOC kernels assume the current state
layout, and the older VAR builders no longer exist.

These helpers centralize the reload-time policy:
  * If the bundle's metadata declares a current system code (1/2/full), pick
    the corresponding builder and rebuild the precompute.
  * Otherwise (older system codes or state names), raise a clear error.
"""
from __future__ import annotations

from typing import Any


# State-axis names that only an older model version used. If we see any of
# these in the bundle's predictability_ablation block we know the bundle
# cannot be rehydrated by the current code.
_LEGACY_STATE_NAMES = frozenset({"dp", "cy", "rtb"})

# System codes from the older model version (Roman numerals). The current
# predictability_ablation module rejects these explicitly via
# _RETIRED_SYSTEM_CODES; we mirror that list here so we can produce a
# tailored message before the call ever reaches lifecycle.
_LEGACY_SYSTEM_CODES = frozenset({
    "I", "II", "III", "IV",
    "i", "ii", "iii", "iv",
    "system_i", "system_ii", "system_iii", "system_iv",
    "system_i_iid", "system_ii_no_dp", "system_iii_no_cy",
    "system_iv_full_var",
})


def _legacy_bundle_message(bundle_path: Any, marker: str) -> str:
    return (
        f"Bundle {bundle_path} was produced by an older model version with a "
        f"different financial state vector (marker = {marker!r}) and cannot be "
        "loaded: the current precompute uses the 3-axis state (cape, spr, y_1) "
        "and the older VAR builders no longer exist. Re-solve the bundle with "
        "the current model (see runs/)."
    )


def build_bundle_var_config(metadata: dict, bundle_path: Any = "<bundle>") -> dict:
    """Pick the correct real-yields VAR builder for a bundle's saved metadata.

    Reads metadata.run_config.predictability_ablation.system_code (preferred)
    or falls back to system_label / state_names heuristics. Raises a clear
    error for bundles from an older model version that cannot be rehydrated
    against the current 3-axis precompute.

    The returned dict is the same shape as build_real_full_var_config(...)[0]:
    it can be passed to lifecycle.precompute.build_model.
    """
    from lifecycle.var import (
        build_real_full_var_config_hardcoded,
        build_real_system1_var_config,
        build_real_system2_var_config,
    )

    run_config = (metadata or {}).get("run_config") or {}
    pa = run_config.get("predictability_ablation") or {}
    system_code = pa.get("system_code")
    system_label = pa.get("system_label", "")
    state_names = pa.get("state_names") or ()

    # Legacy detection — anything that looks like an older model version.
    if (
        system_code in _LEGACY_SYSTEM_CODES
        or any(name in _LEGACY_STATE_NAMES for name in state_names)
        or any(s in (system_label or "") for s in ("system_i", "system_ii", "system_iii", "system_iv"))
    ):
        marker = system_code or system_label or repr(state_names)
        raise RuntimeError(_legacy_bundle_message(bundle_path, marker))

    # When the bundle records its term-premium scaling (theta / dataset) AND a
    # system_code, rebuild the *exact* solve-time VAR by re-running the same
    # construction path the overnight launch script used. This is the only
    # rehydration mode that produces a VAR matching the bundle's policy. The
    # hardcoded fallbacks below correspond to the canonical baseline only;
    # for any theta-scaled dataset (e.g. real_eh_lambda lambda=0 which enforces
    # EH coherence on xb, killing Phi[xb,:] and shifting z_bar[xb]) they
    # silently substitute the wrong VAR and bias every downstream diagnostic.
    theta = run_config.get("term_premium_theta")
    dataset = run_config.get("term_premium_dataset")
    if theta is not None and dataset is not None and system_code is not None:
        try:
            from configs._canonical import prepare_canonical_predictability_system
        except Exception:
            prepare_canonical_predictability_system = None
        if prepare_canonical_predictability_system is not None:
            system = prepare_canonical_predictability_system(
                term_premium_theta=float(theta),
                term_premium_dataset=str(dataset),
                system=system_code,
            )
            return system["var_config"]

    # No predictability metadata at all: assume the headline Full real system.
    # This is what the pre-ablation legacy bundles look like at the bundle
    # root level; new bundles should always carry system_code so this path
    # is just a graceful fallback.
    if system_code is None and not state_names:
        return build_real_full_var_config_hardcoded()

    # Map system_code -> builder. State_names cross-checked when available.
    if system_code in ("1", 1, "system_1", "system_1_real"):
        var_config, _, _ = build_real_system1_var_config()
        return var_config
    if system_code in ("2", 2, "system_2", "system_2_real"):
        var_config, _, _ = build_real_system2_var_config()
        return var_config
    if system_code in ("full", "system_full", "full_system", "full_system_real"):
        return build_real_full_var_config_hardcoded()

    # Something we don't recognise. Surface it cleanly.
    raise RuntimeError(
        f"Bundle {bundle_path} has unrecognised predictability_ablation "
        f"metadata: system_code={system_code!r}, system_label={system_label!r}, "
        f"state_names={tuple(state_names)!r}. Update verify/_diag_helpers.py "
        "to dispatch this case."
    )
