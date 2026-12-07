"""
lifecycle — life-cycle portfolio choice with stocks, long real bonds and real bills.

Core modules:

  model               LifecyclePortfolioModel + utility/tax/bequest helpers
  var                 VAR estimation and state/return partitioning
  discretization      income-process quadrature and state-grid construction
  mortality           earnings-dependent survival calibration
  precompute          build_model() factory + Precompute container
  solver              JAX backward induction (EGM + 2D Newton)
  inf_horizon_solver  infinite-horizon benchmark
  simulation          forward simulation
  diagnostics         terminal-age portfolio diagnostics
  policy_io           policy bundle save/load (saved_runs/<name>/)
  predictability_ablation   full VAR vs restricted-predictor systems
  bootstrap           block-bootstrap inference for the VAR

JAX runtime configuration: this package enables float64 arithmetic and, on a
CPU-only host, exposes one virtual XLA device per core so the solver can pmap
across cores. Both must be set before any ``jax`` import, so they are configured
here at package import time. Users who set ``XLA_FLAGS`` themselves are not
overridden.

Environment variables:

  LIFECYCLE_DISABLE_VIRTUAL_CPUS=1   skip the virtual-device pool (GPU/TPU hosts)
  LIFECYCLE_JAX_CACHE_DIR            persistent compilation cache directory
                                     (default ~/.cache/jax_lifecycle; "" disables)
  LIFECYCLE_JAX_CACHE_MIN_COMPILE_SECS, LIFECYCLE_JAX_CACHE_MAX_SIZE_BYTES
  LIFECYCLE_VERBOSE=1                log the runtime configuration at import
"""

import logging as _logging
import multiprocessing as _mp
import os as _os

_log = _logging.getLogger(__name__)


def _verbose() -> bool:
    return _os.environ.get("LIFECYCLE_VERBOSE", "").lower() in ("1", "true", "yes")


def _configure_xla_devices():
    """Expose ``len(jax.devices()) == cpu_count`` so the JAX solver can pmap
    across virtual devices on a CPU-only host. XLA's CPU backend is
    single-threaded per device, so one virtual device per core is the standard
    pattern for parallelising a pure-JAX workload on CPU.

    On GPU/TPU hosts this flag must NOT be set: ``--xla_force_host_platform_device_count``
    forces XLA's host platform and hides the accelerator. Skipped when:

    - ``XLA_FLAGS`` is already set (user customisation wins);
    - ``JAX_PLATFORMS`` is set to anything that doesn't include ``cpu``;
    - ``LIFECYCLE_DISABLE_VIRTUAL_CPUS=1`` is set (explicit opt-out).
    """
    if "XLA_FLAGS" in _os.environ:
        return
    platforms = _os.environ.get("JAX_PLATFORMS", "").lower()
    if platforms and "cpu" not in [p.strip() for p in platforms.split(",")]:
        return
    if _os.environ.get("LIFECYCLE_DISABLE_VIRTUAL_CPUS", "").lower() in ("1", "true", "yes"):
        return
    try:
        n = _mp.cpu_count()
    except NotImplementedError:
        n = 1
    _os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={n}"


_configure_xla_devices()

import jax as _jax  # noqa: E402

_jax.config.update("jax_enable_x64", True)


def _configure_persistent_cache():
    """Configure JAX's persistent compilation cache (see module docstring)."""
    cache_dir_raw = _os.environ.get(
        "LIFECYCLE_JAX_CACHE_DIR",
        _os.path.expanduser("~/.cache/jax_lifecycle"),
    )
    if cache_dir_raw == "":
        _log.debug("JAX compilation cache disabled (LIFECYCLE_JAX_CACHE_DIR='')")
        return

    cache_dir = _os.path.expanduser(cache_dir_raw)
    try:
        _os.makedirs(cache_dir, exist_ok=True)
    except OSError as exc:
        _log.warning("could not create JAX compilation cache at %s (%s); continuing without it", cache_dir, exc)
        return

    try:
        min_secs = float(_os.environ.get("LIFECYCLE_JAX_CACHE_MIN_COMPILE_SECS", "1.0"))
    except ValueError:
        min_secs = 1.0
    try:
        max_bytes = int(_os.environ.get("LIFECYCLE_JAX_CACHE_MAX_SIZE_BYTES", str(10 * 1024**3)))
    except ValueError:
        max_bytes = 10 * 1024**3

    _jax.config.update("jax_compilation_cache_dir", cache_dir)
    _jax.config.update("jax_persistent_cache_min_compile_time_secs", min_secs)
    _jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    if max_bytes >= 0:
        try:
            _jax.config.update("jax_compilation_cache_max_size_bytes", max_bytes)
        except (AttributeError, KeyError):
            pass  # older JAX versions do not have this option

    size_str = "unlimited" if max_bytes < 0 else f"{max_bytes / 1024**3:.1f} GB"
    _log.debug("JAX compilation cache at %s (min_compile=%ss, max_size=%s)", cache_dir, min_secs, size_str)


_configure_persistent_cache()


def _check_runtime_platform():
    """Log the active JAX platform; warn when GPU intent is signalled but JAX
    only sees the CPU, since that produces a runnable but very slow workload."""
    try:
        devices = _jax.devices()
    except RuntimeError as exc:
        _log.warning("jax.devices() raised: %s. Check the CUDA driver/runtime against the "
                     "installed jax[cuda12] wheel.", exc)
        return
    platforms = sorted({d.platform for d in devices})
    if _verbose():
        print(f"[lifecycle] JAX runtime: {len(devices)} device(s), platform(s)={platforms}", flush=True)

    cpu_only = platforms == ["cpu"]
    gpu_intent = any(_os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"))
    if cpu_only and gpu_intent:
        _log.warning(
            "CUDA environment variables are set but JAX reports CPU only. Likely causes: "
            "plain `jax` installed instead of `jax[cuda12]`, or no NVIDIA driver present. "
            "Run `python -c \"import jax; print(jax.devices())\"` to confirm."
        )


_check_runtime_platform()
