"""Skip CUDA-engine tests when their optional runtime is not installed.

The portable Quest exporter tests live under the repository's top-level
tests/ and remain runnable on CPU-only development machines.
"""
try:
    import tinycudann  # noqa: F401
except Exception:
    collect_ignore_glob = ["test_*.py"]
