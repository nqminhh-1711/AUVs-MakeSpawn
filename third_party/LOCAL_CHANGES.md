# elkai / LKH native build

Source: PyPI `elkai==2.0.1`, sdist SHA-256
`1d8204b85fc960d2619c280e6143b14c1b62e09c532b388fff51e40e18404ba4`.
The distribution contains elkai's modified LKH-3.0.8, not a reimplementation of
Lin-Kernighan. Original license notices remain in `elkai-2.0.1/LICENSE`.

Local changes to `_elkai.c` only repair Python argument-reference management:
`PyArg_ParseTuple` replaces leaked references, and error paths free input strings.
No LKH route-search code is changed. `build_elkai.py` compiles the C extension
with MinGW GCC and the current Python 3.14 import library, working around the
upstream sdist's invalid `project.url` metadata on this environment.

Rebuild from the repository directory on the supplied Windows environment:

```powershell
.\.venv\Scripts\python.exe third_party\build_elkai.py
```

`lkh_routing.py` can also load an installed elkai package. Normal experiment
entry points require native LKH and do not silently fall back to the legacy
exact/heuristic evaluator. Native module paths and binary hashes are saved in
every experimental run's `routing_audit.json`.
