"""
The engine's identity, which every run result carries so that a figure can be traced to the code
and the libraries that computed it (I-87): who computed it (the engine, or ORE as an engine:
decision A-30), the package's version, the git revision of the source tree (and whether it had
uncommitted changes), the fingerprint of the engine's source files, and the versions of jax, jaxlib
and ORE, whose releases move numbers (the ORE-parity tolerances were verified against
`constraints.txt`'s pins).

Read once per process: the libraries cannot change under a running process, and the source
tree is the one it imported. Outside a git checkout (an installed wheel) the revision is None;
the source fingerprint is always there, so two results computed by the same source files are
known to be, committed or not (an earlier run reused as a comparison's oracle,
`engine.api.comparisons`).
"""
import functools
import hashlib
import subprocess
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Optional

#: The distribution names whose versions are recorded.
_ENGINE, _ORE = "jax-risk-engine", "open-source-risk-engine"
#: The engine's name in its identity (ORE as an engine is `engine.ore.run.NAME`).
NAME = "jax-risk-engine"
#: The engine package's directory, whose source files `source_sha256` reads.
_PACKAGE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EngineIdentity:
    """What computed a result. `name` is who (`NAME`, or `"ore"`); `revision` the git commit of
    the engine's source tree, None outside a checkout; `modified` whether tracked files differed
    from it (None without a revision), in which case the revision alone does not reproduce the
    result; `source_sha256` the fingerprint of the engine package's source files (`source_sha256`)."""
    version: str
    revision: Optional[str]
    modified: Optional[bool]
    jax: str
    jaxlib: str
    ore: str
    name: str = NAME
    source_sha256: str = ""


@functools.lru_cache(maxsize=1)
def engine_identity() -> EngineIdentity:
    """This process's `EngineIdentity` (see the module docstring)."""
    revision = _git("rev-parse", "HEAD")
    modified = None if revision is None else bool(_git("status", "--porcelain", "--untracked-files=no"))
    return EngineIdentity(version=_version(_ENGINE), revision=revision, modified=modified, jax=_version("jax"),
                          jaxlib=_version("jaxlib"), ore=_version(_ORE), source_sha256=source_sha256())


def source_sha256(package: Path = _PACKAGE) -> str:
    """The SHA-256 of the engine package's Python files: each one's path under the package and its
    bytes, line endings read as `\\n` (a Windows and a Linux checkout of one commit agree)."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def _git(*args: str) -> Optional[str]:
    """`git <args>`'s output in the engine's source tree, None if it is not a checkout or git
    is not installed."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None
