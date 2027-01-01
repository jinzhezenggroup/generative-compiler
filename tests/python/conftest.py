"""Shared pytest fixtures for generative-compiler standalone tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)


@dataclass(frozen=True)
class NativeCxx:
    """Compile standalone native C++ test probes (using ccache when available)."""

    compiler: str
    cache: str | None
    base_dir: Path

    def _env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {**os.environ, "CCACHE_BASEDIR": str(self.base_dir)}
        if extra:
            env.update(extra)
        return env

    @staticmethod
    def _absolute_include_args(args: Sequence[str]) -> list[str]:
        def absolute(directory: str) -> str:
            if directory == "-" or directory.startswith(("=", "$SYSROOT")):
                return directory
            return str(Path(directory).absolute())

        options = ("-I", "-isystem", "-iquote", "-idirafter")
        result = []
        directory_next = False
        for arg in args:
            if directory_next:
                result.append(absolute(arg))
                directory_next = False
            elif arg in options:
                result.append(arg)
                directory_next = True
            else:
                option = next((item for item in options if arg.startswith(item)), None)
                if option and len(arg) > len(option):
                    result.append(option + absolute(arg[len(option) :]))
                else:
                    result.append(arg)
        return result

    def compile_object(
        self,
        source: Path,
        output: Path,
        *,
        args: Sequence[str] = (),
        timeout: int = 120,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        prefix = [self.cache, self.compiler] if self.cache else [self.compiler]
        return subprocess.run(
            [
                *prefix,
                *self._absolute_include_args(args),
                "-c",
                str(source.absolute()),
                "-o",
                str(output.absolute()),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=self._env(env),
            cwd=self.base_dir,
        )

    def link(
        self,
        objects: Iterable[Path],
        output: Path,
        *,
        args: Sequence[str] = (),
        timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.compiler, *map(str, objects), *args, "-o", str(output)],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
        )

    def build_executable(
        self,
        sources: Sequence[Path],
        output: Path,
        *,
        compile_args: Sequence[str] = (),
        link_args: Sequence[str] = (),
        compile_timeout: int = 120,
        link_timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> Path:
        objects = []
        for index, source in enumerate(sources):
            obj = output.parent / f".{output.name}.{index}.o"
            self.compile_object(
                source, obj, args=compile_args, timeout=compile_timeout, env=env
            )
            objects.append(obj)
        self.link(objects, output, args=link_args, timeout=link_timeout, env=env)
        return output

    def build_shared(
        self,
        sources: Sequence[Path],
        output: Path,
        *,
        compile_args: Sequence[str] = (),
        link_args: Sequence[str] = (),
        compile_timeout: int = 120,
        link_timeout: int = 60,
        env: dict[str, str] | None = None,
        jobs: int = 1,
    ) -> Path:
        def compile_one(item: tuple[int, Path]) -> Path:
            index, source = item
            obj = output.parent / f".{output.name}.{index}.o"
            self.compile_object(
                source,
                obj,
                args=(*compile_args, "-fPIC"),
                timeout=compile_timeout,
                env=env,
            )
            return obj

        if jobs > 1:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                objects = list(pool.map(compile_one, enumerate(sources)))
        else:
            objects = list(map(compile_one, enumerate(sources)))
        self.link(
            objects, output, args=("-shared", *link_args), timeout=link_timeout, env=env
        )
        return output


@pytest.fixture(scope="session")
def required_native_cxx(tmp_path_factory: pytest.TempPathFactory) -> NativeCxx:
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("native probe requires a host C++ compiler")
    assert compiler is not None
    cache = shutil.which(os.environ.get("CCACHE", "ccache"))
    return NativeCxx(
        os.path.abspath(compiler),
        os.path.abspath(cache) if cache else None,
        tmp_path_factory.getbasetemp(),
    )


@pytest.fixture(scope="session")
def native_cxx(required_native_cxx: NativeCxx) -> NativeCxx:
    return required_native_cxx
