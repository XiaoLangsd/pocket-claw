"""全量导入自检：任何一个模块 import 失败都会在这里炸出来。"""
import importlib
import pkgutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["apps", "packages"]


def _iter_modules(pkg_name: str):
    pkg = importlib.import_module(pkg_name)
    yield pkg_name
    for info in pkgutil.walk_packages(pkg.__path__, prefix=f"{pkg_name}."):
        yield info.name


def test_all_modules_importable():
    failures = []
    for top in PACKAGES:
        for name in _iter_modules(top):
            try:
                importlib.import_module(name)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{name}: {exc}")
    assert not failures, "以下模块导入失败:\n" + "\n".join(failures)
