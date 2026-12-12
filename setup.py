"""Minimal setuptools entry point reading build version from STEW_ENGINE_BUILD_VERSION."""

import os

from setuptools import setup

setup(version=os.environ.get("STEW_ENGINE_BUILD_VERSION") or "0.1.0.dev0")
