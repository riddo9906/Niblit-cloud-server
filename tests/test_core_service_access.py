from __future__ import annotations

from types import SimpleNamespace

import pytest
from starlette.requests import Request

import app.security as security
from app.problem_details import Problem
