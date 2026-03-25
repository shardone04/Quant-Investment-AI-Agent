"""
utils/common.py
───────────────
프로젝트 공통 유틸리티 — NumpyEncoder 단일 정의
모든 모듈은 이 파일에서 NumpyEncoder를 import하십시오.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


class NumpyEncoder(json.JSONEncoder):
    """NumPy / pandas 타입을 JSON 직렬화 가능하도록 변환."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (pd.Timestamp, datetime, date)):
            return obj.isoformat()
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        return super().default(obj)


def to_json(obj: Any, **kwargs: Any) -> str:
    """NumpyEncoder를 기본으로 사용하는 JSON 직렬화 헬퍼."""
    return json.dumps(obj, cls=NumpyEncoder, ensure_ascii=False, **kwargs)
