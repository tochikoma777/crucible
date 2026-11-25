"""L5: FastAPI service exposing Run Records.

Importing this package stays dependency-free; the FastAPI app lives in
``api.app`` and is imported only by the server or its HTTP tests.
"""

from api.contract import chart_payload, record_dict, runs_payload

__all__ = ["chart_payload", "record_dict", "runs_payload"]
