"""ログ初期化モジュール（詳細設計書 9.5節）。"""

from __future__ import annotations

import logging
import logging.handlers

from filmscan.platform.base import PlatformService

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_MAX_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


def setup_logging(platform_service: PlatformService) -> None:
    log_dir = platform_service.get_log_dir()
    log_path = log_dir / "filmscan.log"

    handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
