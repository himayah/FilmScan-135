"""アプリ全体設定の読み書き（詳細設計書 6.4節）。"""

from __future__ import annotations

import json
from dataclasses import asdict

from filmscan.core.models import AppSettings, OutputFormat
from filmscan.platform.base import PlatformService

_SETTINGS_FILE_NAME = "app_settings.json"


class AppSettingsRepository:
    def __init__(self, platform_service: PlatformService):
        self._platform_service = platform_service

    def _settings_path(self):
        return self._platform_service.get_app_data_dir() / _SETTINGS_FILE_NAME

    def load(self) -> AppSettings:
        path = self._settings_path()
        if not path.exists():
            return AppSettings()

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return AppSettings()

        return AppSettings(
            default_output_long_edge=raw.get(
                "default_output_long_edge", AppSettings.default_output_long_edge
            ),
            default_jpeg_quality=raw.get(
                "default_jpeg_quality", AppSettings.default_jpeg_quality
            ),
            default_output_format=OutputFormat(
                raw.get("default_output_format", AppSettings.default_output_format.value)
            ),
            last_used_folder=raw.get("last_used_folder"),
            window_geometry=raw.get("window_geometry"),
        )

    def save(self, settings: AppSettings) -> None:
        path = self._settings_path()
        data = asdict(settings)
        data["default_output_format"] = settings.default_output_format.value
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
