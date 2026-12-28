"""アプリ独自の例外。user_message は画面にそのまま出す文言(設計書9章)。"""


class FilmScanError(Exception):
    """str(例外) はログ用の詳しい理由。"""

    user_message = "処理できませんでした"


class ImageLoadError(FilmScanError):
    user_message = "画像を読み込めませんでした"


class LatticeError(FilmScanError):
    user_message = "送り穴を十分に見つけられませんでした"


class RenderError(FilmScanError):
    user_message = "四隅の指定が正しくありません"


class SaveError(FilmScanError):
    user_message = "書き出し先に保存できませんでした"


class SettingsSaveError(FilmScanError):
    user_message = "設定を保存できませんでした"


class WorkerError(FilmScanError):
    user_message = "処理が途中で止まりました。メモリが足りない可能性があります"
