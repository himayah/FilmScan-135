"""例外クラス階層（詳細設計書 9.1節）。"""


class FilmScanError(Exception):
    """本アプリケーション固有の例外の基底クラス。"""


class ImageLoadError(FilmScanError):
    """画像の読み込みに失敗した場合。"""


class UnsupportedFormatError(ImageLoadError):
    """未対応の形式が指定された場合。"""


class HeifDecodeError(ImageLoadError):
    """HEIC/HEIFのデコードに失敗した場合。"""


class InvalidCornersError(FilmScanError):
    """四隅座標の指定が不正な場合（凸四角形でない等）。"""


class SaveError(FilmScanError):
    """ファイル保存に失敗した場合。"""


class InsufficientMemoryError(FilmScanError):
    """処理中にメモリ不足が発生した場合。MemoryErrorを捕捉して送出し直す。"""
