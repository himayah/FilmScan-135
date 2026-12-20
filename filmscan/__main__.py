"""`python -m filmscan` でアプリケーションを起動するためのエントリーポイント。"""

import sys

from filmscan.app import main

if __name__ == "__main__":
    sys.exit(main())
