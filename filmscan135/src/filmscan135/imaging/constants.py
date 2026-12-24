"""画像処理の定数(設計書5章)。寸法は mm。

設計書か参照実装にない値を、ここで新しく作らないこと。枠・ロール・階調の値は、使う段階(M2、M3)で加える。
"""

# ---- 規格(5.1)
PITCH = 4.75  # 送り穴の間隔(長手方向)
ROW_GAP = 28.17  # 左右の孔の列の中心間隔
HOLE_W = 2.80  # 孔の寸法。幅方向
HOLE_L = 1.98  # 孔の寸法。長手方向
FRAME_PITCH = 8 * PITCH  # コマ送り 38mm
STRIP_PPM = 40  # 展開の解像度 [px/mm]

# ---- 線形輝度の係数(4.1)
LUMA_P3 = (0.2290, 0.6917, 0.0793)
LUMA_SRGB = (0.2126, 0.7152, 0.0722)

# ---- 孔の候補(5.2)。px は、縮小した後の画像での値
SCALES = (0.5, 0.25, 1.0)  # 順に試す
SCALE_ENOUGH = 8  # 2列の合計がこれ以上なら、残りの縮尺を試さない
BLOB_LEVELS = range(120, 252, 6)  # 2値化のしきい値
BLOB_AREA = (1500, 25000)
BLOB_FILL = 0.8  # 外接長方形に対する面積
BLOB_ASPECT = (1.1, 1.85)  # 長辺/短辺
BLOB_SAME_PX = 40  # 縦横ともこれ以内なら同じ孔
BLOB_MIN = 6  # 1つの向きの候補がこれ未満なら、列を探さない
SINGLE_ROW_MIN = 5  # 片側の列だけから始めるときの候補の最少数

# ---- 列(5.2)。px は、縮小した後の画像での値
ROW_SPAN_PX = 300  # 直線を決める2点の間隔
ROW_TOL_PX = 8
ROW_SLOPE = 0.25
ROW_MIN = 3

# ---- 最初の射影変換(5.2)
RANSAC_PX = 12.5  # 縮尺で割って使う
ROW_SHIFTS = (-2, -1, 0, 1, 2)  # 2列の番号のずれの候補

# ---- 孔の測定(5.2)
HOLE_INDEX_MAX = 9  # 中央から何番目の孔まで測るか
MEASURE_R = 2.3  # 展開する範囲
MEASURE_CONTRAST = 25  # 孔と周囲の明暗差(8bit)
HOLE_L_TOL = 0.30
HOLE_W_TOL = 0.35

# ---- 当てはめ(5.2)
FIT_ROUNDS = 4
FIT_FULL_MIN = 16  # 孔がこれ以上なら8項、未満なら4項
FIT_RIDGE = 1e-3
FIT_REWEIGHTS = 8
FIT_NOISE_PX = 0.3  # 外れ値の幅 = 1.48×中央値 + これ
HOLES_MIN = 6
