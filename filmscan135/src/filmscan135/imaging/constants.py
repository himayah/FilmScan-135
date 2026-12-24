"""画像処理の定数(設計書5章)。寸法は mm。

設計書か参照実装にない値を、ここで新しく作らないこと。階調の値は、使う段階(M3)で加える。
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
MEASURE_SIDE = 0.5  # 周囲の明るさを測る帯の幅。展開した範囲の、長手方向の両端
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
RMS_MAX = 0.15  # 補正後の残差。超えたら要確認
SHEAR_MAX = 6.0  # 剪断角 [度]。超えたら要確認

# ---- 帯(4.3)
STRIP_MARGIN = 4.5  # 孔の中心から外側へ、帯に含める幅
GRAY_MIN = 3  # 対数をとる前の下限(8bit)
U_LIMIT = 45.0  # 写っている範囲を探す、長手方向の限度

# ---- 段差の評価(4.4、4.5)
STEP_TAU = 0.04  # 粗探索の頭打ち(自然対数輝度)
EDGE_CAP = 0.12  # 精密化の頭打ち
EDGE_TIE = 0.01  # 最高との得点の差がこれ以内なら、同点とみなす
BRIGHT_PENALTY = 1.5  # 縁の外の方が暗いときの減点。未露光部より明るい像はない
BAND = 0.5  # 縁に沿って平均する束の長さ
CURVE_STEP = 0.05  # 傾きと弓の刻み

# ---- 粗探索(4.4)
COARSE_PPM = 20
COARSE_V = (2.4, 25.8)
COARSE_WINDOW = 0.30  # 段差を測る、内外それぞれの幅
COARSE_GAP = 0.05  # 内外それぞれ、縁から空ける幅
COARSE_WIDTHS = (36.2, 37.4)  # コマ長の範囲
COARSE_WIDTH_STEP = 0.1
COARSE_BOW = 0.35
COARSE_STEP = 0.05  # コマの中心の刻み
COARSE_ALT = 1.0  # これより離れた位置を次点とみなす
COARSE_BORDER_PX = 8  # 帯の端からこの範囲の縁は数えない(20px/mm で)

# ---- 精密化(4.5)
REFINE_WINDOW = 0.125  # 段差を測る、内外それぞれの幅
REFINE_STEP = 0.025
LR_V = (2.2, 26.0)
LR_RANGE, LR_TILT, LR_BOW = 0.70, 0.20, 0.45
TB_RANGE_SOLO, TB_RANGE = 0.45, 0.25  # 単独判定 / 最終決定
TB_TILT, TB_BOW = 0.25, 0.10
TB_CORNER = 0.6  # 左右の縁から、使わない幅
TB_HOLE_CLEAR = 1.25  # 孔の中心からこれを超えて離れた列だけを使う

# ---- 既定のロール値(5.1)。基準のコマが足りないとき
FRAME_WIDTH, FRAME_TOP, FRAME_BOTTOM = 36.9, 1.60, 26.45

# ---- 確信度(5.3)
STRONG, WEAK = 0.30, 0.12  # 縁の得点。これ以上なら単独で信頼 / 未満なら使わない
MARGIN_MIN = 0.25  # 次点との得点差
WIDTH_TOL = 0.8  # 片側を推定に置き換える、コマ長の差
WEAK_WIDTH = 0.4  # 弱い縁があるときに許すコマ長の差
CUT_TOL = 0.8  # 縁が写っているとみなす余裕
AGREE = 0.5  # 単独判定との差がこれ以上なら要確認
TB_USE = 0.30  # 上下辺を測定値で決める得点
INSET = 0.10  # 枠の内側を切る幅

# ---- ロール値(5.3)
PHASE_TOL = 0.45  # 位相の許容差。手動の中心の周りを探す範囲と、候補の重なりの判定にも使う
PHASE_SD, TB_SD = 0.15, 0.06  # 置いた向きの判別に使う、ばらつきの目安
MISFIT_MAX = 4  # 1項目の合わなさの上限
TURN_MIN = 2  # 合わなさの差がこれを超えたら逆向き
TURN_ROUNDS = 4
ROLL_MARGIN, ROLL_MIN, ROLL_TB = 0.5, 3, 0.5  # 基準にするコマの、次点との差 / コマ数 / 上下辺の得点
PHASE_IQR = 0.60  # 位相の四分位範囲がこれを超えたら、位相を使わない
MIXED_TOL = 0.60  # 位相がこれ以上ずれた基準コマは、別のフィルムを疑う
MIXED_MIN = 2

# ---- 手動で動かすときの候補(4.7)
CANDIDATE_RANGE = 17.0  # 写真の中央から
