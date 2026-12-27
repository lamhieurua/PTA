"""
Gói mô-đun Kỹ thuật Khai thác Dầu khí, Phân tích Nút & Thử Vỉa Tiên Tiến (Production & PTA Suite).
Tích hợp các tiêu chuẩn phần mềm dầu khí hàng đầu thế giới (KAPPA Saphir, KAPPA Topaze, Petex PROSPER):
1. Phân tích Điểm Nút (Nodal Analysis): IPR (Darcy, Vogel, Composite Vogel, Fetkovich), VLP (Beggs & Brill), Gilbert Choke.
2. Khai thác Gas Lift: Cơ chế van IPO/PPO, Đường cong GLPC, Tối ưu hóa kinh tế, Chuỗi van xả áp Unloading.
3. Thu gom & Xử lý bề mặt: Định cỡ bình tách API 12J, Thủy lực dòng đa pha Beggs & Brill, Slug Catcher.
4. Chuẩn KAPPA Saphir: Đường cong chuẩn giải tích Gringarten-Bourdet, Hồi quy phi tuyến Levenberg-Marquardt.
5. Chuẩn Petex PROSPER: Tương quan nhiệt động học Black-Oil PVT, Ma trận phân tích độ nhạy đa biến Nodal.
6. Chuẩn KAPPA Topaze: Phân tích thử vỉa dài hạn RTA, Cân bằng vật chất động FMB, Ước tính trữ lượng OOIP.
"""

from .nodal_analysis import (
    DarcyIPR,
    VogelIPR,
    CompositeVogelIPR,
    FetkovichGasIPR,
    VerticalLiftPerformance,
    GilbertChoke,
    NodalAnalysisSolver,
    NodalOperatingPoint
)
from .gas_lift import (
    GasLiftValves,
    GasLiftPerformanceCurve,
    GasLiftEconomicOptimizer,
    UnloadingDesign
)
from .surface_facility import (
    SeparatorSizing,
    MultiphaseFlowPipeline,
    SlugCatcherSizing
)
from .kappa_saphir import (
    KappaSaphirTypeCurveEngine,
    KappaSaphirNonlinearRegressor,
    TypeCurveMatchResult
)
from .petex_prosper import (
    PetexProsperPVTEngine,
    PetexProsperSensitivityAnalyzer,
    BlackOilPVTProperties,
    SensitivityRunPoint
)
from .kappa_topaze import (
    KappaTopazeRTAEngine,
    RTAResult
)
from .cmg_petrel_prosper_advanced import (
    CMGSimulatorEngine,
    PetrelEclipseEngine,
    ProsperAdvancedMultiphaseEngine
)

__all__ = [
    'DarcyIPR',
    'VogelIPR',
    'CompositeVogelIPR',
    'FetkovichGasIPR',
    'VerticalLiftPerformance',
    'GilbertChoke',
    'NodalAnalysisSolver',
    'NodalOperatingPoint',
    'GasLiftValves',
    'GasLiftPerformanceCurve',
    'GasLiftEconomicOptimizer',
    'UnloadingDesign',
    'SeparatorSizing',
    'MultiphaseFlowPipeline',
    'SlugCatcherSizing',
    'KappaSaphirTypeCurveEngine',
    'KappaSaphirNonlinearRegressor',
    'TypeCurveMatchResult',
    'PetexProsperPVTEngine',
    'PetexProsperSensitivityAnalyzer',
    'BlackOilPVTProperties',
    'SensitivityRunPoint',
    'KappaTopazeRTAEngine',
    'RTAResult',
    'CMGSimulatorEngine',
    'PetrelEclipseEngine',
    'ProsperAdvancedMultiphaseEngine'
]
