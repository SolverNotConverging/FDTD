from FDTD_2D_Hz import FDTD_2D_Hz
from DGTD_common.planar import Planar


class DGTD_2D_Hz(Planar):
    """Triangular nodal P1 Maxwell solver for TEz polarization."""
    suggest_dx_dt = staticmethod(FDTD_2D_Hz.suggest_dx_dt)
    show_FF = FDTD_2D_Hz.show_FF
    plot_fft_results = FDTD_2D_Hz.plot_fft_results
    plot_power_spectrum = FDTD_2D_Hz.plot_power_spectrum
    components = (("Hz", 1), ("Ey", 1), ("Ex", -1))
