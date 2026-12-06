from FDTD_2D_Ez import FDTD_2D_Ez
from DGTD_common.planar import Planar


class DGTD_2D_Ez(Planar):
    """Triangular nodal P1 Maxwell solver for TMz polarization."""
    suggest_dx_dt = staticmethod(FDTD_2D_Ez.suggest_dx_dt)
    show_FF = FDTD_2D_Ez.show_FF
    plot_fft_results = FDTD_2D_Ez.plot_fft_results
    plot_power_spectrum = FDTD_2D_Ez.plot_power_spectrum
    components = (("Ez", 1), ("Hy", -1), ("Hx", 1))
