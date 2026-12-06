import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from DGTD_1D import DGTD_1D
from DGTD_2D_Ez import DGTD_2D_Ez
from DGTD_2D_Hz import DGTD_2D_Hz


class Maxwell(unittest.TestCase):
    def test_traveling_wave_converges_with_local_steps(self):
        errors = []
        for n in (20, 40, 80):
            z = np.r_[np.linspace(0, .5, n+1), np.linspace(.5, 1, n//4+1)[1:]]
            sim = DGTD_1D(1., len(z)-1, 1e7, 40, nodes=z, dt=.25/(3e8*40))
            sim.periodic = "x"
            x = sim.z_Ey
            sim.Ey[:] = np.sin(2*np.pi*x) + .3
            sim.Hx[:] = -sim.Ey
            integral = np.diff(z) @ sim.Ey.mean(axis=1)
            sim.run(is_include_history=False, progress=False)
            self.assertGreater(np.ptp(sim.lts_levels), 0)
            self.assertAlmostEqual(np.diff(z) @ sim.Ey.mean(axis=1), integral, places=13)
            ref = np.sin(2*np.pi*(x-sim.c0*sim.time)) + .3
            errors.append(np.sqrt(np.mean((sim.Ey-ref)**2)))
        self.assertTrue(np.all(np.array(errors[:-1])/errors[1:] > 3.5), errors)

    def test_dielectric_fresnel_coefficients(self):
        sim = DGTD_1D(1., 120, 1e8, 260, dt=1/(300*3e8))
        sim.add_material("glass", epsilon_r=4)
        sim.add_object(material="glass", region=(.5, 1.))
        sim.set_boundary()
        sim.Ey[:] = np.exp(-((sim.z_Ey-.25)/.05)**2)
        sim.Hx[:] = -sim.Ey
        sim.add_point_monitor(.35)
        sim.add_point_monitor(.62)
        sim.run(is_include_history=False, progress=False)
        self.assertAlmostEqual(sim.monitor_results[0]["Ey"].min(), -1/3, delta=.012)
        self.assertAlmostEqual(sim.monitor_results[1]["Ey"].max(), 2/3, delta=.025)

    def test_uniform_dispersive_relaxation(self):
        # Uniform periodic fields eliminate all spatial derivatives. For each
        # material compare the coupled constitutive response to exp(A t).
        from scipy.linalg import expm
        for poles, matrix in [
            (dict(debye=dict(delta_epsilon=2., tau=1e-9)), [[-2, 1], [2, -1]]),
            (dict(drude=dict(omega_p=2e9, gamma=1e9)), [[0, -1], [4, -1]]),
            (dict(lorentz=dict(delta_epsilon=2., omega_0=1e9, gamma=1e9)),
             [[0, 0, -1], [0, 0, 1], [2, -1, -1]]),
        ]:
            sim = DGTD_1D(1., 5, 1e7, 100, dt=1e-11)
            sim.periodic = "x"
            sim.add_material("medium", **poles)
            sim.add_object(material="medium", region=slice(None))
            sim.Ey[:] = 1.
            sim.run(is_include_history=False, progress=False)
            expected = expm(np.array(matrix)*sim.time*1e9)[0, 0]
            np.testing.assert_allclose(sim.Ey, expected, atol=3e-5)

    def test_tfsf_and_modal_sources(self):
        backends = ["cpu", "cuda"] if os.getenv("FDTD_TEST_REAL_CUDA") == "1" else ["cpu"]
        for cls in (DGTD_2D_Ez, DGTD_2D_Hz):
            for kind, axis, broadband in (("sftf",0,False), ("waveguide-x",0,False),
                                          ("waveguide-y",1,True)):
                traces = []
                for backend in backends:
                    if kind == "sftf":
                        sim = cls(.12,.12,32,32,3e9,220,dt=3e-12,backend=backend)
                        sim.set_boundary(*["absorbing"]*4)
                        sim.add_source(kind,(.025,.095),(.025,.095),angle=.34,t0=1.3e-10,tw=5e-11)
                        sim.add_point_monitor(.105,.07)
                        sim.add_point_monitor(.06,.06)
                    else:
                        size = (.1,.2,18,36) if axis else (.2,.1,36,18)
                        sim = cls(*size,8e9,256,dt=3e-12,backend=backend)
                        walls = ["PEC","PEC","absorbing","absorbing"]
                        sim.set_boundary(*(walls if axis else walls[::-1]))
                        coords = ((0.,.1),.1) if axis else (.1,(0.,.1))
                        sim.add_source(kind,*coords,t0=1.7e-10,tw=5e-11,f_min=6e9,f_max=9e9,
                            broadband=broadband,frequency_mode_pairs=[(4e9,0),(12e9,0)] if broadband else None)
                        sim.add_point_monitor(*((.05,.07) if axis else (.07,.05)))
                        sim.add_point_monitor(*((.05,.13) if axis else (.13,.05)))
                    sim.run(is_include_history=False,progress=False)
                    signal = np.stack([m[sim.components[0][0]][:,0] for m in sim.monitor_results])
                    self.assertGreater(abs(signal[1]).max(), .3)
                    self.assertLess(abs(signal[0]).max(), .08*abs(signal[1]).max())
                    if kind != "sftf":
                        freq = 4e9 if broadband else 7.5e9
                        analytic = np.sqrt(1-(sim.c0/(2*.1*freq))**2) if cls == DGTD_2D_Ez else 1.
                        self.assertAlmostEqual(sim.sources[0]["n_eff"], analytic, delta=.002)
                    traces.append(signal)
                if len(traces) == 2:
                    np.testing.assert_allclose(*traces, rtol=1e-9, atol=5e-12)

    def test_gmsh_cavity_modes(self):
        for cls, mode in [(DGTD_2D_Ez, np.sin), (DGTD_2D_Hz, np.cos)]:
            errors = []
            for n in (6, 12):
                sim = cls(1., 1., n, n, 1e7, 50, dt=.35/(3e8*50))
                x, y = sim.mesh.nodes.transpose(2, 0, 1)
                initial = mode(np.pi*x)*mode(np.pi*y)
                field = getattr(sim, sim.components[0][0])
                field[:] = initial
                sim.run(is_include_history=False, progress=False)
                ref = initial*np.cos(np.pi*np.sqrt(2)*sim.c0*sim.time)
                errors.append(np.sqrt(np.mean((field-ref)**2)))
            self.assertLess(errors[1], errors[0]/3)
            self.assertLess(errors[1], .002)

    def test_absorption_and_local_steps(self):
        peaks = []
        for absorb in (False, True):
            sim = DGTD_2D_Ez(1., .4, 32, 12, 1e8, 240, dt=1/(3e8*180))
            sim.periodic = "y"
            if absorb:
                sim.add_PML(6, direction="x", kappa_max=1, alpha_max=0, R0=1e-4)
            x = sim.mesh.nodes[..., 0]
            sim.Ez[:] = np.exp(-((x-.4)/.08)**2)
            sim.Hy[:] = -sim.Ez
            sim.add_point_monitor(.5, .2)
            sim.run(is_include_history=False, progress=False)
            peaks.append(abs(sim.monitor_results[0]["Ez"][140:]).max())
        self.assertLess(peaks[1], .01*peaks[0])
        self.assertGreater(np.ptp(sim.lts_levels), 0)

    def test_far_field_from_outgoing_plane_trace(self):
        points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        mesh = (points, np.array([[0, 1, 2], [0, 2, 3]]))
        for cls in (DGTD_2D_Ez, DGTD_2D_Hz):
            s = cls(1., 1., 2, 2, 1e9, 16, dt=1e-11, mesh=mesh)
            times = np.arange(s.Nt)*s.dt
            freq = 1/(s.Nt*s.dt)
            wave = np.cos(2*np.pi*freq*times)[:, None]
            scalar, _ = s.components[0]
            flux, sign = s.components[1]
            s.monitor_results = [dict(index=0, orientation="vertical", time=times,
                                      spacing=.2, points=np.array([[.75, .35]]),
                                      **{scalar: wave, flux: sign*wave})]
            ff = s.NF2FF(right=0, freqs=[freq], nphi=4)
            pattern = ff["Etheta" if cls is DGTD_2D_Ez else "Ephi"][0]
            self.assertGreater(abs(pattern[0]), 0)
            self.assertLess(abs(pattern[2]), 1e-12*abs(pattern[0]))

    def test_checkpoint_continues_pml_and_sources(self):
        sim = DGTD_2D_Ez(.1, .1, 8, 8, 1e9, 12)
        sim.add_PML(2)
        sim.add_source("point", .035, .04, t0=0)
        sim.add_line_monitor(.055, (.01, .09), index=2)
        sim.run(record_stride=3, progress=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"field.pkl"
            sim.save(path, include_histories=False)
            restarted = DGTD_2D_Ez.load(path)
            self.assertEqual(restarted.Nt_rec, 0)
            restarted.run(progress=False)
        sim.run(progress=False)
        np.testing.assert_array_equal(restarted.Ez, sim.Ez)
        np.testing.assert_array_equal(restarted._pml_memory, sim._pml_memory)
        np.testing.assert_array_equal(restarted.monitor_results[0]["Ez"], sim.monitor_results[0]["Ez"])
        self.assertTrue(np.isfinite(sim.power_spectrum(2, [1e9], 0)["power"]).all())

    def test_import_gmsh_with_sparse_tags(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"square.msh"
            path.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n"
                            "90 0 .1 0\n10 0 0 0\n50 .1 .1 0\n25 .1 0 0\n"
                            "$EndNodes\n$Elements\n2\n1 2 2 0 1 10 25 50\n"
                            "2 2 2 0 1 10 50 90\n$EndElements\n")
            sim = DGTD_2D_Hz(.1, .1, 8, 8, 1e9, 3, mesh=path)
            self.assertAlmostEqual(sim.mesh.volume.sum(), .01)
            self.assertEqual(np.count_nonzero(sim.mesh.mates >= 0), 2)

    @unittest.skipUnless(os.getenv("FDTD_TEST_REAL_CUDA") == "1", "requires CUDA hardware")
    def test_cuda_matches_cpu_with_histories_monitors_and_lts(self):
        for cls in (DGTD_1D, DGTD_2D_Ez, DGTD_2D_Hz):
            runs = []
            for backend in ("cpu", "cuda"):
                if cls == DGTD_1D:
                    z = np.r_[np.linspace(0, .04, 17), np.linspace(.04, .1, 7)[1:]]
                    s = cls(.1, len(z)-1, 1e9, 21, nodes=z, backend=backend)
                    s.set_boundary("PEC", "absorbing")
                    s.add_source(.045, t0=0)
                    s.add_point_monitor(.03)
                else:
                    mesh = None if not runs else (runs[0].mesh.points, runs[0].mesh.cells)
                    s = cls(.1, .1, 7, 7, 1e9, 21, mesh=mesh, backend=backend)
                    s.add_PML(2)
                    s.add_material("film", epsilon_r=(2, 4, 3), sigma_e=.02,
                                   debye={"delta_epsilon": 1., "tau": 1e-10},
                                   drude={"omega_p": 1e10},
                                   lorentz={"delta_epsilon": .4, "omega_0": 2e10})
                    s.add_rectangle(material="film", x_position=(.04,.07), y_position=(0.,.1))
                    s.add_circle(material="PEC", center=(.07,.07), radius=.018)
                    s.add_source("line-soft", (.02,.08), .035, t0=0.)
                    s.add_line_monitor(.043, (.01,.09), index=3)
                s.run(record_stride=4, progress=False)
                self.assertGreater(np.ptp(s.lts_levels), 0)
                runs.append(s)
            a, b = runs
            for name, _ in a.components:
                for key in (name, name+"_history"):
                    np.testing.assert_allclose(getattr(a,key), getattr(b,key), atol=1e-12, rtol=2e-12)
                np.testing.assert_allclose(a.monitor_results[0][name], b.monitor_results[0][name],
                                           atol=1e-12, rtol=2e-12)
            if cls != DGTD_1D:
                density = "Dz" if cls == DGTD_2D_Ez else "Bz"
                np.testing.assert_allclose(getattr(a, density), getattr(a, density+"_history")[-1], atol=1e-13)
                np.testing.assert_allclose(getattr(a, density+"_history"), getattr(b, density+"_history"),
                                           atol=1e-12, rtol=2e-12)
                np.testing.assert_allclose(a.calculate_line_monitor_power_fft(3)["power"],
                                           b.calculate_line_monitor_power_fft(3)["power"], atol=1e-17)
