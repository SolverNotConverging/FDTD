import os
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from DGTD_1D import DGTD_1D
from DGTD_2D_Ez import DGTD_2D_Ez
from DGTD_2D_Hz import DGTD_2D_Hz


class Maxwell(unittest.TestCase):
    def test_port_inherits_final_volume_order_and_integrates_mixed_orders(self):
        for cls in (DGTD_2D_Ez, DGTD_2D_Hz):
            s = cls(.1,.1,24,24,12e9,2)
            for options in ({}, {"port_order": 2}):
                s.add_source("waveguide-x", .045, (0., .1), f_min=12e9, **options)
            mesh = s.mesh(element_order=4)
            self.assertEqual(mesh.nodes.shape[1], 15)
            s.run(progress=False)
            for port, order in zip(s.sources, (4, 2)):
                self.assertEqual(port["port_order"], order)
                self.assertEqual(len(port["mode_positions"]), 5*len(port["locations"]))
                exact = np.sqrt(1-(s.c0/(2*.1*12e9))**2) if cls == DGTD_2D_Ez else 1.
                self.assertAlmostEqual(port["n_eff"], exact, places=6)

    def test_reference_mass_and_derivatives(self):
        from math import factorial
        from DGTD_common.basis import reference
        for dim, order in product((1, 2), (3, 4)):
            basis = reference(dim, order)
            coords = basis.barycentric[:, 1:]
            for powers in basis.powers:
                nodal = np.prod(coords**powers, axis=1)
                doubles = [2*int(k) for k in powers]
                exact = factorial(dim)*np.prod([factorial(k) for k in doubles])/factorial(dim+sum(doubles))
                self.assertAlmostEqual(nodal @ basis.mass @ nodal, exact, places=13)
                for d in range(dim):
                    exponent = powers.copy()
                    exponent[d] = max(0, powers[d]-1)
                    grad = powers[d]*np.prod(coords**exponent, axis=1)
                    np.testing.assert_allclose(basis.derivatives[d] @ nodal, grad, atol=2e-13)

    def test_high_order_port_on_coarser_elements(self):
        errors = []
        for order in (1, 3, 4):
            s = DGTD_2D_Ez(.1,.1,30,30,12e9,2)
            options = {} if order == 3 else {"port_order": order}
            s.add_source("waveguide-x", .045, (0.,.1), f_min=12e9, f_max=12e9,
                         mode_index=3, **options)
            s.run(progress=False)
            port = s.sources[0]
            exact = np.sqrt(1-(4*s.c0/(2*.1*12e9))**2)
            errors.append(abs(port["n_eff"]-exact))
            self.assertEqual(port["port_order"], order)
            self.assertLessEqual(len(port["port_element_edges"])-1, int(np.ceil(30/order)))
            shape = np.sin(4*np.pi*port["mode_positions"]/.1)
            profile = port["scalar_profile"]
            correlation = abs(shape @ profile)/(np.linalg.norm(shape)*np.linalg.norm(profile))
            self.assertGreater(correlation, .999)
        self.assertLess(errors[1], errors[0]/100)
        self.assertLess(errors[2], errors[1])

    def test_conformal_circle_and_local_steps(self):
        from DGTD_common.operators import assemble
        for cls, kind in [(DGTD_2D_Ez, "PEC"), (DGTD_2D_Hz, "PMC")]:
            sim = cls(.12, .12, 18, 18, 5e9, 4)
            sim.add_PML(2)
            sim.add_source("point", .025, .06, t0=0.)
            sim.add_circle(material=kind, center=(.06, .06), radius=.01)
            mesh = sim.mesh(geometry_tolerance=1e-5)
            self.assertIs(mesh, sim.mesh())
            c, f = np.where(mesh.face_wall == sim._wall_code(kind))
            ends = mesh.nodes[c[:, None], mesh.face_vertices[f]] - .06
            np.testing.assert_allclose(np.linalg.norm(ends, axis=2), .01, atol=1e-12)
            self.assertLessEqual((.01-np.linalg.norm(ends.mean(axis=1), axis=1)).max(), 1e-5)
            area = abs((ends[:, 0, 0]*ends[:, 1, 1] - ends[:, 0, 1]*ends[:, 1, 0])).sum()/2
            self.assertAlmostEqual(mesh.volume.sum()+area, .12**2, places=12)
            self.assertFalse(sim.wall.any())
            with self.assertRaises(ValueError):
                mesh.locate([.06,.06])
            plan = assemble(sim, np.zeros(len(mesh.cells)))
            links = plan[-1][-1]
            np.testing.assert_array_equal(links[c, f, 1], sim._wall_code(kind))
            np.testing.assert_array_equal(links[c, f, 0], c)
            self.assertLess(np.median(sim.local_dt[c]), np.median(sim.local_dt))
            self.assertGreater(plan[0], 1)
            sim.run(progress=False)
            self.assertGreater(abs(getattr(sim, sim.components[0][0])).max(), 0.)

    def test_conformal_dielectric_and_overlapping_objects(self):
        sim = DGTD_2D_Ez(1., 1., 10, 10, 1e8, 2)
        sim.add_circle(4., 1., center=(.5,.5), radius=.25)
        m = sim.mesh
        inside = sim.relative[:, 0] == 4.
        neighbors = m.mates//3
        c,f = np.where(inside[:,None] & (neighbors>=0) & ~inside[neighbors])
        ends = m.nodes[c[:,None], m.face_vertices[f]]
        self.assertGreater(len(c), 20)
        np.testing.assert_allclose(np.linalg.norm(ends-.5,axis=2), .25, atol=1e-12)
        sim.add_triangle(material="PMC", vertices=[(.5,.4),(.9,.4),(.7,.6)])
        self.assertAlmostEqual(sim.mesh.volume.sum(), .96)
        self.assertTrue((sim.mesh.face_wall == sim._wall_code("PMC")).any())

    def test_polygon_horn_fitted_faces_and_material_assignment(self):
        horn = .001*np.array([(6,6), (8,6), (8,7), (9.5,10), (4.5,10), (6,7)])
        sim = DGTD_2D_Ez(.014, .014, 14, 14, 1e11, 1)
        sim.add_polygon(4., 1., vertices=horn)
        mesh = sim.mesh("Extremely Coarse")
        dielectric = sim.relative[:,0] == 4.
        self.assertAlmostEqual(mesh.volume[dielectric].sum()*1e6, 12.5, places=10)
        cells, faces = np.where(dielectric[:,None] & ~dielectric[np.maximum(mesh.mates,0)//3])
        ends = mesh.points[mesh.cells[cells[:,None],mesh.face_vertices[faces]]]
        for a,b in zip(horn,np.roll(horn,-1,axis=0)):
            d = b-a
            offsets = ends-a
            distance = abs(offsets[...,0]*d[1]-offsets[...,1]*d[0])/np.linalg.norm(d)
            on_side = (distance < 1e-12).all(axis=1)
            lengths = np.linalg.norm(ends[on_side,1]-ends[on_side,0],axis=1)
            self.assertAlmostEqual(lengths.sum(), np.linalg.norm(d), places=12)
        imported = DGTD_2D_Ez(.014, .014, 14, 14, 1e11, 1, mesh=(mesh.points, mesh.cells))
        imported.add_polygon(4., 1., vertices=horn[::-1])
        np.testing.assert_array_equal(imported.relative, sim.relative)
        with self.assertRaisesRegex(ValueError, "self-intersections"):
            sim.add_polygon(4., 1., vertices=[(0,0), (1,1), (0,1), (1,0)])

    def test_surface_impedance_reflection(self):
        # Zs = eta0/3 gives electric reflection -1/2 and magnetic reflection +1/2.
        for cls, expected in [(DGTD_2D_Ez, -.5), (DGTD_2D_Hz, .5)]:
            sim = cls(1., .08, 90, 8, 1e8, 75, dt=.6/(75*3e8))
            sim.periodic = "y"
            sim.set_boundary(left="absorbing")
            sim.add_rectangle(material="SIBC", surface_impedance=sim.eta0/3,
                              x_position=(.65,1.), y_position=(0.,.08))
            field = np.exp(-((sim.mesh.nodes[..., 0]-.3)/.065)**2)
            name, _ = sim.components[0]
            setattr(sim, name, field)
            flux, sign = sim.components[1]
            setattr(sim, flux, sign*field)
            sim.add_point_monitor(.4,.04)
            sim.run(is_include_history=False, progress=False)
            self.assertAlmostEqual(sim.monitor_results[0][name][-1,0], expected, delta=.012)

    def test_excise_fitted_supplied_mesh(self):
        base = DGTD_2D_Ez(1., 1., 9, 9, 1e8, 1)
        base.add_circle(2., 1., center=(.5, .5), radius=.2)
        mesh = base.mesh
        for cells in (mesh.cells, mesh.cells[base.relative[:, 0] == 1.]):
            sim = DGTD_2D_Ez(1., 1., 9, 9, 1e8, 1, mesh=(mesh.points, cells))
            sim.set_boundary(*["absorbing"]*4)
            sim.add_circle(material="PMC", center=(.5, .5), radius=.2)
            self.assertEqual(len(sim.wall), np.count_nonzero(base.relative[:, 0] == 1.))
            self.assertGreater(np.count_nonzero(sim.mesh.face_wall == sim._wall_code("PMC")), 20)
        coarse = DGTD_2D_Ez(1., 1., 5, 5, 1e8, 1)
        supplied = DGTD_2D_Ez(1., 1., 5, 5, 1e8, 1, mesh=(coarse.mesh.points, coarse.mesh.cells))
        before = supplied.mesh()
        supplied.add_circle(material="PEC", center=(.5,.5), radius=.21)
        with self.assertRaisesRegex(ValueError, "Supplied mesh"):
            supplied.mesh()
        self.assertAlmostEqual(before.volume.sum(), 1.)

    def test_geometry_is_collected_before_meshing(self):
        from unittest.mock import patch
        from DGTD_common import planar
        for cls in (DGTD_2D_Ez, DGTD_2D_Hz):
            with patch.object(planar, "rectangle", wraps=planar.rectangle) as generate:
                s = cls(.12,.12,18,18,5e9,3)
                s.add_PML(2)
                s.add_source("point", .03,.03)
                s.add_point_monitor(.02,.02)
                s.add_rectangle(4.,1.,x_position=(.02,.04),y_position=(.02,.04))
                s.add_circle(material="PEC",center=(.06,.06),radius=.01)
                generate.assert_not_called()
                m = s.mesh()
                self.assertEqual(len(generate.call_args.kwargs["shapes"]), 2)
                self.assertGreater(np.count_nonzero(m.face_wall), 0)
                self.assertTrue(s.sources[0]["locations"])
                self.assertIs(s.mesh(), m)
                s.run(progress=False)
                generate.assert_called_once()
        s = DGTD_1D(1., 4, 1e8, 2)
        s.add_object(4., 1., region=(.32,.47))
        s.add_source(.1)
        self.assertNotIn("mesh", vars(s))
        np.testing.assert_allclose(s.mesh().points[:,0], [0.,.32,.47,.5,1.])
        np.testing.assert_array_equal(s.relative[:,0], [1,4,1,1])

    def test_solver_mesh_controls(self):
        s = DGTD_1D(1., 20, 3e8, 2)
        s.Ey[:] = s.z_Ey
        s.add_object(3., 1., region=(.4,.6))
        s.add_source(.2)
        m = s.mesh("Fine")
        np.testing.assert_allclose(s.Ey, m.nodes[...,0])
        m = s.mesh(nodes=[0.,.2,.4,.45,.5,.55,.6,.8,1.])
        np.testing.assert_array_equal(s.relative[:,0], [1,1,3,3,3,3,1,1])
        s.run(progress=False)
        self.assertGreater(np.ptp(s.lts_levels), 0)
        s = DGTD_2D_Ez(1., .5, 4, 2, 3e8, 2)
        coarse = s.mesh(resolution=(6,3))
        fine = s.mesh(max_element_size=.06)
        self.assertGreater(len(fine.cells), len(coarse.cells))
        with self.assertRaises(ValueError):
            s.mesh("Fine", max_element_size=.1)

    def test_mesh_configuration_and_coarse_circle(self):
        config = {"preset": "Extremely Coarse", "element_order": 3}
        line = DGTD_1D(1., 60, 3e8, 2)
        self.assertEqual(len(line.mesh(config=config).cells), 3)
        for cls in (DGTD_2D_Ez, DGTD_2D_Hz):
            sim = cls(1., 1., 60, 60, 3e8, 2)
            sim.add_circle(material="PEC", center=(.5, .5), radius=.12)
            mesh = sim.mesh(config, geometry_tolerance=.006)
            cells, sides = np.nonzero(mesh.face_wall)
            ends = mesh.points[mesh.cells[cells[:,None], mesh.face_vertices[sides]]]
            sagitta = .12-np.linalg.norm(ends.mean(axis=1)-.5, axis=1)
            self.assertLessEqual(sagitta.max(), .006)
            self.assertLess(len(cells), 32)
            self.assertIs(mesh, sim.mesh(config=config, geometry_tolerance=.006))
            with self.assertRaisesRegex(ValueError, "Repeated mesh options"):
                sim.mesh(config, element_order=4)
        self.assertEqual(config, {"preset": "Extremely Coarse", "element_order": 3})

    def test_mesh_plots_use_solver_connectivity(self):
        from matplotlib import pyplot as plt
        for cls in (DGTD_1D, DGTD_2D_Ez, DGTD_2D_Hz):
            if cls is DGTD_1D:
                s = cls(.1, 3, 1e9, 1, nodes=[0.,.02,.025,.1])
            else:
                s = cls(.1,.1,7,7,1e9,1)
                s.add_circle(material="PEC", center=(.05,.05), radius=.015)
            fig, ax = plt.subplots()
            try:
                self.assertEqual(s.plot_mesh(ax=ax, color_by="lts", unit="mm", show=False), (fig, ax))
                self.assertEqual(s.time, 0.)
                self.assertFalse(hasattr(s, "lts_levels"))
                paths = ax.collections[0].get_paths()
                self.assertEqual(len(paths), len(s.mesh.cells))
                if cls is DGTD_1D:
                    np.testing.assert_allclose(paths[1].vertices[:2,0], [20.,25.])
                else:
                    np.testing.assert_allclose(paths[0].vertices[:3], s.mesh.points[s.mesh.cells[0]]*1000)
                    wall = ax.collections[1]
                    self.assertEqual(len(wall.get_segments()), np.count_nonzero(s.mesh.face_wall))
                    self.assertEqual(wall.get_label(), "PEC")
                fig.canvas.draw()
            finally:
                plt.close(fig)

    def test_traveling_wave_converges_with_local_steps(self):
        errors = []
        for n in (20, 40, 80):
            z = np.r_[np.linspace(0, .5, n+1), np.linspace(.5, 1, n//4+1)[1:]]
            sim = DGTD_1D(1., len(z)-1, 1e7, 40, nodes=z, dt=.25/(3e8*40))
            sim.periodic = "x"
            x = sim.z_Ey
            sim.Ey[:] = np.sin(2*np.pi*x) + .3
            sim.Hx[:] = -sim.Ey
            weights = sim.mesh.basis.mass.sum(axis=0)
            integral = np.diff(z) @ (sim.Ey @ weights)
            sim.run(is_include_history=False, progress=False)
            self.assertGreater(np.ptp(sim.lts_levels), 0)
            self.assertAlmostEqual(np.diff(z) @ (sim.Ey @ weights), integral, places=13)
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
        for cls, order in product((DGTD_1D, DGTD_2D_Ez, DGTD_2D_Hz), (3, 4)):
            runs = []
            for backend in ("cpu", "cuda"):
                if cls == DGTD_1D:
                    z = np.r_[np.linspace(0, .04, 17), np.linspace(.04, .1, 7)[1:]]
                    s = cls(.1, len(z)-1, 1e9, 21, nodes=z, backend=backend, element_order=order)
                    s.set_boundary("PEC", "absorbing")
                    s.add_source(.045, t0=0)
                    s.add_point_monitor(.03)
                else:
                    mesh = None if not runs else (runs[0].mesh.points, runs[0].mesh.cells)
                    s = cls(.1, .1, 7, 7, 1e9, 21, mesh=mesh, backend=backend, element_order=order)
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

    @unittest.skipUnless(os.getenv("FDTD_TEST_REAL_CUDA") == "1", "requires CUDA hardware")
    def test_cuda_probe_batches_and_continuation(self):
        points = np.array([[0., 0.], [.1, 0.], [.1, .1], [0., .1]])
        cells = np.array([[0, 1, 2], [0, 2, 3]])
        for order in (1, 2):
            runs = []
            for backend in ("cpu", "cuda"):
                sim = DGTD_2D_Ez(.1, .1, 4, 4, 1e9, 3, mesh=(points, cells),
                                 element_order=order, backend=backend)
                sim.add_source("point", .04, .05, t0=0.)
                sim.add_point_monitor(.06, .055)
                sim.run(progress=False)  # Direct launches for a short run.
                first = sim.Ez_history.copy()
                sim.Nt = 133  # Graph replay, a full probe buffer and a partial tail.
                sim.run(progress=False, is_include_history=False)
                runs.append((first, sim.Ez.copy(), sim.monitor_results[0]["Ez"].copy()))
            for cpu, gpu in zip(*runs):
                np.testing.assert_allclose(cpu, gpu, rtol=2e-12, atol=1e-12)
            self.assertGreater(np.ptp(runs[1][-1][-5:]), 0.)

    @unittest.skipUnless(os.name == "nt", "Windows mesh worker")
    def test_windows_mesh_worker_starts_without_console(self):
        import subprocess
        from unittest.mock import patch
        from DGTD_common.mesh import rectangle

        with patch("DGTD_common.mesh.subprocess.run", wraps=subprocess.run) as launch:
            points, cells = rectangle(.1, .1, 3, 3)
        self.assertGreater(len(points), 0)
        self.assertGreater(len(cells), 0)
        self.assertTrue(launch.call_args.kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW)
