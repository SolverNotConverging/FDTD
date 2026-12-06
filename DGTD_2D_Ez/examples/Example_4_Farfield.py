"""Calculate the PEC cylinder's angular scattering pattern from four monitors."""
from DGTD_2D_Ez.examples.Example_2_TFSF_Source import cylinder_scattering


def main():
    sim = cylinder_scattering()
    # The closed contour samples scattered fields in vacuum outside the TF/SF box.
    span = (.020, .100)
    top = sim.add_line_monitor(x=span, y=span[1])
    bottom = sim.add_line_monitor(x=span, y=span[0])
    left = sim.add_line_monitor(x=span[0], y=span)
    right = sim.add_line_monitor(x=span[1], y=span)
    sim.run(is_include_history=False)
    pattern = sim.NF2FF(top=top, bottom=bottom, left=left, right=right,
                        freqs=[4e9, 5e9], nphi=360, src_index=0)
    sim.show_FF(pattern, freq_idx=[0, 1], component="Etheta", db=True)


if __name__ == "__main__":
    main()
