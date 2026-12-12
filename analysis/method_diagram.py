"""Method overview diagram for the paper (figure F1). Pure drawing, no data.

    uv run --no-sync python -m analysis.method_diagram --out results/figures/method_overview.png

Writes the PNG and a PDF next to it. Boxes with a blue outline hold what Stage 2 learns.
"""
import argparse
from pathlib import Path

from analysis.visual_compare import INK, MUTED

LEARNED = '#1b64be'   # same blue as Stage 2 in the other figures
FILL, LEARNED_FILL, EDGE = '#f4f4f4', '#eaf2fd', '#bdbdbd'


def box(ax, x0, y0, w, h, title, body='', learned=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                facecolor=LEARNED_FILL if learned else FILL,
                                edgecolor=LEARNED if learned else EDGE,
                                linewidth=1.6 if learned else 1.0))
    ax.text(x0 + w / 2, y0 + h - 0.17, title, ha='center', va='top', fontsize=9.5,
            color=INK, weight='bold')
    if body:
        ax.text(x0 + w / 2, y0 + h - 0.47, body, ha='center', va='top', fontsize=8.2,
                color=INK, linespacing=1.35)
    return {'l': (x0, y0 + h / 2), 'r': (x0 + w, y0 + h / 2),
            't': (x0 + w / 2, y0 + h), 'b': (x0 + w / 2, y0)}


def arrow(ax, a, b, text='', dashed=False, colour=INK, rad=0.0, text_xy=None, ha='center'):
    ax.annotate('', xy=b, xytext=a,
                arrowprops=dict(arrowstyle='-|>', color=colour, lw=1.1, shrinkA=2, shrinkB=2,
                                linestyle=(0, (4, 3)) if dashed else '-',
                                connectionstyle=f'arc3,rad={rad}'))
    if text:
        x, y = text_xy if text_xy else ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12)
        ax.text(x, y, text, ha=ha, va='bottom', fontsize=7.8, color=MUTED, style='italic')


def method_diagram(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.4)
    ax.axis('off')

    # Row 1: one simulation step (repeats every substep)
    h = 1.35
    y1 = 4.35
    s1 = box(ax, 0.15, y1, 2.25, h, 'Stage 1 Gaussians',
             'positions, opacity, scale,\ncolour (fitted per frame,\nkept fixed)')
    vg = box(ax, 2.85, y1, 2.35, h, 'Vortex Gaussians',
             'position xᵢ, circulation Γᵢ,\nwidth σᵢ, smoke mass mᵢ\n(inflow enters with Γ = 0)')
    sp = box(ax, 5.65, y1, 2.2, h, 'Splat to grid',
             'vorticity ω = Σ Γᵢ Gσᵢ\ndensity ρ = Σ mᵢ Gσᵢ\n50×75×50 grid')
    po = box(ax, 8.3, y1, 2.2, h, 'Poisson solve',
             '∇²ψ = −ω\nu = ∇ × ψ\n(divergence-free)')
    st = box(ax, 10.95, y1, 2.4, h, 'Advance (midpoint)',
             'dxᵢ/dt = u(xᵢ)\ndΓᵢ/dt = (Γᵢ·∇)u + β Vᵢ ∇ρ × ê\nstretching + buoyancy (ê: up)')
    arrow(ax, s1['r'], vg['l'], 'initialise', text_xy=(2.62, y1 + h / 2 + 0.1))
    arrow(ax, vg['r'], sp['l'])
    arrow(ax, sp['r'], po['l'])
    arrow(ax, po['r'], st['l'])
    arrow(ax, st['t'], vg['t'], 'next step', rad=0.16, text_xy=(8.1, 6.1))

    # Row 2: what is learned, and the image loss
    y2 = 2.2
    lp = box(ax, 2.85, y2, 5.0, 1.45, 'Learned, per window',
             'window 1: Γ from a learned initial flow u₀ (penalised)\n'
             'windows 2, 3: carried Γ + a learned correction\n'
             'buoyancy β ∈ [0.005, 0.045] (rise-speed range)\n'
             'appearance drift: opacity and scale rates per Gaussian',
             learned=True)
    ls = box(ax, 8.3, y2, 2.2, 1.45, 'Image loss',
             '4 training cameras,\nevery frame in the window\n(test camera held out)')
    rd = box(ax, 10.95, y2, 2.4, 1.45, 'Render',
             'moved Gaussians with\nStage 1 appearance\n+ drift')
    arrow(ax, st['b'], rd['t'], 'positions', text_xy=(12.2, 3.8), ha='left')
    arrow(ax, rd['l'], ls['r'])
    arrow(ax, (lp['t'][0] - 1.2, y2 + 1.45), (vg['b'][0], y1), 'Γ at window start', colour=LEARNED,
          text_xy=(3.95, 3.85), ha='right')
    arrow(ax, (7.2, y2 + 1.45), (11.1, y1), 'β', colour=LEARNED, text_xy=(9.1, 4.1), ha='left')
    arrow(ax, ls['b'], (lp['b'][0] + 1.5, y2), dashed=True, colour=LEARNED, rad=-0.45)
    ax.text(8.0, 1.5, 'gradients back through the rollout', ha='center', va='top', fontsize=7.8,
            color=MUTED, style='italic')

    # Row 3: the chain of windows
    y3 = 0.15
    w3, h3 = 3.6, 0.85
    xs = [0.6, 5.0, 9.4]
    names = [('Window 1 · frames 1–10', 'Γ from learned u₀'),
             ('Window 2 · frames 11–20', 'carried Γ + correction'),
             ('Window 3 · frames 21–28', 'carried Γ + correction')]
    boxes = [box(ax, x, y3, w3, h3, t, b) for x, (t, b) in zip(xs, names)]
    for a, b in zip(boxes, boxes[1:]):
        arrow(ax, a['r'], b['l'], 'carry x, Γ, β', text_xy=((a['r'][0] + b['l'][0]) / 2, y3 + 0.5))
    ax.text(0.15, y3 + h3 + 0.12, 'Whole sequence: windows fitted one after another',
            fontsize=8.5, color=MUTED)

    ax.legend(handles=[Line2D([], [], color=LEARNED, lw=1.6, label='learned by Stage 2'),
                       Line2D([], [], color=EDGE, lw=1.6, label='fixed / computed')],
              loc='upper left', frameon=False, fontsize=8, bbox_to_anchor=(0.0, 1.0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches='tight')
    fig.savefig(Path(out).with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default='results/figures/method_overview.png')
    args = ap.parse_args()
    method_diagram(args.out)
    print('wrote', args.out, 'and', Path(args.out).with_suffix('.pdf'))


if __name__ == '__main__':
    main()
