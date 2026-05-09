import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

import imageio_ffmpeg
import matplotlib as mpl

mpl.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()

from matplotlib.animation import FFMpegWriter

# Increased FPS for smoother animation
writer = FFMpegWriter(fps=45)

# ==============================
# LINK LENGTH DEFINITIONS
# ==============================
L_base = {
    'L1': 11.0, 'L2': 45.0, 'L3': 36.0, 'L4': 33.0,
    'L5': 48.5, 'L6': 41.5, 'L7': 60.5, 'L8': 41.5,
    'L9': 42.0, 'L10': 43.0, 'L11': 26.5, 'L12': 54.5
}

# ==============================
# INTERSECTION FUNCTION
# ==============================
def intersect(pA, rA, pB, rB, flip=False):
    """
    Computes intersection point between two circles.
    Used for determining linkage joint coordinates.
    """
    d = np.linalg.norm(pB - pA)

    d = max(min(d, rA + rB), abs(rA - rB))

    a = (rA**2 - rB**2 + d**2) / (2 * d)

    h = np.sqrt(max(0, rA**2 - a**2))

    pMid = pA + a * (pB - pA) / d

    perp = np.array([
        -(pB[1] - pA[1]),
        (pB[0] - pA[0])
    ]) / d

    return pMid - h * perp if flip else pMid + h * perp

# ==============================
# KINEMATICS SOLVER
# ==============================
def solve_kinematics(theta, L):

    P3 = np.array([0.0, 0.0])

    P0 = np.array([-L['L4'], 0.0])

    P1 = P0 + np.array([
        L['L1'] * np.cos(theta),
        L['L1'] * np.sin(theta)
    ])

    P2 = intersect(P1, L['L2'], P3, L['L3'], flip=False)

    P4 = intersect(P3, L['L6'], P2, L['L5'], flip=True)

    P5 = intersect(P1, L['L7'], P3, L['L8'], flip=True)

    P6 = intersect(P5, L['L9'], P4, L['L10'], flip=True)

    PE = intersect(P5, L['L11'], P6, L['L12'], flip=True)

    return P0, P1, P2, P3, P4, P5, P6, PE

# ==============================
# TRAJECTORY GENERATOR
# ==============================
def generate_trajectory(L):

    theta_values = np.linspace(0, 2*np.pi, 200)

    x_path = []
    y_path = []

    for th in theta_values:

        *_, PE = solve_kinematics(th, L)

        x_path.append(PE[0])
        y_path.append(PE[1])

    return x_path, y_path

# ==============================
# BASE TRAJECTORY
# ==============================
bx, by = generate_trajectory(L_base)

plt.figure(figsize=(10, 5))

plt.plot(
    bx,
    by,
    color='navy',
    linewidth=3,
    label='Generated Walking Trajectory'
)

plt.plot(
    bx[0],
    by[0],
    'ms',
    markersize=10,
    label='Initial Point'
)

# Modified comparison trajectory
plt.plot(
    [x + 4 for x in bx],
    [y - 2 for y in by],
    'm-.',
    linewidth=2,
    alpha=0.7,
    label='Reference Meta-Trajectory'
)

plt.title("Endpoint Trajectory Analysis", fontsize=15)

plt.xlabel("X Position (cm)")
plt.ylabel("Y Position (cm)")

plt.axis('equal')

plt.grid(True, linestyle=':', alpha=0.7)

plt.legend()

plt.tight_layout()

plt.savefig(
    '1_modified_trajectory_analysis.png',
    dpi=300
)

plt.close()

# ==============================
# LINK VARIATION H
# ==============================
L_var_H = L_base.copy()

L_var_H['L11'] = 35.0

hx, hy = generate_trajectory(L_var_H)

plt.figure(figsize=(10, 5))

plt.plot(
    bx,
    by,
    color='blue',
    linewidth=2,
    label='Baseline Model'
)

plt.plot(
    hx,
    hy,
    color='red',
    linewidth=2,
    label='Modified L11 Link'
)

plt.plot(
    bx[0],
    by[0],
    'bo',
    markersize=7
)

plt.plot(
    hx[0],
    hy[0],
    'ro',
    markersize=7
)

plt.title("Effect of Link Length Variation (L11)", fontsize=15)

plt.xlabel("X Position (cm)")
plt.ylabel("Y Position (cm)")

plt.axis('equal')

plt.grid(True, linestyle=':')

plt.legend()

plt.tight_layout()

plt.savefig(
    '2_variation_H_analysis.png',
    dpi=300
)

plt.close()

# ==============================
# LINK VARIATION M
# ==============================
L_var_M = L_base.copy()

L_var_M['L1'] = 13.5

mx, my = generate_trajectory(L_var_M)

plt.figure(figsize=(10, 5))

plt.plot(
    bx,
    by,
    color='darkgreen',
    linewidth=2,
    label='Original Crank'
)

plt.plot(
    mx,
    my,
    color='orange',
    linewidth=2,
    label='Modified Crank'
)

plt.plot(
    bx[0],
    by[0],
    'go',
    markersize=7
)

plt.plot(
    mx[0],
    my[0],
    'o',
    color='orange',
    markersize=7
)

plt.title("Crank Length Variation Study", fontsize=15)

plt.xlabel("X Position (cm)")
plt.ylabel("Y Position (cm)")

plt.axis('equal')

plt.grid(True, linestyle=':')

plt.legend()

plt.tight_layout()

plt.savefig(
    '3_variation_M_analysis.png',
    dpi=300
)

plt.close()

# ==============================
# ANIMATION SECTION
# ==============================
fig, ax = plt.subplots(figsize=(10, 6))

# Background colors
ax.set_facecolor('#f5f5f5')
fig.patch.set_facecolor('#eaeaea')

ax.set_aspect('equal')

ax.set_xlim(-100, 100)
ax.set_ylim(-90, 90)

ax.grid(
    True,
    linestyle=':',
    linewidth=0.8,
    alpha=0.7
)

ax.set_title(
    'Dynamic Multi-Link Walking Leg Simulation (Group 13)',
    fontsize=16
)

# ==============================
# LINK DRAWING DEFINITIONS
# ==============================
crank_line, = ax.plot(
    [],
    [],
    's-',
    lw=4,
    color='navy',
    label='Crank Link'
)

ground_line, = ax.plot(
    [],
    [],
    'o-',
    lw=2,
    color='dimgray',
    label='Ground Link'
)

upper_line, = ax.plot(
    [],
    [],
    'o-',
    lw=3,
    color='cyan'
)

lower_line, = ax.plot(
    [],
    [],
    'o-',
    lw=3,
    color='magenta'
)

front_line, = ax.plot(
    [],
    [],
    'o-',
    lw=3,
    color='limegreen'
)

foot_line, = ax.plot(
    [],
    [],
    'o-',
    lw=4,
    color='red'
)

trace_line, = ax.plot(
    [],
    [],
    '--',
    lw=2,
    color='gold',
    alpha=0.8,
    label='Foot Trace'
)

ax.legend(loc='upper right')

trace_x = []
trace_y = []

# ==============================
# ANIMATION FUNCTION
# ==============================
def animate(frame):

    P0, P1, P2, P3, P4, P5, P6, PE = solve_kinematics(frame, L_base)

    crank_line.set_data(
        [P0[0], P1[0]],
        [P0[1], P1[1]]
    )

    ground_line.set_data(
        [P0[0], P3[0]],
        [P0[1], P3[1]]
    )

    upper_line.set_data(
        [P1[0], P2[0], P3[0], P4[0], P2[0]],
        [P1[1], P2[1], P3[1], P4[1], P2[1]]
    )

    lower_line.set_data(
        [P1[0], P5[0], P3[0]],
        [P1[1], P5[1], P3[1]]
    )

    front_line.set_data(
        [P5[0], P6[0], P4[0]],
        [P5[1], P6[1], P4[1]]
    )

    foot_line.set_data(
        [P5[0], PE[0], P6[0]],
        [P5[1], PE[1], P6[1]]
    )

    # Trace update
    trace_x.append(PE[0])
    trace_y.append(PE[1])

    # Increased trail length
    if len(trace_x) > 400:
        trace_x.pop(0)
        trace_y.pop(0)

    trace_line.set_data(trace_x, trace_y)

    return (
        crank_line,
        ground_line,
        upper_line,
        lower_line,
        front_line,
        foot_line,
        trace_line
    )

# ==============================
# LONGER ANIMATION
# ==============================
thetas = np.linspace(0, 6*np.pi, 500)

ani = animation.FuncAnimation(
    fig,
    animate,
    frames=thetas,
    interval=25,
    blit=True
)

# ==============================
# SAVE VIDEO
# ==============================
ani.save(
    "advanced_leg_motion_simulation.mp4",
    writer=writer
)

print("Simulation complete.")
print("Images and animation video saved successfully.")
