import ctypes
import pygame
import math
import numpy as np
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GL import shaders

# --- Cloth Config ---
COLS          = 50 #20
ROWS          = 30 #22
SPACING       = 20 #16
REST_LEN      = float(SPACING)
GRAVITY       = 0.4
MAX_VEL       = 20.0
DAMPING       = 0.99
STRETCH_BREAK = 100.0
GRAB_RADIUS   = 30.0
CUT_RADIUS    = 5.0
ITERATIONS    = 6
Z_SCALE       = 60.0

WIND_STRENGTH   = 0.35
WIND_SPEED      = 0.6
WIND_TURBULENCE = 0.18

# ── Post ───────────────────────────────────────────────────────────────────
POST_RADIUS = 28.0
POST_SEGS   = 32
# ---------------------------------------------------------------------------
VERT_SRC = """
#version 330 core
in vec3 a_pos;
in vec3 a_normal;
in vec2 a_uv;

uniform mat4 u_mvp;
uniform mat3 u_normal_mat;

out vec3 v_normal;
out vec3 v_world_pos;
out vec2 v_uv;

void main() {
    v_normal    = normalize(u_normal_mat * a_normal);
    v_world_pos = a_pos;
    v_uv        = a_uv;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

FRAG_SRC = """
#version 330 core
in vec3 v_normal;
in vec3 v_world_pos;
in vec2 v_uv;

out vec4 fragColor;

uniform float u_time;
uniform vec2  u_resolution;

const vec3 LIGHT_POS  = vec3(-300.0, -400.0, 600.0);
const vec3 LIGHT2_DIR = normalize(vec3(1.0, 0.5, 0.3));
const vec3 AMBIENT    = vec3(0.10, 0.13, 0.18);
const vec3 L1_COLOR   = vec3(1.0,  0.93, 0.82);
const vec3 L2_COLOR   = vec3(0.25, 0.40, 0.70);

// English flag (St George's Cross): red cross on white, 5:3 ratio,
// cross arm width = 1/5 of the flag height.
const vec3  FLAG_WHITE = vec3(0.93, 0.93, 0.95);
const vec3  FLAG_RED   = vec3(0.81, 0.07, 0.15);
const float CROSS_HALF_W = 0.06;   // half-width of vertical arm  (in U)
const float CROSS_HALF_H = 0.10;   // half-width of horizontal arm (in V)

vec3 flagColor(vec2 uv) {
    vec2 w = max(fwidth(uv), vec2(1e-4));  // anti-aliased edges
    float vbar = 1.0 - smoothstep(CROSS_HALF_W - w.x, CROSS_HALF_W + w.x, abs(uv.x - 0.5));
    float hbar = 1.0 - smoothstep(CROSS_HALF_H - w.y, CROSS_HALF_H + w.y, abs(uv.y - 0.5));
    float cross_mask = max(vbar, hbar);

    vec3 col = mix(FLAG_WHITE, FLAG_RED, cross_mask);

    // subtle woven-fabric texture
    vec2 weave_uv = uv * vec2(260.0, 156.0);
    float weave = sin(weave_uv.x * 6.2831) * sin(weave_uv.y * 6.2831);
    col *= 1.0 + weave * 0.025;
    return col;
}

void main() {
    vec3 n = normalize(v_normal);
    if (n.z < 0.0) n = -n;

    vec3 albedo = flagColor(v_uv);

    vec3 lightDir = normalize(LIGHT_POS - v_world_pos);
    vec3 viewDir  = vec3(0.0, 0.0, 1.0);

    float d1 = max((dot(n, lightDir)   + 0.5) / 1.5, 0.0);
    float d2 = max((dot(n, LIGHT2_DIR) + 0.3) / 1.3, 0.0) * 0.45;

    vec3  h    = normalize(lightDir + viewDir);
    float spec = pow(max(dot(n, h), 0.0), 24.0) * 0.15;

    float rim = pow(1.0 - max(dot(viewDir, n), 0.0), 2.0) * 0.25;
    float sss = pow(max(-dot(n, lightDir) + 0.3, 0.0), 2.0) * 0.20;

    vec3 color = albedo * (AMBIENT + (L1_COLOR * d1 + L2_COLOR * d2) * 0.85)
               + L1_COLOR * spec
               + vec3(0.55, 0.65, 0.85) * rim * 0.5
               + albedo * 0.8 * sss;

    float ao = 0.6 + 0.4 * abs(n.z);
    color *= ao;

    float depthFade = 1.0 - (v_world_pos.y / u_resolution.y) * 0.3;
    color *= depthFade;

    vec2 px = gl_FragCoord.xy;
    color  *= 1.0 + sin(px.x * 2.2) * sin(px.y * 2.2) * 0.03;

    float grain = fract(sin(dot(px, vec2(127.1, 311.7)) + u_time * 0.008) * 43758.5453);
    color += (grain - 0.5) * 0.018;

    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
"""

BG_VERT = """
#version 330 core
in vec2 a_pos;
out vec2 v_uv;
void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.999, 1.0);
}
"""

BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
void main() {
    vec2  cen = v_uv - 0.5;
    float vig = 1.0 - dot(cen, cen) * 2.2;
    float grd = 1.0 - v_uv.y * 0.35;
    vec3  bg  = vec3(0.008, 0.022, 0.045) * max(vig, 0.0) * grd;
    fragColor = vec4(bg, 1.0);
}
"""

# ---------------------------------------------------------------------------
# Precompute static spring index arrays for vectorized constraint solving
# ---------------------------------------------------------------------------

def precompute_spring_indices():
    """
    Returns two arrays of (A_indices, B_indices) for horizontal and vertical springs.
    We handle them separately so pinned rows can be masked efficiently.
    """
    h_a, h_b = [], []  # horizontal
    v_a, v_b = [], []  # vertical
    for row in range(ROWS):
        for col in range(COLS):
            i = row * COLS + col
            if col + 1 < COLS:
                h_a.append(i); h_b.append(i + 1)
            if row + 1 < ROWS:
                v_a.append(i); v_b.append(i + COLS)
    return (np.array(h_a), np.array(h_b),
            np.array(v_a), np.array(v_b))

def precompute_quad_indices():
    rows = np.arange(ROWS - 1)
    cols = np.arange(COLS - 1)
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    i0 = (rr * COLS + cc).ravel()
    return i0, i0+1, i0+COLS, i0+COLS+1  # tl, tr, bl, br

def build_static_index_buffer():
    i0, i1, i2, i3 = precompute_quad_indices()
    t1 = np.stack([i0, i1, i2], axis=1)
    t2 = np.stack([i1, i3, i2], axis=1)
    return np.concatenate([t1, t2], axis=0).astype(np.uint32).ravel()

def build_uv_data():
    """Static per-particle texture coordinates (0..1 across the flag)."""
    u = np.tile(np.linspace(0.0, 1.0, COLS, dtype=np.float32), ROWS)
    v = np.repeat(np.linspace(0.0, 1.0, ROWS, dtype=np.float32), COLS)
    return np.stack([u, v], axis=1).astype(np.float32)

def make_state(W, H):
    """
    Returns pos (N,3), prev (N,3), pinned (N,) bool arrays.
    """
    N = ROWS * COLS
    pos  = np.zeros((N, 3), dtype=np.float64)
    prev = np.zeros((N, 3), dtype=np.float64)
    pinned = np.zeros(N, dtype=bool)

    for row in range(ROWS):
        for col in range(COLS):
            i = row * COLS + col
            x = col * SPACING + W // 4
            y = row * SPACING + 100
            z = math.sin(col / COLS * math.pi * 2) * 15.0 * (row / ROWS)
            pos[i]  = [x, y, z]
            prev[i] = [x, y, z]
            if row == 0:
                pinned[i] = True

    return pos, prev, pinned

def make_spring_state(h_a, h_b, v_a, v_b):
    """Active boolean mask per spring group."""
    return (np.ones(len(h_a), dtype=bool),
            np.ones(len(v_a), dtype=bool))

# ---------------------------------------------------------------------------

def build_vertex_data(pos, i0, i1, i2, i3):
    """Fully vectorized normal computation + interleave."""
    N = ROWS * COLS
    normals = np.zeros((N, 3), dtype=np.float32)
    p = pos.astype(np.float32)

    # Triangle 1: i0, i1, i2
    fn1 = np.cross(p[i1] - p[i0], p[i2] - p[i0])
    # Triangle 2: i1, i3, i2
    fn2 = np.cross(p[i3] - p[i1], p[i2] - p[i1])

    for fn, corners in [(fn1, (i0, i1, i2)), (fn2, (i1, i3, i2))]:
        for idx in corners:
            np.add.at(normals, idx, fn)

    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.where(lens < 1e-6, 1.0, lens)

    return np.hstack([p, normals]).astype(np.float32)

def ortho_matrix(W, H):
    l, r = 0.0, float(W)
    b, t = float(H), 0.0
    n, f = -500.0, 500.0
    return np.array([
        [2/(r-l), 0,       0,        -(r+l)/(r-l)],
        [0,       2/(t-b), 0,        -(t+b)/(t-b)],
        [0,       0,       -2/(f-n), -(f+n)/(f-n)],
        [0,       0,       0,         1           ],
    ], dtype=np.float32)

def compile_prog(vs, fs):
    v = shaders.compileShader(vs, GL_VERTEX_SHADER)
    f = shaders.compileShader(fs, GL_FRAGMENT_SHADER)
    p = glCreateProgram()
    glAttachShader(p, v); glAttachShader(p, f)
    glLinkProgram(p)
    if not glGetProgramiv(p, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(p).decode())
    glDeleteShader(v); glDeleteShader(f)
    return p

# ---------------------------------------------------------------------------

def main():
    pygame.init()
    info = pygame.display.Info()
    W, H = info.current_w, info.current_h

    pygame.display.set_mode((W, H), FULLSCREEN | DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Cloth Simulation - English Flag")

    glEnable(GL_DEPTH_TEST)

    # Background
    bg_prog = compile_prog(BG_VERT, BG_FRAG)
    quad    = np.array([-1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1], dtype=np.float32)
    bg_vao  = glGenVertexArrays(1)
    bg_vbo  = glGenBuffers(1)
    glBindVertexArray(bg_vao)
    glBindBuffer(GL_ARRAY_BUFFER, bg_vbo)
    glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)
    loc = glGetAttribLocation(bg_prog, "a_pos")
    glEnableVertexAttribArray(loc)
    glVertexAttribPointer(loc, 2, GL_FLOAT, GL_FALSE, 0, None)

    # Cloth
    cloth_prog = compile_prog(VERT_SRC, FRAG_SRC)

    # Static precomputed geometry
    h_a, h_b, v_a, v_b = precompute_spring_indices()
    qi0, qi1, qi2, qi3 = precompute_quad_indices()
    indices = build_static_index_buffer()
    uv_data = build_uv_data()

    cloth_vao = glGenVertexArrays(1)
    cloth_vbo = glGenBuffers(1)
    uv_vbo    = glGenBuffers(1)
    ibo       = glGenBuffers(1)

    glBindVertexArray(cloth_vao)
    glBindBuffer(GL_ARRAY_BUFFER, cloth_vbo)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)

    stride   = 6 * 4
    pos_loc  = glGetAttribLocation(cloth_prog, "a_pos")
    norm_loc = glGetAttribLocation(cloth_prog, "a_normal")
    uv_loc   = glGetAttribLocation(cloth_prog, "a_uv")
    glEnableVertexAttribArray(pos_loc)
    glVertexAttribPointer(pos_loc,  3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
    glEnableVertexAttribArray(norm_loc)
    glVertexAttribPointer(norm_loc, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(12))

    # Static UV buffer (separate VBO, uploaded once)
    glBindBuffer(GL_ARRAY_BUFFER, uv_vbo)
    glBufferData(GL_ARRAY_BUFFER, uv_data.nbytes, uv_data, GL_STATIC_DRAW)
    glEnableVertexAttribArray(uv_loc)
    glVertexAttribPointer(uv_loc, 2, GL_FLOAT, GL_FALSE, 0, None)

    u_mvp     = glGetUniformLocation(cloth_prog, "u_mvp")
    u_normmat = glGetUniformLocation(cloth_prog, "u_normal_mat")
    u_time    = glGetUniformLocation(cloth_prog, "u_time")
    u_res     = glGetUniformLocation(cloth_prog, "u_resolution")

    mvp      = ortho_matrix(W, H)
    norm_mat = np.eye(3, dtype=np.float32)

    # Cloth state
    pos, prev, pinned = make_state(W, H)
    free = ~pinned  # mask for non-pinned particles
    h_active, v_active = make_spring_state(h_a, h_b, v_a, v_b)

    # Precompute per-particle wind turbulence indices
    rows_idx = np.arange(ROWS * COLS) // COLS
    cols_idx = np.arange(ROWS * COLS) % COLS

    clock = pygame.time.Clock()
    frame = 0

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit(); return
            if event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    pygame.quit(); return
                if event.key == K_r:
                    pos, prev, pinned = make_state(W, H)
                    free = ~pinned
                    h_active[:] = True
                    v_active[:] = True

        mx, my      = pygame.mouse.get_pos()
        lmb, _, rmb = pygame.mouse.get_pressed()
        t           = frame * 0.01

        # --- Vectorized wind ---
        wind_x = math.sin(t * WIND_SPEED) * WIND_STRENGTH
        wind_y = math.sin(t * WIND_SPEED * 0.7 + 1.2) * WIND_STRENGTH * 0.3
        turb   = (np.sin(t * 2.3 + cols_idx * 0.4) *
                  np.cos(t * 1.7 + rows_idx * 0.3))
        wx = wind_x + turb * WIND_TURBULENCE
        wy = wind_y + turb * WIND_TURBULENCE * 0.5

        # --- Grab with LMB ---
        if lmb:
            dists = np.hypot(pos[:, 0] - mx, pos[:, 1] - my)
            grabbed = free & (dists < GRAB_RADIUS)
            pos[grabbed, 0] = mx
            pos[grabbed, 1] = my

        # --- Verlet integration (vectorized) ---
        vel = np.clip((pos - prev) * DAMPING, -MAX_VEL, MAX_VEL)
        prev[:] = pos

        pos[free, 0] += vel[free, 0] + wx[free]
        pos[free, 1] += vel[free, 1] + wy[free] + GRAVITY
        pos[free, 2] += vel[free, 2]

        # Boundary clamping
        pos[free, 0] = np.clip(pos[free, 0], 5.0, W - 5.0)
        hit_floor = free & (pos[:, 1] > H - 5)
        pos[hit_floor, 1] = H - 5.0
        prev[hit_floor, 1] = pos[hit_floor, 1] + (prev[hit_floor, 1] - pos[hit_floor, 1]) * 0.3
        pos[free, 2] = np.clip(pos[free, 2], -Z_SCALE, Z_SCALE)

        # --- Vectorized constraint solving ---
        for _ in range(ITERATIONS):
            for a_idx, b_idx, active in [(h_a, h_b, h_active), (v_a, v_b, v_active)]:
                if not active.any():
                    continue
                ai = a_idx[active]
                bi = b_idx[active]

                delta = pos[bi] - pos[ai]
                dist  = np.linalg.norm(delta, axis=1, keepdims=True).ravel()
                dist  = np.maximum(dist, 0.001)

                # Mid-points for cut detection
                mid   = (pos[ai] + pos[bi]) * 0.5
                mid_d = np.hypot(mid[:, 0] - mx, mid[:, 1] - my)

                broken = (dist > STRETCH_BREAK) | (rmb & (mid_d < CUT_RADIUS))

                # Map broken back to full active array
                full_broken = np.zeros(len(a_idx), dtype=bool)
                full_broken[active] = broken
                active &= ~full_broken

                # Correction for remaining springs
                keep    = ~broken
                if not keep.any():
                    continue
                ai_k    = ai[keep]
                bi_k    = bi[keep]
                dist_k  = dist[keep]
                delta_k = delta[keep]

                corr = ((REST_LEN - dist_k) / dist_k * 0.5)[:, None] * delta_k

                a_free = pinned[ai_k] == False
                b_free = pinned[bi_k] == False

                np.add.at(pos, ai_k[a_free],  -corr[a_free])
                np.add.at(pos, bi_k[b_free],   corr[b_free])

        # --- Build & upload vertex data ---
        vdata = build_vertex_data(pos, qi0, qi1, qi2, qi3)
        glBindVertexArray(cloth_vao)
        glBindBuffer(GL_ARRAY_BUFFER, cloth_vbo)
        glBufferData(GL_ARRAY_BUFFER, vdata.nbytes, vdata, GL_DYNAMIC_DRAW)

        # --- Render ---
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glDisable(GL_DEPTH_TEST)
        glUseProgram(bg_prog)
        glBindVertexArray(bg_vao)
        glDrawArrays(GL_TRIANGLES, 0, 6)

        glEnable(GL_DEPTH_TEST)
        glUseProgram(cloth_prog)
        glUniformMatrix4fv(u_mvp,     1, GL_TRUE, mvp)
        glUniformMatrix3fv(u_normmat, 1, GL_TRUE, norm_mat)
        glUniform1f(u_time, float(frame))
        glUniform2f(u_res,  float(W), float(H))

        glBindVertexArray(cloth_vao)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo)
        glDrawElements(GL_TRIANGLES, len(indices), GL_UNSIGNED_INT, None)

        pygame.display.flip()
        clock.tick(60)
        frame += 1

if __name__ == "__main__":
    main()