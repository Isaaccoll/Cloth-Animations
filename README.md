# Cloth-Animations

# English Flag Cloth Simulation

A real-time cloth simulation of the English flag (St George's Cross) blowing in the wind. You can grab it with the mouse and cut it with a right-click. Physics runs on the CPU with NumPy. Rendering uses OpenGL 3.3 shaders through pygame.

## Requirements

- Python 3.8+
- A GPU and driver that support OpenGL 3.3 (the shaders use `#version 330 core`)
- Python packages:

```bash
pip install pygame PyOpenGL numpy
```

## Run

```bash
python english_flag_cloth.py
```

The window opens fullscreen at your desktop resolution.

## Controls

| Input | Action |
| --- | --- |
| Left mouse button (hold) | Grab and drag any unpinned cloth points within 30 px of the cursor |
| Right mouse button (hold) | Cut springs whose midpoint is within 5 px of the cursor |
| `R` | Reset the flag and repair all cut springs |
| `Esc` or window close | Quit |

The top row of the flag is pinned, so the flag hangs from its upper edge. Dragging only moves points in the screen plane (x, y). Depth (z) movement comes from the spring constraints.

## How it works

### Cloth model

- The cloth is a grid of **50 × 30 particles** (1,500 total) with **20 px** spacing, giving a flag about 980 × 580 px (roughly the 5:3 ratio of the English flag).
- **Structural springs only:** 1,470 horizontal and 1,450 vertical. There are no shear or bend springs.
- **Verlet integration** with velocity damping (`0.99`), a velocity cap, and gravity.
- **Constraint relaxation:** 6 iterations per frame, vectorized with NumPy.
- **Tearing:** a spring breaks permanently if it stretches past `STRETCH_BREAK` (100 px) or if you cut it with the right mouse button.
- **Boundaries:** x is clamped to the screen. The floor sits at the bottom edge, where points lose most of their bounce. z is clamped to ±`Z_SCALE`.

### Wind

Each frame applies a slowly oscillating global wind plus per-particle turbulence. Turbulence is a product of sine and cosine waves driven by the particle's column and row, so the flag ripples instead of moving as one sheet. Wind affects x and y only.

### Rendering

- **Geometry:** two triangles per grid cell. The index buffer and UVs are built once. Positions and normals are recomputed every frame (vectorized, using `np.add.at`) and re-uploaded as a dynamic buffer.
- **Projection:** orthographic, with the origin at the top-left in pixels.
- **Flag pattern:** drawn procedurally in the fragment shader from UV coordinates. There is no texture file. The red cross has an arm width of 1/5 of the flag height, with anti-aliased edges (`fwidth`) and a subtle woven-fabric texture.
- **Lighting:** one point light and one fill light, a specular highlight, rim light, a back-lit translucency term, normal-based ambient occlusion, and a slight depth fade. The cloth is lit on both sides.
- **Finish:** a faint pixel pattern and film grain.
- **Background:** a full-screen quad with a dark blue vignette and vertical gradient.

## Configuration

All tunables are constants at the top of the file.

| Constant | Default | Effect |
| --- | --- | --- |
| `COLS`, `ROWS` | 50, 30 | Grid resolution. Higher is smoother but slower. |
| `SPACING` | 20 | Pixel distance between particles. Sets flag size and spring rest length. |
| `GRAVITY` | 0.4 | Downward acceleration per frame. |
| `DAMPING` | 0.99 | Velocity retained each frame. Lower values give a heavier, calmer cloth. |
| `MAX_VEL` | 20.0 | Per-axis velocity cap, which keeps the simulation stable. |
| `ITERATIONS` | 6 | Constraint passes per frame. More gives a stiffer cloth and costs more CPU. |
| `STRETCH_BREAK` | 100.0 | Stretch distance at which a spring tears. |
| `GRAB_RADIUS` | 30.0 | Mouse grab reach. |
| `CUT_RADIUS` | 5.0 | Mouse cutting reach. |
| `Z_SCALE` | 60.0 | Maximum depth displacement. |
| `WIND_STRENGTH` | 0.35 | Overall wind force. |
| `WIND_SPEED` | 0.6 | How fast the wind direction oscillates. |
| `WIND_TURBULENCE` | 0.18 | Strength of the per-particle ripple. |

To change the flag design, edit `flagColor()` in `FRAG_SRC`. The colours are `FLAG_WHITE` and `FLAG_RED`, and `CROSS_HALF_W` and `CROSS_HALF_H` set the cross arm half-widths in UV space.

## Code layout

| Function | Purpose |
| --- | --- |
| `precompute_spring_indices()` | Builds the horizontal and vertical spring index arrays. |
| `precompute_quad_indices()`, `build_static_index_buffer()` | Build the triangle indices for drawing. |
| `build_uv_data()` | Per-particle UV coordinates (0 to 1 across the flag). |
| `make_state()` | Initial positions, previous positions, and pinned mask. |
| `build_vertex_data()` | Computes smooth vertex normals and interleaves position and normal data. |
| `ortho_matrix()` | Orthographic projection matrix. |
| `compile_prog()` | Compiles and links a shader program. |
| `main()` | Window and OpenGL setup, then the simulation and render loop. |

## Notes and limitations

- The simulation is CPU-bound. If the frame rate drops, reduce `COLS` and `ROWS` or `ITERATIONS` (the file has `20`/`22`/`16` in its comments as lighter grid settings).
- There is no self-collision or collision with the mouse. Dragging only moves points directly.
- With no shear or bend springs, the cloth can fold sharply and stretch diagonally.
- The loop is capped at 60 FPS and wind time advances per frame, so animation speed follows the frame rate.
- `POST_RADIUS` and `POST_SEGS` are defined but not used. They look like leftovers from a flagpole feature.
- The program always starts fullscreen. For a window, change the `set_mode` call in `main()` and use a fixed `W, H`.
- If shader compilation fails, your driver may not support OpenGL 3.3. On some platforms, such as macOS, you may need to request a core profile before creating the window.
