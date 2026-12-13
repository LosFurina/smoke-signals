// 烟雾成字：2D 烟雾模拟器（Stam stable fluids，128×128）。
// 用法: ./smoke <controls.txt> <target.pgm> [--frames DIR] [--quiet]
// controls.txt：每行一台风扇：x y angle strength t0 t1
//   x,y ∈ [0,1]（左上为 0,0），angle 为弧度（0 = 向右，π/2 = 向下），strength ≥ 0，0 ≤ t0 < t1 ≤ 150（步）
//   最多 32 台；预算：Σ strength × (t1 − t0) ≤ 1200。超出预算或格式错误 → 分数 0。
// 烟源固定：画面底部中央，前 50 步持续冒烟，烟有浮力会往上飘。共模拟 200 步，按第 200 步的烟雾密度打分。
// 分数 = Σ min(d, m) / Σ max(d, m)（d 为密度裁到 [0,1]，m 为目标图灰度归一化），0–1，越大越好。
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 128
#define SZ ((N + 2) * (N + 2))
#define IX(i, j) ((i) + (N + 2) * (j))
#define STEPS 200
#define CTRL_END 150
#define MAXFAN 32
#define BUDGET 1200.0
#define DT 0.1f

static float u[SZ], v[SZ], u0[SZ], v0[SZ], d[SZ], d0[SZ];

static void set_bnd(int b, float *x) {
  for (int i = 1; i <= N; i++) {
    x[IX(0, i)] = b == 1 ? -x[IX(1, i)] : x[IX(1, i)];
    x[IX(N + 1, i)] = b == 1 ? -x[IX(N, i)] : x[IX(N, i)];
    x[IX(i, 0)] = b == 2 ? -x[IX(i, 1)] : x[IX(i, 1)];
    x[IX(i, N + 1)] = b == 2 ? -x[IX(i, N)] : x[IX(i, N)];
  }
  x[IX(0, 0)] = 0.5f * (x[IX(1, 0)] + x[IX(0, 1)]);
  x[IX(0, N + 1)] = 0.5f * (x[IX(1, N + 1)] + x[IX(0, N)]);
  x[IX(N + 1, 0)] = 0.5f * (x[IX(N, 0)] + x[IX(N + 1, 1)]);
  x[IX(N + 1, N + 1)] = 0.5f * (x[IX(N, N + 1)] + x[IX(N + 1, N)]);
}
static void advect(int b, float *dd, const float *s, const float *uu, const float *vv) {
  float dt0 = DT * N;
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) {
      float x = i - dt0 * uu[IX(i, j)], y = j - dt0 * vv[IX(i, j)];
      if (x < 0.5f) x = 0.5f; if (x > N + 0.5f) x = N + 0.5f;
      if (y < 0.5f) y = 0.5f; if (y > N + 0.5f) y = N + 0.5f;
      int i0 = (int)x, j0 = (int)y, i1 = i0 + 1, j1 = j0 + 1;
      float s1 = x - i0, s0 = 1 - s1, t1 = y - j0, t0 = 1 - t1;
      dd[IX(i, j)] = s0 * (t0 * s[IX(i0, j0)] + t1 * s[IX(i0, j1)]) + s1 * (t0 * s[IX(i1, j0)] + t1 * s[IX(i1, j1)]);
    }
  set_bnd(b, dd);
}
static void project(float *uu, float *vv, float *p, float *div) {
  float h = 1.0f / N;
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) {
      div[IX(i, j)] = -0.5f * h * (uu[IX(i + 1, j)] - uu[IX(i - 1, j)] + vv[IX(i, j + 1)] - vv[IX(i, j - 1)]);
      p[IX(i, j)] = 0;
    }
  set_bnd(0, div); set_bnd(0, p);
  for (int k = 0; k < 30; k++) {
    for (int j = 1; j <= N; j++)
      for (int i = 1; i <= N; i++)
        p[IX(i, j)] = (div[IX(i, j)] + p[IX(i - 1, j)] + p[IX(i + 1, j)] + p[IX(i, j - 1)] + p[IX(i, j + 1)]) / 4;
    set_bnd(0, p);
  }
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) {
      uu[IX(i, j)] -= 0.5f * (p[IX(i + 1, j)] - p[IX(i - 1, j)]) / h;
      vv[IX(i, j)] -= 0.5f * (p[IX(i, j + 1)] - p[IX(i, j - 1)]) / h;
    }
  set_bnd(1, uu); set_bnd(2, vv);
}

typedef struct { float x, y, a, s; int t0, t1; } Fan;

static float *read_pgm(const char *f) {
  FILE *fp = fopen(f, "rb"); if (!fp) return NULL;
  char mg[3] = {0}; int w, h, mx;
  if (fscanf(fp, "%2s %d %d %d", mg, &w, &h, &mx) != 4 || strcmp(mg, "P5") || w != N || h != N) { fclose(fp); return NULL; }
  fgetc(fp);
  unsigned char *buf = malloc(N * N); if (fread(buf, 1, N * N, fp) != N * N) { fclose(fp); return NULL; }
  fclose(fp);
  float *m = malloc(sizeof(float) * N * N);
  for (int k = 0; k < N * N; k++) m[k] = buf[k] / (float)mx;
  free(buf); return m;
}
static void write_frame(const char *dir, int t) {
  char p[512]; snprintf(p, sizeof p, "%s/f%03d.pgm", dir, t);
  FILE *fp = fopen(p, "wb"); if (!fp) return;
  fprintf(fp, "P5 %d %d 255\n", N, N);
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) { float x = d[IX(i, j)]; if (x > 1) x = 1; if (x < 0) x = 0; fputc((int)(x * 255), fp); }
  fclose(fp);
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: smoke controls.txt target.pgm [--frames DIR] [--quiet]\n"); return 2; }
  const char *frames = NULL; int quiet = 0;
  for (int k = 3; k < argc; k++) { if (!strcmp(argv[k], "--frames") && k + 1 < argc) frames = argv[++k]; else if (!strcmp(argv[k], "--quiet")) quiet = 1; }
  float *m = read_pgm(argv[2]); if (!m) { fprintf(stderr, "bad target (need P5 %dx%d)\n", N, N); return 2; }
  Fan fan[MAXFAN]; int nf = 0; double used = 0;
  FILE *fc = fopen(argv[1], "r"); if (!fc) { fprintf(stderr, "bad controls\n"); return 2; }
  char line[512];
  while (fgets(line, sizeof line, fc)) {
    if (line[0] == '#' || strspn(line, " \t\r\n") == strlen(line)) continue;
    Fan f; if (sscanf(line, "%f %f %f %f %d %d", &f.x, &f.y, &f.a, &f.s, &f.t0, &f.t1) != 6 || nf >= MAXFAN ||
        f.s < 0 || f.t0 < 0 || f.t1 > CTRL_END || f.t0 >= f.t1 || f.x < 0 || f.x > 1 || f.y < 0 || f.y > 1 || !isfinite(f.a)) {
      printf("score 0.000000\ninvalid control line: %s", line); return 0; }
    fan[nf++] = f; used += f.s * (f.t1 - f.t0);
  }
  fclose(fc);
  if (used > BUDGET + 1e-6) { printf("score 0.000000\nover budget: %.3f > %.0f\n", used, BUDGET); return 0; }
  for (int t = 0; t < STEPS; t++) {
    memset(u0, 0, sizeof u0); memset(v0, 0, sizeof v0);
    for (int j = 1; j <= N; j++)
      for (int i = 1; i <= N; i++) {
        float fx = 0, fy = 0, px = (i - 0.5f) / N, py = (j - 0.5f) / N;
        for (int k = 0; k < nf; k++) {
          if (t < fan[k].t0 || t >= fan[k].t1) continue;
          float dx = px - fan[k].x, dy = py - fan[k].y, g = expf(-(dx * dx + dy * dy) / (2 * 0.035f * 0.035f));
          fx += fan[k].s * g * cosf(fan[k].a); fy += fan[k].s * g * sinf(fan[k].a);
        }
        // 烟源：底部中央
        float sx = px - 0.5f, sy = py - 0.9f;
        if (t < 50 && sx * sx + sy * sy < 0.06f * 0.06f) d[IX(i, j)] += 0.6f;
        fy -= 0.25f * d[IX(i, j)];   // 浮力（向上为负）
        u[IX(i, j)] += DT * fx * 0.02f; v[IX(i, j)] += DT * fy * 0.02f;
      }
    project(u, v, u0, v0);
    memcpy(u0, u, sizeof u); memcpy(v0, v, sizeof v);
    advect(1, u, u0, u0, v0); advect(2, v, v0, u0, v0);
    project(u, v, u0, v0);
    memcpy(d0, d, sizeof d); advect(0, d, d0, u, v);
    for (int k = 0; k < SZ; k++) d[k] *= 0.999f;
    if (frames) write_frame(frames, t);
  }
  double num = 0, den = 0;
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) {
      double x = d[IX(i, j)]; if (x > 1) x = 1; if (x < 0) x = 0;
      double y = m[(j - 1) * N + (i - 1)]; num += x < y ? x : y; den += x > y ? x : y;
    }
  printf("score %.6f\n", den > 0 ? num / den : 0);
  if (!quiet) printf("fans %d budget_used %.3f / %.0f\n", nf, used, BUDGET);
  return 0;
}
