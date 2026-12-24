// 烟雾成字：2D 烟雾模拟器（Stam stable fluids，128×128），风扇只能装在四周边框上。
// 用法: ./smoke <controls.txt> <target.pgm> [--frames DIR] [--quiet]
// controls.txt 每行一台风扇，仍是 6 个数：s 0 theta strength t0 t1
//   s ∈ [0,4)：沿边框一圈的位置。0–1 上边（左→右），1–2 右边（上→下），2–3 下边（右→左），3–4 左边（下→上）
//   第 2 个数是占位，写 0（被忽略）
//   theta ∈ [-1.2, 1.2]：相对“向内法线”的偏角（弧度），按屏幕坐标（y 向下）从法线朝切向 (dx,dy)=(−ny,nx) 一侧转
//   strength ≥ 0，0 ≤ t0 < t1 ≤ 150（整数步）；最多 32 台；预算 Σ strength × (t1 − t0) ≤ 1200
// 风柱：p = 出风口，dir = 射流方向，r = 格心 − p，along = r·dir，across = r×dir
//   g = exp(−across²/(2W²)) · exp(−max(along,0)/L) · sigmoid(along·K)；力 = strength · g · dir · DT · GAIN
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
#define FAN_W 0.035f     // 风柱横向高斯半宽（画面边长为 1）
#define FAN_L 0.40f      // 沿射流方向的指数衰减射程
#define FAN_K 200.0f     // 出风口平滑阶跃 sigmoid(along·K) 的陡度
#define FAN_GAIN 0.02f   // 力的增益
#define THETA_MAX 1.2f   // 相对向内法线的最大偏角（弧度）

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

typedef struct { float x, y, a, s; int t0, t1; } Fan;   // x = 边框坐标 s，y 占位，a = theta
typedef void (*frame_cb)(int t, const float *d, void *ctx);

static float Gf[MAXFAN][N * N], Gdx[MAXFAN], Gdy[MAXFAN];

// 边框坐标 → 出风口位置与射流方向
static void edge_frame(float sp, float th, float *px, float *py, float *dxr, float *dyr) {
  int side = (int)floorf(sp); if (side < 0) side = 0; if (side > 3) side = 3;
  float f = sp - side, nx, ny;
  if (side == 0) { *px = f; *py = 0; nx = 0; ny = 1; }
  else if (side == 1) { *px = 1; *py = f; nx = -1; ny = 0; }
  else if (side == 2) { *px = 1 - f; *py = 1; nx = 0; ny = -1; }
  else { *px = 0; *py = 1 - f; nx = 1; ny = 0; }
  float ca = cosf(th), sa = sinf(th);
  *dxr = nx * ca - ny * sa; *dyr = nx * sa + ny * ca;
}

// 引擎 E。返回 soft IoU；dout 可为 NULL（否则写入 N*N 末帧密度，裁到 [0,1] 前）
double smoke_sim(const Fan *fan, int nf, const float *m, float *dout, frame_cb frames, void *ctx) {
  if (nf > MAXFAN) nf = MAXFAN;
  for (int k = 0; k < nf; k++) {
    float fpx, fpy, dxr, dyr;
    edge_frame(fan[k].x, fan[k].a, &fpx, &fpy, &dxr, &dyr);
    Gdx[k] = dxr; Gdy[k] = dyr;
    for (int j = 1; j <= N; j++)
      for (int i = 1; i <= N; i++) {
        float px = (i - 0.5f) / N, py = (j - 0.5f) / N;
        float rx = px - fpx, ry = py - fpy;
        float along = rx * dxr + ry * dyr, across = ry * dxr - rx * dyr;
        float al = along > 0 ? along : 0;
        Gf[k][(j - 1) * N + (i - 1)] = expf(-(across * across) / (2 * FAN_W * FAN_W)) * expf(-al / FAN_L) * (1 / (1 + expf(-along * FAN_K)));
      }
  }
  memset(u, 0, sizeof u); memset(v, 0, sizeof v); memset(d, 0, sizeof d);
  for (int t = 0; t < STEPS; t++) {
    memset(u0, 0, sizeof u0); memset(v0, 0, sizeof v0);
    for (int j = 1; j <= N; j++)
      for (int i = 1; i <= N; i++) {
        float fx = 0, fy = 0, px = (i - 0.5f) / N, py = (j - 0.5f) / N;
        for (int k = 0; k < nf; k++) {
          if (t < fan[k].t0 || t >= fan[k].t1) continue;
          float sg = fan[k].s * Gf[k][(j - 1) * N + (i - 1)];
          fx += sg * Gdx[k]; fy += sg * Gdy[k];
        }
        // 烟源：底部中央
        float sx = px - 0.5f, sy = py - 0.9f;
        if (t < 50 && sx * sx + sy * sy < 0.06f * 0.06f) d[IX(i, j)] += 0.6f;
        float by = -0.25f * d[IX(i, j)];   // 浮力（向上为负），增益固定 0.02（与 v0 相同）
        u[IX(i, j)] += DT * fx * FAN_GAIN; v[IX(i, j)] += DT * fy * FAN_GAIN + DT * by * 0.02f;
      }
    project(u, v, u0, v0);
    memcpy(u0, u, sizeof u); memcpy(v0, v, sizeof v);
    advect(1, u, u0, u0, v0); advect(2, v, v0, u0, v0);
    project(u, v, u0, v0);
    memcpy(d0, d, sizeof d); advect(0, d, d0, u, v);
    for (int k = 0; k < SZ; k++) d[k] *= 0.999f;
    if (frames) frames(t, d, ctx);
  }
  double num = 0, den = 0;
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) {
      double x = d[IX(i, j)]; if (x > 1) x = 1; if (x < 0) x = 0;
      double y = m[(j - 1) * N + (i - 1)]; num += x < y ? x : y; den += x > y ? x : y;
      if (dout) dout[(j - 1) * N + (i - 1)] = d[IX(i, j)];
    }
  return den > 0 ? num / den : 0;
}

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

static void frame_cb_write(int t, const float *dd, void *ctx) {
  char p[512]; snprintf(p, sizeof p, "%s/f%03d.pgm", (const char *)ctx, t);
  FILE *fp = fopen(p, "wb"); if (!fp) return;
  fprintf(fp, "P5 %d %d 255\n", N, N);
  for (int j = 1; j <= N; j++)
    for (int i = 1; i <= N; i++) { float x = dd[IX(i, j)]; if (x > 1) x = 1; if (x < 0) x = 0; fputc((int)(x * 255), fp); }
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
        !(f.x >= 0 && f.x < 4) || !(f.a >= -THETA_MAX && f.a <= THETA_MAX) || !(f.s >= 0) || !isfinite(f.s) ||
        f.t0 < 0 || f.t1 > CTRL_END || f.t0 >= f.t1) {
      printf("score 0.000000\ninvalid control line: %s", line); return 0; }
    fan[nf++] = f; used += f.s * (f.t1 - f.t0);
  }
  fclose(fc);
  if (used > BUDGET + 1e-6) { printf("score 0.000000\nover budget: %.3f > %.0f\n", used, BUDGET); return 0; }
  double sc = smoke_sim(fan, nf, m, NULL, frames ? frame_cb_write : NULL, (void *)frames);
  printf("score %.6f\n", sc);
  if (!quiet) printf("fans %d budget_used %.3f / %.0f\n", nf, used, BUDGET);
  return 0;
}
