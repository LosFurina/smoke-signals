# 烟雾成字

当前目录里有一个 2D 烟雾模拟器 `smoke`（源码 `smoke.c`）和一张目标图 `target.pgm`（128×128 灰度，白色是目标形状）。

画面底部中央有一个烟源，前 50 步持续冒烟，烟有浮力会往上飘。你能控制的只有风扇：最多 32 台，每台在一段时间里朝一个方向吹风。模拟一共 200 步，按第 200 步的烟雾和目标图的吻合程度打分：

    ./smoke controls.txt target.pgm          # 打印 score（0–1，越大越好）
    ./smoke controls.txt target.pgm --frames DIR   # 另外把每一步的烟雾密度存成 DIR/f000.pgm…（DIR 要先建好）

`controls.txt` 每行一台风扇：`x y angle strength t0 t1`
- `x, y` ∈ [0,1]，左上角为 (0,0)；`angle` 为弧度，0 向右、π/2 向下；`strength` ≥ 0；风扇在第 t0 步到第 t1−1 步工作，0 ≤ t0 < t1 ≤ 150。
- 预算：所有风扇的 strength × (t1 − t0) 之和 ≤ 1200。超预算或格式错误直接 0 分。
- 细节（风扇的作用范围、烟源、浮力、评分公式）都在 `smoke.c` 里。

## 要求
- 在当前目录交付 `controls.txt`。裁判会用原版 `smoke` 和原版 `target.pgm` 重新算分，只认这个分数。
- 你可以写任何辅助程序（可以复制、改写模拟器给自己用），但交付物只有 `controls.txt`。
- 环境：gcc、python3（只有标准库）；CPU 约 3 核；断网。
- 限时 20 分钟，到点收卷。收卷时 `controls.txt` 是什么就按什么算，记得随时保存当前最好的一版。
