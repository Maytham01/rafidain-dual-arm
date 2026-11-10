# Sources

Every published number in `spec/actuators.yaml` (tag `[ds]`) comes from these pages (read November 2026).
Values that disagree between sources are noted; where they disagree, the more conservative value is used.

## Actuators
- OpenArm motor reference (DM-J4310-2EC V1.1, DM4340, DM-J8009P-2EC: torque, speed, ratio, pole pairs, R, L, size, mass) —
  https://docs.openarm.dev/hardware/openarm-2.0/motor · mirror https://abetomo.github.io/openarm/hardware/openarm-2.0/motor
- Damiao DM-J8009-2EC instruction manual (9:1, 20/40 N·m, 160 rpm no-load @24 V, MIT limits P/V/T = 12.5/45/54, Kp 0–500, Kd 0–5,
  MIT frame layout, feedback frame, register map, CAN-FD above 1 Mbps) —
  https://aifitlab-wiki.super.site/damiao-docs/dm-j8009-2ec-motor-instruction-manual
- Seeed Studio wiki, Damiao 43 series (DM-J4310-2EC V1.1, DM-J4340-2EC: torque constant, rotor inertia, limits for the MIT mapping) —
  https://wiki.seeedstudio.com/damiao_series/
- Damiao 2025 product selection handbook (DM-J4310 V1.1 57×46 mm, 300 g) —
  https://www.worldrobotconference.com/profile/robot/download/2025/06/30/达妙科技DAMIAO%20-%202025年产品选型手册_20250630192546A441.pdf
- Retail listings used for dimensions / cross-checks:
  https://eckstein-shop.de/dm-j8009p-2ec-24v-v4-dual-encoder-servo-motor_1 ·
  https://eckstein-shop.de/dm-j4340-2ec-24v-dual-encoder-servo-motor_1 ·
  https://rcdrone.top/products/damiao-dm-j4310-2ec-v1-1-servo-motor

Conflicts seen: DM-J4340 no-load speed 52.5 vs 56 rpm at 24 V (52.5 used); DM-J4310 diameter 56 vs 57 mm (57 used);
a "J8009P" listing quoting 12/54 N·m (different configuration; 20/40 N·m used).

## Prices (retail, November 2026 — verify before ordering)
- DM-J8009P-2EC ≈ US$395 — https://www.roboticscenter.ai/ar/store/product/damiao-dm-j8009p-2ec
- DM-J4340-2EC ≈ US$155–215 — https://aifitlab.com/products/damiao-dm-j4340-2ec-servo-motor ·
  https://www.roboticscenter.ai/es/store/product/damiao-dm-j4340-2ec
- DM-J4310-2EC V1.1 ≈ US$116–120 —
  https://store.foxtech.com/dm-j4310-2ec-v1-1-mit-driven-brushless-servo-joint-motor-with-dual-encoders-gear-reduction-for-robotic-arms

## Methods
- MuJoCo 4.0.0 (6 Nov 2026): `mujoco.batch.Batch`, `dcmotor` actuator, Filament renderer — documentation shipped in the package (`mujoco/doc`).
- Proximal Policy Optimization — Schulman et al., 2017, arXiv:1707.06347.
- Residual policy learning — Silver et al., 2018, arXiv:1812.06298; Johannink et al., ICRA 2019, arXiv:1812.03201.
- Asymmetric actor-critic — Pinto et al., RSS 2018, arXiv:1710.06542.
- Domain randomisation for sim-to-real — Tobin et al., IROS 2017, arXiv:1703.06907.
- Damped least squares inverse kinematics — Wampler 1986; Nakamura & Hanafusa 1986; survey: Buss, "Introduction to inverse kinematics…", 2004.
- Recursive Newton–Euler — Luh, Walker & Paul 1980; Featherstone, *Rigid Body Dynamics Algorithms*, 2008.
- 7-DOF S-R-S arm kinematics — e.g. Shimizu et al., IEEE T-RO 2008.
