/*
 * RAFIDAIN R7 — embedded runtime of the learned bimanual controller.
 *
 * Dependency-free C99 (only <math.h>, <stdint.h>, <string.h>).  Runs on any
 * controller with an FPU: Teensy 4.x / STM32H7 / STM32G4 (Cortex-M7/M4F),
 * ESP32-S3, Raspberry Pi, Jetson.  Everything robot-specific — kinematic tree,
 * inertias, limits, gains, network weights — is generated from the simulator by
 *     python -m rafidain.export.firmware
 * into rafidain_model.h and rafidain_weights.h, so this file never changes.
 *
 * Real-time structure (identical to the simulation that trained the policy):
 *
 *   every 20 ms (50 Hz)      rf_read_feedback() for the 14 drives
 *                            rf_build_obs()  → rf_policy() → rf_apply_action()
 *   every 2 ms (500 Hz) × 10 rf_setpoint(k)  → rf_mit_pack() → CAN frames
 *
 * The drives run their own current loop and the MIT impedance law
 *        τ = kp (q_cmd − q) + kd (v_cmd − q̇) + τ_ff ,
 * τ_ff carries the rigid-body model (gravity + Coriolis, Newton–Euler) plus the
 * part of the damping that exceeds the drive's Kd range.
 */
#ifndef RAFIDAIN_H
#define RAFIDAIN_H

#include <stdint.h>

#ifndef RF_REAL
#define RF_REAL double          /* use float on MCUs without a double-precision FPU */
#endif

#define RF_NJ 7                 /* joints per arm                 */
#define RF_NA 2                 /* arms: 0 = right (الفرات), 1 = left (دجلة) */
#define RF_NQ 14                /* controlled joints               */
#define RF_NB 9                 /* moving bodies per arm (7 links + 2 jaws) */

typedef struct {
    /* measured */
    RF_REAL q[RF_NQ];           /* joint positions  [rad]  right arm then left arm */
    RF_REAL dq[RF_NQ];          /* joint velocities [rad/s] */
    RF_REAL grip[RF_NA][2];     /* jaw openings [m]  (finger a, finger b) */
    RF_REAL dgrip[RF_NA][2];
    /* task */
    RF_REAL goal_pos[RF_NA][3]; /* tool centre point goals, world frame [m] */
    RF_REAL goal_rot[RF_NA][9]; /* goal orientations, row-major 3×3         */
    /* controller memory */
    RF_REAL q_des[RF_NQ];       /* set-point issued at the last policy step  */
    RF_REAL q_des_prev[RF_NQ];  /* set-point of the step before              */
    float   prev_action[RF_NQ];
} rf_state_t;

/* life cycle -------------------------------------------------------------- */
void rf_init(rf_state_t *s, const RF_REAL q_measured[RF_NQ]);    /* q_des := q */

/* kinematics / dynamics --------------------------------------------------- */
void rf_tcp_pose(int arm, const RF_REAL q[RF_NJ], RF_REAL pos[3], RF_REAL rot[9]);
void rf_bias(int arm, const RF_REAL q[RF_NJ], const RF_REAL dq[RF_NJ], const RF_REAL grip[2],
             const RF_REAL dgrip[2], RF_REAL tau[RF_NJ]);         /* gravity + Coriolis [N·m] */
void rf_rotvec(const RF_REAL r[9], RF_REAL v[3]);                  /* log map SO(3) → axis·angle */

/* policy ------------------------------------------------------------------ */
void rf_build_obs(const rf_state_t *s, float obs[]);             /* RF_OBS_DIM values */
void rf_policy(const float obs[], float action[RF_NQ]);           /* MLP, normaliser folded in */
void rf_apply_action(rf_state_t *s, const float action[RF_NQ]);  /* → new q_des */
void rf_base_action(const rf_state_t *s, float base[RF_NQ], RF_REAL gate[RF_NA]); /* classical law + authority of the correction */
void rf_jacobian(int arm, const RF_REAL q[RF_NJ], RF_REAL jac[6][RF_NJ]);
void rf_task_to_joint(int arm, const RF_REAL q[RF_NJ], const RF_REAL q_des[RF_NJ], const float act[7], RF_REAL dq[RF_NJ]);

/* 500 Hz set-points inside a policy step (k = 0 … RF_CHUNKS-1) -------------- */
void rf_setpoint(const rf_state_t *s, int k, RF_REAL q_cmd[RF_NQ], RF_REAL v_cmd[RF_NQ],
                 RF_REAL tau_ff[RF_NQ]);

/* Damiao MIT-mode CAN frames ---------------------------------------------- */
void rf_mit_pack(int joint, RF_REAL p, RF_REAL v, RF_REAL kp, RF_REAL kd, RF_REAL t, uint8_t out[8]);
void rf_mit_command(int joint, RF_REAL q_cmd, RF_REAL v_cmd, RF_REAL tau_ff, uint8_t out[8]);
void rf_gripper_command(int arm, RF_REAL opening_per_finger, uint8_t out[8]);   /* metres, 0 = closed */
int  rf_mit_unpack(int joint, const uint8_t in[8], RF_REAL *p, RF_REAL *v, RF_REAL *t,
                   int *err, int *t_mos, int *t_rotor);           /* returns the motor id */

#endif
