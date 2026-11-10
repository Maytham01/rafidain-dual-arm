/*
 * RAFIDAIN R7 — reference real-time loop for the controller board.
 *
 * Portable: the four functions marked PORT are the only board-specific code.
 * Implement them with your HAL (STM32 FDCAN, Teensy FlexCAN_T4, SocketCAN on a
 * Raspberry Pi / Jetson …) and call rf_main_loop() from main().
 *
 *   bus 0 : right arm (الفرات)  motor IDs 0x01–0x07, gripper 0x08
 *   bus 1 : left  arm (دجلة)    motor IDs 0x11–0x17, gripper 0x18
 *
 * Timing (identical to the simulator that trained the policy):
 *   500 Hz  send 14 MIT frames, read 14 feedback frames
 *    50 Hz  observation → policy → new set-points   (every RF_CHUNKS ticks)
 *
 * Safety: the loop refuses to enable the drives until every motor has answered,
 * stops on a missing frame (watchdog), on a joint outside its range, and on the
 * external E-stop input.  Torque is never commanded beyond the actuator's
 * T_MAX and the drives keep their own current limits.
 */
#include <stdint.h>
#include <string.h>
#include "rafidain.h"
#include "rafidain_model.h"

/* ── PORT: board-specific functions ───────────────────────────────────────── */
int      port_can_send(int bus, uint16_t id, const uint8_t data[8]);          /* 0 = ok */
int      port_can_recv(int bus, uint16_t *id, uint8_t data[8]);               /* 1 = frame read, 0 = none */
uint32_t port_micros(void);
int      port_estop_pressed(void);
/* goal source: a host PC, a joystick, a vision node … (returns 1 when a new goal arrived) */
int      port_get_goal(RF_REAL pos[RF_NA][3], RF_REAL rot[RF_NA][9]);
/* gripper openings per finger [m] from the task layer (the cooperation scenarios run on the host) */
void     port_get_grip(RF_REAL opening[RF_NA]);

#define TICK_US 2000u                    /* 500 Hz */
#define FEEDBACK_TIMEOUT_TICKS 5         /* 10 ms without a frame from a motor → stop */

static const uint8_t DM_ENABLE[8]  = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFC};
static const uint8_t DM_DISABLE[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFD};

static int bus_of(int j) { return j < RF_NJ ? 0 : 1; }

static void all_drives(const uint8_t cmd[8]) {
    for (int j = 0; j < RF_NQ; ++j) port_can_send(bus_of(j), RF_CAN_ID[j], cmd);
}

/* read every pending feedback frame; returns the number of joints refreshed */
static int read_feedback(rf_state_t *s, int age[RF_NQ]) {
    uint16_t id;
    uint8_t data[8];
    int got = 0;
    for (int bus = 0; bus < 2; ++bus)
        while (port_can_recv(bus, &id, data)) {
            for (int j = 0; j < RF_NQ; ++j) {
                if (bus_of(j) != bus || (data[0] & 0x0F) != (RF_CAN_ID[j] & 0x0F)) continue;
                RF_REAL p, v, t;
                int err, tm, tr;
                rf_mit_unpack(j, data, &p, &v, &t, &err, &tm, &tr);
                if (err > 1) return -1 - j;              /* 0 = disabled, 1 = enabled, ≥ 8 = fault codes */
                s->q[j] = p;
                s->dq[j] = v;
                age[j] = 0;
                ++got;
            }
        }
    return got;
}

static int joints_in_range(const rf_state_t *s) {
    for (int j = 0; j < RF_NQ; ++j)
        if (s->q[j] < RF_Q_LO_CMD[j] - 0.05 || s->q[j] > RF_Q_HI_CMD[j] + 0.05) return 0;
    return 1;
}

int rf_main_loop(void) {
    rf_state_t s;
    memset(&s, 0, sizeof s);
    int age[RF_NQ];
    for (int j = 0; j < RF_NQ; ++j) age[j] = 1000;

    /* 1. enable, then wait until every drive has reported its position */
    all_drives(DM_ENABLE);
    uint32_t t0 = port_micros();
    for (;;) {
        if (read_feedback(&s, age) < 0) { all_drives(DM_DISABLE); return -1; }
        int ok = 1;
        for (int j = 0; j < RF_NQ; ++j) ok &= (age[j] == 0);
        if (ok) break;
        if (port_micros() - t0 > 500000u) { all_drives(DM_DISABLE); return -2; }   /* a motor is missing */
    }
    rf_init(&s, s.q);                         /* hold the current pose: q_des := q */
    for (int a = 0; a < RF_NA; ++a) {         /* until a goal arrives, the goal is "stay here" */
        RF_REAL p[3], r[9];
        rf_tcp_pose(a, &s.q[a * RF_NJ], p, r);
        memcpy(s.goal_pos[a], p, sizeof p);
        memcpy(s.goal_rot[a], r, sizeof r);
    }

    /* 2. real-time loop */
    uint32_t next = port_micros();
    int k = 0;
    for (;;) {
        while ((int32_t)(port_micros() - next) < 0) { }
        next += TICK_US;

        if (read_feedback(&s, age) < 0 || port_estop_pressed() || !joints_in_range(&s)) break;
        int stale = 0;
        for (int j = 0; j < RF_NQ; ++j) stale |= (++age[j] > FEEDBACK_TIMEOUT_TICKS);
        if (stale) break;

        if (k == 0) {                         /* 50 Hz: the learned controller */
            port_get_goal(s.goal_pos, s.goal_rot);
            float obs[RF_OBS_DIM], act[RF_NQ];
            rf_build_obs(&s, obs);
            rf_policy(obs, act);
            rf_apply_action(&s, act);
        }
        RF_REAL qc[RF_NQ], vc[RF_NQ], tf[RF_NQ];   /* 500 Hz: interpolated set-points + Newton–Euler feed-forward */
        rf_setpoint(&s, k, qc, vc, tf);
        for (int j = 0; j < RF_NQ; ++j) {
            uint8_t fr[8];
            rf_mit_command(j, qc[j], vc[j], tf[j], fr);
            port_can_send(bus_of(j), RF_CAN_ID[j], fr);
        }
        RF_REAL grip[RF_NA];
        port_get_grip(grip);
        for (int a = 0; a < RF_NA; ++a) {           /* grippers: one MIT frame each, same 500 Hz tick */
            uint8_t fr[8];
            rf_gripper_command(a, grip[a], fr);
            port_can_send(a, RF_GRIP_CAN_ID[a], fr);
        }
        k = (k + 1) % RF_CHUNKS;
    }
    all_drives(DM_DISABLE);                   /* drives coast; brakes/sitting pose are handled mechanically */
    return 0;
}
