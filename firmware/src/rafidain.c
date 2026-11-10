/* RAFIDAIN R7 — embedded runtime.  See rafidain.h. */
#include "rafidain.h"
#include "rafidain_model.h"
#include "rafidain_weights.h"

#include <math.h>
#include <string.h>

typedef RF_REAL R;

static R clampr(R x, R lo, R hi) { return x < lo ? lo : (x > hi ? hi : x); }

/* ── small linear algebra (row-major 3×3) ─────────────────────────────────── */
static void mat_mul(const R a[9], const R b[9], R c[9]) {
    R t[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            t[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    memcpy(c, t, sizeof t);
}
static void mat_vec(const R a[9], const R v[3], R o[3]) {
    R t[3];
    for (int i = 0; i < 3; ++i) t[i] = a[3 * i] * v[0] + a[3 * i + 1] * v[1] + a[3 * i + 2] * v[2];
    memcpy(o, t, sizeof t);
}
static void cross(const R a[3], const R b[3], R c[3]) {
    R t[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    memcpy(c, t, sizeof t);
}
static void quat2mat(const R q[4], R m[9]) {
    R w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y - w * z);     m[2] = 2 * (x * z + w * y);
    m[3] = 2 * (x * y + w * z);     m[4] = 1 - 2 * (x * x + z * z); m[5] = 2 * (y * z - w * x);
    m[6] = 2 * (x * z - w * y);     m[7] = 2 * (y * z + w * x);     m[8] = 1 - 2 * (x * x + y * y);
}
static void axis_angle(const R ax[3], R a, R m[9]) {     /* Rodrigues */
    R c = cos(a), s = sin(a), t = 1 - c, x = ax[0], y = ax[1], z = ax[2];
    m[0] = t * x * x + c;     m[1] = t * x * y - s * z; m[2] = t * x * z + s * y;
    m[3] = t * x * y + s * z; m[4] = t * y * y + c;     m[5] = t * y * z - s * x;
    m[6] = t * x * z - s * y; m[7] = t * y * z + s * x; m[8] = t * z * z + c;
}

/* ── forward kinematics of one arm ──────────────────────────────────────────
 * qb[] holds the 9 joint coordinates of the moving bodies (7 hinges, 2 jaws).   */
static void fk_bodies(int arm, const R qb[RF_NB], R pos[RF_NB][3], R rot[RF_NB][9]) {
    const rf_body_t *B = RF_BODY[arm];
    for (int i = 0; i < RF_NB; ++i) {
        const R *pp = B[i].parent < 0 ? RF_BASE_POS[arm] : pos[B[i].parent];
        const R *pr = B[i].parent < 0 ? RF_BASE_ROT[arm] : rot[B[i].parent];
        R d[3], ql[9], rl[9];
        mat_vec(pr, B[i].pos, d);
        quat2mat(B[i].quat, ql);
        mat_mul(pr, ql, rot[i]);
        for (int k = 0; k < 3; ++k) pos[i][k] = pp[k] + d[k];
        if (B[i].jtype == RF_HINGE) {
            axis_angle(B[i].axis, qb[i], rl);
            mat_mul(rot[i], rl, rot[i]);
        } else {                                   /* slide: translate along the axis */
            R a[3];
            mat_vec(rot[i], B[i].axis, a);
            for (int k = 0; k < 3; ++k) pos[i][k] += a[k] * qb[i];
        }
    }
}

void rf_tcp_pose(int arm, const R q[RF_NJ], R p[3], R r[9]) {
    R qb[RF_NB] = {0}, pos[RF_NB][3], rot[RF_NB][9], d[3];
    for (int j = 0; j < RF_NJ; ++j) qb[j] = q[j];
    fk_bodies(arm, qb, pos, rot);
    mat_vec(rot[RF_TCP_BODY], RF_TCP_LOCAL, d);
    for (int k = 0; k < 3; ++k) p[k] = pos[RF_TCP_BODY][k] + d[k];
    memcpy(r, rot[RF_TCP_BODY], 9 * sizeof(R));
}

/* ── recursive Newton–Euler, q̈ = 0 → gravity + Coriolis/centrifugal ─────── */
void rf_bias(int arm, const R q[RF_NJ], const R dq[RF_NJ], const R grip[2], const R dgrip[2], R tau[RF_NJ]) {
    const rf_body_t *B = RF_BODY[arm];
    R qb[RF_NB], vb[RF_NB], pos[RF_NB][3], rot[RF_NB][9];
    R w[RF_NB][3], al[RF_NB][3], ao[RF_NB][3], z[RF_NB][3], f[RF_NB][3], n[RF_NB][3], com[RF_NB][3];
    for (int j = 0; j < RF_NJ; ++j) { qb[j] = q[j]; vb[j] = dq[j]; }
    qb[7] = grip[0]; qb[8] = grip[1]; vb[7] = dgrip[0]; vb[8] = dgrip[1];
    fk_bodies(arm, qb, pos, rot);
    /* forward pass: velocities and accelerations (gravity enters as a base acceleration) */
    for (int i = 0; i < RF_NB; ++i) {
        int p = B[i].parent;
        const R zero[3] = {0, 0, 0};
        const R *wp = p < 0 ? zero : w[p], *alp = p < 0 ? zero : al[p];
        R ap[3], r[3], t1[3], t2[3];
        if (p < 0) { for (int k = 0; k < 3; ++k) ap[k] = -RF_GRAVITY[k]; }
        else memcpy(ap, ao[p], sizeof ap);
        const R *op = p < 0 ? RF_BASE_POS[arm] : pos[p];
        mat_vec(rot[i], B[i].axis, z[i]);
        for (int k = 0; k < 3; ++k) r[k] = pos[i][k] - op[k];
        cross(alp, r, t1);
        cross(wp, r, t2); cross(wp, t2, t2);
        for (int k = 0; k < 3; ++k) ao[i][k] = ap[k] + t1[k] + t2[k];
        if (B[i].jtype == RF_HINGE) {
            R wz[3];
            for (int k = 0; k < 3; ++k) { wz[k] = z[i][k] * vb[i]; w[i][k] = wp[k] + wz[k]; }
            cross(wp, wz, t1);
            for (int k = 0; k < 3; ++k) al[i][k] = alp[k] + t1[k];
        } else {
            R vz[3];
            for (int k = 0; k < 3; ++k) { vz[k] = z[i][k] * vb[i]; w[i][k] = wp[k]; al[i][k] = alp[k]; }
            cross(wp, vz, t1);
            for (int k = 0; k < 3; ++k) ao[i][k] += 2 * t1[k];
        }
        /* centre of mass, its acceleration, then the Newton–Euler wrench */
        R c[3], ac[3], Iw[9], Rt[9], tmp[9], Iwv[3], Ial[3];
        mat_vec(rot[i], B[i].ipos, c);
        cross(al[i], c, t1);
        cross(w[i], c, t2); cross(w[i], t2, t2);
        for (int k = 0; k < 3; ++k) { ac[k] = ao[i][k] + t1[k] + t2[k]; com[i][k] = c[k]; }
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Rt[3 * a + b] = rot[i][3 * b + a];
        mat_mul(rot[i], B[i].inertia, tmp);
        mat_mul(tmp, Rt, Iw);
        mat_vec(Iw, w[i], Iwv);
        mat_vec(Iw, al[i], Ial);
        cross(w[i], Iwv, t1);
        for (int k = 0; k < 3; ++k) { f[i][k] = B[i].mass * ac[k]; n[i][k] = Ial[k] + t1[k]; }
        cross(c, f[i], t2);                                     /* moment about the body origin */
        for (int k = 0; k < 3; ++k) n[i][k] += t2[k];
    }
    /* backward pass: accumulate children, project on the joint axes */
    for (int i = RF_NB - 1; i >= 0; --i) {
        int p = B[i].parent;
        if (p >= 0) {
            R r[3], t1[3];
            for (int k = 0; k < 3; ++k) r[k] = pos[i][k] - pos[p][k];
            cross(r, f[i], t1);
            for (int k = 0; k < 3; ++k) { f[p][k] += f[i][k]; n[p][k] += n[i][k] + t1[k]; }
        }
    }
    for (int j = 0; j < RF_NJ; ++j)
        tau[j] = z[j][0] * n[j][0] + z[j][1] * n[j][1] + z[j][2] * n[j][2];
    (void)com;
}

/* ── SO(3) logarithm, same branches as the simulator's implementation ─────── */
void rf_rotvec(const R r[9], R v[3]) {
    R tr = (r[0] + r[4] + r[8] - 1) / 2;
    if (tr > 1) tr = 1;
    if (tr < -1) tr = -1;
    R ang = acos(tr), s = sin(ang);
    R u[3] = {r[7] - r[5], r[2] - r[6], r[3] - r[1]};
    if (s > 1e-4) {
        R k = ang / (2 * s);
        for (int i = 0; i < 3; ++i) v[i] = u[i] * k;
    } else if (ang <= 1.0) {
        for (int i = 0; i < 3; ++i) v[i] = 0.5 * u[i];
    } else {                                   /* angle ≈ π: through the quaternion */
        R q[4], t = r[0] + r[4] + r[8];
        if (t > 0) {
            R s4 = sqrt(t + 1) * 2;
            q[0] = 0.25 * s4; q[1] = (r[7] - r[5]) / s4; q[2] = (r[2] - r[6]) / s4; q[3] = (r[3] - r[1]) / s4;
        } else if (r[0] > r[4] && r[0] > r[8]) {
            R s4 = sqrt(1 + r[0] - r[4] - r[8]) * 2;
            q[0] = (r[7] - r[5]) / s4; q[1] = 0.25 * s4; q[2] = (r[1] + r[3]) / s4; q[3] = (r[2] + r[6]) / s4;
        } else if (r[4] > r[8]) {
            R s4 = sqrt(1 + r[4] - r[0] - r[8]) * 2;
            q[0] = (r[2] - r[6]) / s4; q[1] = (r[1] + r[3]) / s4; q[2] = 0.25 * s4; q[3] = (r[5] + r[7]) / s4;
        } else {
            R s4 = sqrt(1 + r[8] - r[0] - r[4]) * 2;
            q[0] = (r[3] - r[1]) / s4; q[1] = (r[2] + r[6]) / s4; q[2] = (r[5] + r[7]) / s4; q[3] = 0.25 * s4;
        }
        if (q[0] < 0) for (int i = 0; i < 4; ++i) q[i] = -q[i];
        R sn = sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        R a = 2 * atan2(sn, q[0]);
        for (int i = 0; i < 3; ++i) v[i] = sn > 0 ? q[i + 1] / sn * a : 0;
    }
}

/* ── observation (must match envs/dual_arm.py::_observe, noise-free branch) ── */
void rf_build_obs(const rf_state_t *s, float obs[]) {
    int o = 0;
    for (int j = 0; j < RF_NQ; ++j) obs[o++] = (float)((s->q[j] - RF_Q_MID[j]) / RF_Q_HALF[j]);
    for (int j = 0; j < RF_NQ; ++j) obs[o++] = (float)(0.25 * s->dq[j]);
    for (int j = 0; j < RF_NQ; ++j) obs[o++] = (float)(4.0 * (s->q_des[j] - s->q[j]));
    for (int j = 0; j < RF_NQ; ++j) obs[o++] = s->prev_action[j];
    R p[RF_NA][3], r[RF_NA][9], er[RF_NA][3];
    for (int a = 0; a < RF_NA; ++a) {
        R rt[9], d[9];
        rf_tcp_pose(a, &s->q[a * RF_NJ], p[a], r[a]);
        for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) rt[3 * i + k] = r[a][3 * k + i];
        mat_mul(s->goal_rot[a], rt, d);
        rf_rotvec(d, er[a]);
    }
    for (int a = 0; a < RF_NA; ++a) for (int k = 0; k < 3; ++k) obs[o++] = (float)(4.0 * (s->goal_pos[a][k] - p[a][k]));
    for (int a = 0; a < RF_NA; ++a) for (int k = 0; k < 3; ++k) obs[o++] = (float)er[a][k];
    for (int a = 0; a < RF_NA; ++a) for (int k = 0; k < 3; ++k) obs[o++] = (float)(2.0 * (s->goal_pos[a][k] - RF_SHOULDER[a][k]));
    for (int a = 0; a < RF_NA; ++a) {
        const R *g = s->goal_rot[a];
        obs[o++] = (float)g[0]; obs[o++] = (float)g[3]; obs[o++] = (float)g[6];   /* first column  */
        obs[o++] = (float)g[1]; obs[o++] = (float)g[4]; obs[o++] = (float)g[7];   /* second column */
    }
}

/* ── the network ──────────────────────────────────────────────────────────── */
static void dense(const float *w, const float *b, const float *x, float *y, int nin, int nout, int elu) {
    for (int i = 0; i < nout; ++i) {
        float acc = b[i];
        const float *wr = w + (long)i * nin;
        for (int k = 0; k < nin; ++k) acc += wr[k] * x[k];
        y[i] = (elu && acc < 0.0f) ? expm1f(acc) : acc;
    }
}

void rf_policy(const float obs[], float action[RF_NQ]) {
    static float a[RF_MAX_WIDTH], b[RF_MAX_WIDTH];
    for (int i = 0; i < RF_OBS_DIM; ++i) {
        float x = (obs[i] - RF_NORM_MEAN[i]) * RF_NORM_ISTD[i];
        a[i] = x > RF_NORM_CLIP ? RF_NORM_CLIP : (x < -RF_NORM_CLIP ? -RF_NORM_CLIP : x);
    }
    float *in = a, *out = b;
    for (int l = 0; l < RF_NLAYERS; ++l) {
        dense(RF_LAYER_W[l], RF_LAYER_B[l], in, out, RF_LAYER_IN[l], RF_LAYER_OUT[l], l < RF_NLAYERS - 1);
        float *t = in; in = out; out = t;
    }
    for (int j = 0; j < RF_NQ; ++j) action[j] = in[j] > 1.0f ? 1.0f : (in[j] < -1.0f ? -1.0f : in[j]);
}

/* ── action → set-points ──────────────────────────────────────────────────── */
void rf_init(rf_state_t *s, const R q[RF_NQ]) {
    for (int j = 0; j < RF_NQ; ++j) {
        s->q[j] = q[j]; s->dq[j] = 0; s->q_des[j] = q[j]; s->q_des_prev[j] = q[j]; s->prev_action[j] = 0;
    }
}

/* geometric Jacobian of the tool centre point (6×7, linear rows first) */
void rf_jacobian(int arm, const R q[RF_NJ], R jac[6][RF_NJ]) {
    R qb[RF_NB] = {0}, pos[RF_NB][3], rot[RF_NB][9], p[3], d[3];
    for (int j = 0; j < RF_NJ; ++j) qb[j] = q[j];
    fk_bodies(arm, qb, pos, rot);
    mat_vec(rot[RF_TCP_BODY], RF_TCP_LOCAL, d);
    for (int k = 0; k < 3; ++k) p[k] = pos[RF_TCP_BODY][k] + d[k];
    for (int j = 0; j < RF_NJ; ++j) {
        R z[3], r[3], c[3];
        mat_vec(rot[j], RF_BODY[arm][j].axis, z);
        for (int k = 0; k < 3; ++k) r[k] = p[k] - pos[j][k];
        cross(z, r, c);
        for (int k = 0; k < 3; ++k) { jac[k][j] = c[k]; jac[3 + k][j] = z[k]; }
    }
}

/* solve A X = B for a 6×6 symmetric positive-definite A (Cholesky); B (6×7) is overwritten by X */
static void chol_solve6(R A[6][6], R B[6][RF_NJ]) {
    R L[6][6] = {{0}};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j <= i; ++j) {
            R s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = (i == j) ? sqrt(s) : s / L[j][j];
        }
    for (int c = 0; c < RF_NJ; ++c) {
        R y[6];
        for (int i = 0; i < 6; ++i) {
            R s = B[i][c];
            for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
            y[i] = s / L[i][i];
        }
        for (int i = 5; i >= 0; --i) {
            R s = y[i];
            for (int k = i + 1; k < 6; ++k) s -= L[k][i] * B[k][c];
            B[i][c] = s / L[i][i];
        }
    }
}

/* one weighted DLS solve: J⁺_W,λ x + (I − J⁺_W,μ J)·W·post  (see control/task_space.py) */
static void weighted_step(R jac[6][RF_NJ], const R x[6], const R post[RF_NJ], const R w[RF_NJ], R dq[RF_NJ]) {
    R A[6][6], A0[6][6], X[6][RF_NJ], Y[6][RF_NJ], wpost[RF_NJ], jwp[6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            R s = 0;
            for (int k = 0; k < RF_NJ; ++k) s += jac[i][k] * w[k] * jac[j][k];
            A[i][j] = s + ((i == j) ? RF_LAMBDA * RF_LAMBDA : 0);
            A0[i][j] = s + ((i == j) ? RF_LAMBDA_NULL * RF_LAMBDA_NULL : 0);
        }
        for (int k = 0; k < RF_NJ; ++k) X[i][k] = Y[i][k] = jac[i][k] * w[k];
    }
    chol_solve6(A, X);                          /* X = (J W Jᵀ + λ²)⁻¹ J W ,  J⁺_W,λ = Xᵀ */
    chol_solve6(A0, Y);                         /* Y = (J W Jᵀ + μ²)⁻¹ J W ,  J⁺_W,μ = Yᵀ */
    for (int k = 0; k < RF_NJ; ++k) wpost[k] = w[k] * post[k];
    for (int i = 0; i < 6; ++i) {
        R s = 0;
        for (int k = 0; k < RF_NJ; ++k) s += jac[i][k] * wpost[k];
        jwp[i] = s;
    }
    for (int j = 0; j < RF_NJ; ++j) {
        R s = wpost[j];
        for (int i = 0; i < 6; ++i) s += X[i][j] * x[i] - Y[i][j] * jwp[i];
        dq[j] = s;
    }
}

/* task-space action of one arm → joint set-point increment, with joint-limit weighting (Chan & Dubey) */
void rf_task_to_joint(int arm, const R q[RF_NJ], const R q_des[RF_NJ], const float act[7], R dq[RF_NJ]) {
    R jac[6][RF_NJ], x[6], a[7], post[RF_NJ], w[RF_NJ];
    for (int i = 0; i < 7; ++i) a[i] = clampr(act[i], -1, 1);
    for (int k = 0; k < 3; ++k) { x[k] = a[k] * RF_V_LIN * RF_POLICY_DT; x[3 + k] = a[3 + k] * RF_W_ANG * RF_POLICY_DT; }
    rf_jacobian(arm, q, jac);
    R sgain = 0.5 * (a[6] + 1) * RF_K_POST * RF_POLICY_DT;
    for (int j = 0; j < RF_NJ; ++j) { post[j] = (RF_Q_HOME[arm * RF_NJ + j] - q[j]) * sgain; w[j] = 1; }
    weighted_step(jac, x, post, w, dq);
    for (int j = 0; j < RF_NJ; ++j) {          /* second pass: weight joints moving into a near limit */
        int i = arm * RF_NJ + j;
        R room = dq[j] > 0 ? RF_Q_HI_CMD[i] - q_des[j] : q_des[j] - RF_Q_LO_CMD[i];
        R r = clampr(room / RF_LIMIT_MARGIN, RF_W_MIN_SQRT, 1);
        w[j] = r * r;
    }
    weighted_step(jac, x, post, w, dq);
    R ratio = 1;
    for (int j = 0; j < RF_NJ; ++j) {
        R r = fabs(dq[j]) / RF_DQ_MAX[arm * RF_NJ + j];
        if (r > ratio) ratio = r;
    }
    for (int j = 0; j < RF_NJ; ++j) dq[j] /= ratio;
}

/* classical resolved-rate law: tool error → task-space action (posture pull fully on) */
void rf_base_action(const rf_state_t *s, float base[RF_NQ], R gate[RF_NA]) {
    for (int a = 0; a < RF_NA; ++a) {
        R p[3], r[9], rt[9], d[9], er[3];
        rf_tcp_pose(a, &s->q[a * RF_NJ], p, r);
        for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) rt[3 * i + k] = r[3 * k + i];
        mat_mul(s->goal_rot[a], rt, d);
        rf_rotvec(d, er);
        for (int k = 0; k < 3; ++k) {
            base[a * 7 + k] = (float)clampr(RF_RES_KP * (s->goal_pos[a][k] - p[k]) / RF_V_LIN, -1, 1);
            base[a * 7 + 3 + k] = (float)clampr(RF_RES_KR * er[k] / RF_W_ANG, -1, 1);
        }
        base[a * 7 + 6] = 0.0f;                         /* posture neutral: the policy owns it */
        R ep = sqrt((s->goal_pos[a][0] - p[0]) * (s->goal_pos[a][0] - p[0]) + (s->goal_pos[a][1] - p[1]) * (s->goal_pos[a][1] - p[1])
                    + (s->goal_pos[a][2] - p[2]) * (s->goal_pos[a][2] - p[2]));
        R eo = sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]);
        R g = ep / RF_GATE_POS > eo / RF_GATE_ROT ? ep / RF_GATE_POS : eo / RF_GATE_ROT;
        g = clampr(g, 0, 1);
        gate[a] = g * g;                                /* authority of the learned correction */
    }
}

void rf_apply_action(rf_state_t *s, const float act[RF_NQ]) {
    R dq[RF_NQ];
#if RF_ACTION_TASK
    float total[RF_NQ];
#if RF_RESIDUAL
    R gate[RF_NA];
    rf_base_action(s, total, gate);
    for (int j = 0; j < RF_NQ; ++j)
        total[j] = (float)clampr((R)total[j] + clampr(act[j], -1, 1) * (j % 7 == 6 ? 1.0 : RF_RES_SCALE * gate[j / 7]), -1, 1);
#else
    for (int j = 0; j < RF_NQ; ++j) total[j] = act[j];
#endif
    for (int a = 0; a < RF_NA; ++a) rf_task_to_joint(a, &s->q[a * RF_NJ], &s->q_des[a * RF_NJ], &total[a * 7], &dq[a * RF_NJ]);
#else
    for (int j = 0; j < RF_NQ; ++j) dq[j] = clampr(act[j], -1, 1) * RF_DQ_MAX[j];
#endif
    for (int j = 0; j < RF_NQ; ++j) {
        R qn = s->q_des[j] + dq[j];
        qn = clampr(qn, s->q[j] - RF_TRACK_WINDOW, s->q[j] + RF_TRACK_WINDOW);
        qn = clampr(qn, RF_Q_LO_CMD[j], RF_Q_HI_CMD[j]);
        s->q_des_prev[j] = s->q_des[j];
        s->q_des[j] = qn;
        s->prev_action[j] = (float)clampr(act[j], -1, 1);
    }
}

void rf_setpoint(const rf_state_t *s, int k, R q_cmd[RF_NQ], R v_cmd[RF_NQ], R tau_ff[RF_NQ]) {
    R ph = (R)(k + 1) / RF_CHUNKS;
    for (int j = 0; j < RF_NQ; ++j) {
        q_cmd[j] = s->q_des_prev[j] + (s->q_des[j] - s->q_des_prev[j]) * ph;
        v_cmd[j] = (s->q_des[j] - s->q_des_prev[j]) / RF_POLICY_DT;
    }
    for (int a = 0; a < RF_NA; ++a) {
        R t[RF_NJ];
        rf_bias(a, &s->q[a * RF_NJ], &s->dq[a * RF_NJ], s->grip[a], s->dgrip[a], t);
        for (int j = 0; j < RF_NJ; ++j) {
            int i = a * RF_NJ + j;
            /* damping beyond the drive's Kd range is closed on the host */
            tau_ff[i] = t[j] + RF_KD_HOST[i] * (v_cmd[i] - s->dq[i]);
        }
    }
}

/* ── Damiao MIT frames: p 16 bit, v 12, kp 12, kd 12, τ 12 ────────────────── */
static unsigned f2u(R x, R lo, R hi, int bits) {
    R span = hi - lo;
    x = clampr(x, lo, hi);
    return (unsigned)((x - lo) * (R)((1u << bits) - 1) / span + 0.5);
}
static R u2f(unsigned u, R lo, R hi, int bits) { return (R)u * (hi - lo) / (R)((1u << bits) - 1) + lo; }

static void mit_pack_lim(R p, R v, R kp, R kd, R t, R pmax, R vmax, R tmax, R kpmax, R kdmax, uint8_t o[8]) {
    unsigned pu = f2u(p, -pmax, pmax, 16), vu = f2u(v, -vmax, vmax, 12);
    unsigned kpu = f2u(kp, 0, kpmax, 12), kdu = f2u(kd, 0, kdmax, 12);
    unsigned tu = f2u(t, -tmax, tmax, 12);
    o[0] = (uint8_t)(pu >> 8); o[1] = (uint8_t)(pu & 0xFF);
    o[2] = (uint8_t)(vu >> 4); o[3] = (uint8_t)(((vu & 0xF) << 4) | (kpu >> 8));
    o[4] = (uint8_t)(kpu & 0xFF);
    o[5] = (uint8_t)(kdu >> 4); o[6] = (uint8_t)(((kdu & 0xF) << 4) | (tu >> 8));
    o[7] = (uint8_t)(tu & 0xFF);
}

void rf_mit_pack(int j, R p, R v, R kp, R kd, R t, uint8_t o[8]) {
    mit_pack_lim(p, v, kp, kd, t, RF_P_MAX[j], RF_V_MAX[j], RF_T_MAX[j], RF_KP_MAX[j], RF_KD_MAX[j], o);
}

/* Gripper: one motor drives both racks through a pinion of radius r, so a per-finger opening x is a motor
 * angle x / r.  The simulated gripper (stiffness / damping / force limit on the mean opening) maps to
 * kp = ½ k r², kd = ½ d r², τ_max = ½ F r on the motor (see rafidain.export.firmware). */
void rf_gripper_command(int arm, R opening, uint8_t out[8]) {
    R x = clampr(opening, 0, RF_GRIP_TRAVEL);
    R p = RF_GRIP_DIR[arm] * x / RF_GRIP_R + RF_GRIP_ZERO[arm];
    mit_pack_lim(p, 0, RF_GRIP_KP, RF_GRIP_KD, 0, RF_GRIP_P_MAX, RF_GRIP_V_MAX, RF_GRIP_T_MAX, RF_GRIP_KP_MAX,
                 RF_GRIP_KD_MAX, out);
}

void rf_mit_command(int j, R q_cmd, R v_cmd, R tau_ff, uint8_t o[8]) {
    R q_motor = RF_DIR[j] * q_cmd + RF_ZERO[j];
    rf_mit_pack(j, q_motor, RF_DIR[j] * v_cmd, RF_KP[j], RF_KD_DRIVE[j], RF_DIR[j] * tau_ff, o);
}

int rf_mit_unpack(int j, const uint8_t in[8], R *p, R *v, R *t, int *err, int *t_mos, int *t_rotor) {
    unsigned pu = ((unsigned)in[1] << 8) | in[2];
    unsigned vu = ((unsigned)in[3] << 4) | (in[4] >> 4);
    unsigned tu = (((unsigned)in[4] & 0xF) << 8) | in[5];
    R pm = u2f(pu, -RF_P_MAX[j], RF_P_MAX[j], 16), vm = u2f(vu, -RF_V_MAX[j], RF_V_MAX[j], 12);
    R tm = u2f(tu, -RF_T_MAX[j], RF_T_MAX[j], 12);
    *p = RF_DIR[j] * (pm - RF_ZERO[j]);      /* motor frame → joint frame */
    *v = RF_DIR[j] * vm;
    *t = RF_DIR[j] * tm;
    *err = in[0] >> 4;
    *t_mos = in[6];
    *t_rotor = in[7];
    return in[0] & 0xF;
}
