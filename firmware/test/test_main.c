/* Host-side parity harness: reads binary float64 test vectors produced by
 * rafidain.export.verify, runs the embedded runtime, writes the results.
 *   test_main <mode> <in.bin> <out.bin>      mode ∈ fk | bias | obs | policy | mit | loop
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rafidain.h"
#include "rafidain_weights.h"

static double *read_all(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    double *buf = malloc(sz);
    if (fread(buf, 1, sz, f) != (size_t)sz) { perror("read"); exit(2); }
    fclose(f);
    *n = sz / (long)sizeof(double);
    return buf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s mode in out\n", argv[0]); return 1; }
    long n;
    double *in = read_all(argv[2], &n);
    FILE *fo = fopen(argv[3], "wb");
    const char *mode = argv[1];
    if (!strcmp(mode, "fk")) {                      /* side, q[7] → p[3], R[9] */
        for (long i = 0; i + 8 <= n; i += 8) {
            double p[3], r[9];
            rf_tcp_pose((int)in[i], &in[i + 1], p, r);
            fwrite(p, sizeof p, 1, fo); fwrite(r, sizeof r, 1, fo);
        }
    } else if (!strcmp(mode, "bias")) {             /* side, q[7], dq[7], grip[2], dgrip[2] → tau[7] */
        for (long i = 0; i + 19 <= n; i += 19) {
            double t[7];
            rf_bias((int)in[i], &in[i + 1], &in[i + 8], &in[i + 15], &in[i + 17], t);
            fwrite(t, sizeof t, 1, fo);
        }
    } else if (!strcmp(mode, "obs")) {              /* q, dq, q_des, prev_a [14 each], goal_pos[6], goal_rot[18] → obs */
        const long rec = 14 * 4 + 6 + 18;
        for (long i = 0; i + rec <= n; i += rec) {
            rf_state_t s;
            memset(&s, 0, sizeof s);
            const double *x = &in[i];
            for (int j = 0; j < 14; ++j) {
                s.q[j] = x[j]; s.dq[j] = x[14 + j]; s.q_des[j] = x[28 + j]; s.prev_action[j] = (float)x[42 + j];
            }
            for (int a = 0; a < 2; ++a) for (int k = 0; k < 3; ++k) s.goal_pos[a][k] = x[56 + 3 * a + k];
            for (int a = 0; a < 2; ++a) for (int k = 0; k < 9; ++k) s.goal_rot[a][k] = x[62 + 9 * a + k];
            float obs[RF_OBS_DIM];
            double od[RF_OBS_DIM];
            rf_build_obs(&s, obs);
            for (int k = 0; k < RF_OBS_DIM; ++k) od[k] = obs[k];
            fwrite(od, sizeof od, 1, fo);
        }
    } else if (!strcmp(mode, "policy")) {           /* obs[RF_OBS_DIM] → action[14] */
        for (long i = 0; i + RF_OBS_DIM <= n; i += RF_OBS_DIM) {
            float obs[RF_OBS_DIM], act[14];
            double ad[14];
            for (int k = 0; k < RF_OBS_DIM; ++k) obs[k] = (float)in[i + k];
            rf_policy(obs, act);
            for (int k = 0; k < 14; ++k) ad[k] = act[k];
            fwrite(ad, sizeof ad, 1, fo);
        }
    } else if (!strcmp(mode, "mit")) {              /* joint, p, v, kp, kd, t → bytes[8], unpacked p, v, t */
        for (long i = 0; i + 6 <= n; i += 6) {
            uint8_t fr[8], fb[8];
            int j = (int)in[i];
            rf_mit_pack(j, in[i + 1], in[i + 2], in[i + 3], in[i + 4], in[i + 5], fr);
            /* feed the command back through the feedback decoder (same field layout for p, v, τ) */
            fb[0] = 0x13; fb[1] = fr[0]; fb[2] = fr[1]; fb[3] = fr[2];
            fb[4] = (uint8_t)((fr[3] & 0xF0) | (fr[6] & 0x0F)); fb[5] = fr[7]; fb[6] = 40; fb[7] = 45;
            double p, v, t; int err, tm, tr;
            int id = rf_mit_unpack(j, fb, &p, &v, &t, &err, &tm, &tr);
            double outv[12];
            for (int k = 0; k < 8; ++k) outv[k] = fr[k];
            outv[8] = p; outv[9] = v; outv[10] = t; outv[11] = id + 16 * err;
            fwrite(outv, sizeof outv, 1, fo);
        }
    } else if (!strcmp(mode, "act")) {   /* q[14], q_des[14], action[14], goal_pos[6], goal_rot[18] -> new q_des[14] */
        for (long i = 0; i + 66 <= n; i += 66) {
            rf_state_t s;
            memset(&s, 0, sizeof s);
            float act[14];
            for (int j = 0; j < 14; ++j) { s.q[j] = in[i + j]; s.q_des[j] = in[i + 14 + j]; act[j] = (float)in[i + 28 + j]; }
            for (int a = 0; a < 2; ++a) for (int k = 0; k < 3; ++k) s.goal_pos[a][k] = in[i + 42 + 3 * a + k];
            for (int a = 0; a < 2; ++a) for (int k = 0; k < 9; ++k) s.goal_rot[a][k] = in[i + 48 + 9 * a + k];
            rf_apply_action(&s, act);
            fwrite(s.q_des, sizeof(double), 14, fo);
        }
    } else if (!strcmp(mode, "grip")) {             /* arm, opening -> bytes[8] */
        for (long i = 0; i + 2 <= n; i += 2) {
            uint8_t fr[8];
            double o8[8];
            rf_gripper_command((int)in[i], in[i + 1], fr);
            for (int k = 0; k < 8; ++k) o8[k] = fr[k];
            fwrite(o8, sizeof o8, 1, fo);
        }
    } else if (!strcmp(mode, "loop")) {             /* timing of one full 50 Hz cycle on this machine */
        rf_state_t s;
        double q0[14] = {0};
        rf_init(&s, q0);
        float obs[RF_OBS_DIM], act[14];
        double qc[14], vc[14], tf[14], sink = 0;
        long iters = (long)in[0];
        for (long it = 0; it < iters; ++it) {
            rf_build_obs(&s, obs);
            rf_policy(obs, act);
            rf_apply_action(&s, act);
            for (int k = 0; k < 10; ++k) { rf_setpoint(&s, k, qc, vc, tf); sink += tf[0]; }
        }
        fwrite(&sink, sizeof sink, 1, fo);
    }
    fclose(fo);
    free(in);
    return 0;
}
