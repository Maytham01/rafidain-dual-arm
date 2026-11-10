/* Desktop stub of the PORT layer: lets control_loop.c compile and run without hardware. */
#include <stdint.h>
#include <time.h>
#include "rafidain.h"
int port_can_send(int bus, uint16_t id, const uint8_t data[8]) { (void)bus; (void)id; (void)data; return 0; }
int port_can_recv(int bus, uint16_t *id, uint8_t data[8]) { (void)bus; (void)id; (void)data; return 0; }
uint32_t port_micros(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint32_t)(t.tv_sec * 1000000ull + t.tv_nsec / 1000); }
int port_estop_pressed(void) { return 0; }
int port_get_goal(RF_REAL pos[RF_NA][3], RF_REAL rot[RF_NA][9]) { (void)pos; (void)rot; return 0; }
void port_get_grip(RF_REAL opening[RF_NA]) { opening[0] = opening[1] = 0.04; }
int rf_main_loop(void);
int main(void) { return rf_main_loop() == -2 ? 0 : 1; }   /* no motors on a desktop → "motor missing" is the expected result */
