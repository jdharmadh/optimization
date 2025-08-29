#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

// ----------------------------
// Helper Functions
// ----------------------------

int compute_energy(uint8_t *current, uint8_t *target, int w, int h) {
    int energy = 0;
    for (int i = 0; i < h*w*3; i++) {
        energy += abs((int)current[i] - (int)target[i]);
    }
    return energy;
}

void swap_pixels(uint8_t *current, int x1, int y1, int x2, int y2, int w) {
    for (int c = 0; c < 3; c++) {
        int idx1 = (y1*w + x1)*3 + c;
        int idx2 = (y2*w + x2)*3 + c;
        uint8_t tmp = current[idx1];
        current[idx1] = current[idx2];
        current[idx2] = tmp;
    }
}

void anneal(uint8_t *current, uint8_t *target, int w, int h, 
            double T_init, double T_final, long max_iter) {
    double T = T_init;
    for (long i = 0; i < max_iter; i++) {
        int x1 = rand() % w;
        int y1 = rand() % h;

        // Pick a random neighbor
        int neighbors[4][2];
        int ncount = 0;
        if (x1 > 0) { neighbors[ncount][0] = x1-1; neighbors[ncount][1] = y1; ncount++; }
        if (x1 < w-1) { neighbors[ncount][0] = x1+1; neighbors[ncount][1] = y1; ncount++; }
        if (y1 > 0) { neighbors[ncount][0] = x1; neighbors[ncount][1] = y1-1; ncount++; }
        if (y1 < h-1) { neighbors[ncount][0] = x1; neighbors[ncount][1] = y1+1; ncount++; }
        if (ncount == 0) continue;
        int idx = rand() % ncount;
        int x2 = neighbors[idx][0];
        int y2 = neighbors[idx][1];

        // Compute energy before swap
        int energy_before = 0;
        for (int c = 0; c < 3; c++) {
            int idx1 = (y1*w + x1)*3 + c;
            int idx2 = (y2*w + x2)*3 + c;
            energy_before += abs((int)current[idx1] - (int)target[idx1]);
            energy_before += abs((int)current[idx2] - (int)target[idx2]);
        }

        // Swap
        swap_pixels(current, x1, y1, x2, y2, w);

        // Compute energy after swap
        int energy_after = 0;
        for (int c = 0; c < 3; c++) {
            int idx1 = (y1*w + x1)*3 + c;
            int idx2 = (y2*w + x2)*3 + c;
            energy_after += abs((int)current[idx1] - (int)target[idx1]);
            energy_after += abs((int)current[idx2] - (int)target[idx2]);
        }

        int delta = energy_after - energy_before;

        // Accept or revert
        if (delta > 0 && ((double)rand()/RAND_MAX) >= exp(-delta/T)) {
            swap_pixels(current, x1, y1, x2, y2, w); // revert
        }

        // Linear cooling
        T = T_final + (T_init - T_final)*(1.0 - (double)i/max_iter);
    }
}

// ----------------------------
// Main
// ----------------------------
int main() {
    srand(time(NULL));

    int w, h, channels;
    uint8_t *target = stbi_load("target.png", &w, &h, &channels, 3);
    if (!target) { printf("Failed to load target.png\n"); return 1; }

    uint8_t *start = malloc(w*h*3);
    for (int i = 0; i < w*h*3; i++) start[i] = rand() % 256;
    stbi_write_png("start.png", w, h, 3, start, w*3);

    anneal(start, target, w, h, 200.0, 0.1, 40000000);

    stbi_write_png("output.png", w, h, 3, start, w*3);

    free(target);
    free(start);
    return 0;
}
