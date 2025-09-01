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

        int energy_before = 0;
        for (int c = 0; c < 3; c++) {
            int idx1 = (y1*w + x1)*3 + c;
            int idx2 = (y2*w + x2)*3 + c;
            energy_before += abs((int)current[idx1] - (int)target[idx1]);
            energy_before += abs((int)current[idx2] - (int)target[idx2]);
        }

        swap_pixels(current, x1, y1, x2, y2, w);

        int energy_after = 0;
        for (int c = 0; c < 3; c++) {
            int idx1 = (y1*w + x1)*3 + c;
            int idx2 = (y2*w + x2)*3 + c;
            energy_after += abs((int)current[idx1] - (int)target[idx1]);
            energy_after += abs((int)current[idx2] - (int)target[idx2]);
        }

        int delta = energy_after - energy_before;
        if (delta > 0 && ((double)rand()/RAND_MAX) >= exp(-delta/T)) {
            swap_pixels(current, x1, y1, x2, y2, w); // revert
        }

        T = T_final + (T_init - T_final)*(1.0 - (double)i/max_iter);
    }
}

// ----------------------------
// Deterministic L1 Matching
// ----------------------------
typedef struct {
    uint8_t r,g,b;
    int idx;
} Pixel;

int cmp_pixel(const void *a, const void *b) {
    Pixel *pa = (Pixel*)a;
    Pixel *pb = (Pixel*)b;
    int sum_a = pa->r + pa->g + pa->b;
    int sum_b = pb->r + pb->g + pb->b;
    return sum_a - sum_b;
}

void l1_match(uint8_t *start, uint8_t *target, uint8_t *output, int w, int h) {
    int n = w*h;
    Pixel *start_pix = malloc(n*sizeof(Pixel));
    Pixel *target_pix = malloc(n*sizeof(Pixel));

    for(int i=0;i<n;i++){
        start_pix[i].r = start[i*3+0];
        start_pix[i].g = start[i*3+1];
        start_pix[i].b = start[i*3+2];
        start_pix[i].idx = i;

        target_pix[i].r = target[i*3+0];
        target_pix[i].g = target[i*3+1];
        target_pix[i].b = target[i*3+2];
        target_pix[i].idx = i;
    }

    qsort(start_pix, n, sizeof(Pixel), cmp_pixel);
    qsort(target_pix, n, sizeof(Pixel), cmp_pixel);

    for(int i=0;i<n;i++){
        int out_idx = target_pix[i].idx;
        output[out_idx*3+0] = start_pix[i].r;
        output[out_idx*3+1] = start_pix[i].g;
        output[out_idx*3+2] = start_pix[i].b;
    }

    free(start_pix);
    free(target_pix);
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

    // Simulated annealing with timing
    clock_t t1 = clock();
    anneal(start, target, w, h, 200.0, 0.1, 100000000);
    clock_t t2 = clock();
    stbi_write_png("output.png", w, h, 3, start, w*3);
    double anneal_time = (double)(t2 - t1)/CLOCKS_PER_SEC;
    printf("Simulated annealing took %.2f seconds.\n", anneal_time);

    // Deterministic L1 matching with timing
    uint8_t *deterministic = malloc(w*h*3);
    clock_t t3 = clock();
    l1_match(start, target, deterministic, w, h);
    clock_t t4 = clock();
    stbi_write_png("output_deterministic.png", w, h, 3, deterministic, w*3);
    double l1_time = (double)(t4 - t3)/CLOCKS_PER_SEC;
    printf("Deterministic L1 matching took %.2f seconds.\n", l1_time);

    free(target);
    free(start);
    free(deterministic);
    return 0;
}
