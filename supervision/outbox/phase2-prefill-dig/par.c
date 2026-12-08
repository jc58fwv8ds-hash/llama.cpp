#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
typedef struct { char *d; const char *s; size_t n; } job;
static void *run(void *p) { job *j = p; memcpy(j->d, j->s, j->n); return NULL; }
static void pcopy(char *d, const char *s, size_t n, int t) {
    pthread_t th[16]; job j[16]; size_t chunk = (n / t + 16383) & ~(size_t) 16383;
    for (int i = 0; i < t; i++) { size_t o = i * chunk; j[i] = (job) { d + o, s + o, o >= n ? 0 : (o + chunk > n ? n - o : chunk) }; pthread_create(&th[i], NULL, run, &j[i]); }
    for (int i = 0; i < t; i++) pthread_join(th[i], NULL);
}
int main(void) {
    size_t n = 264ull << 20;
    char *src = malloc(n); for (size_t i = 0; i < n; i++) src[i] = (char) i;
    int ts[] = {1, 2, 4, 6, 8};
    for (int rep = 0; rep < 3; rep++) for (int k = 0; k < 5; k++) {
        char *d = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        double t0 = now(); pcopy(d, src, n, ts[k]); double t1 = now(); pcopy(d, src + 1, n - 1, ts[k]); double t2 = now();
        printf("threads %d: fresh %.1f ms, touched %.1f ms (%d)\n", ts[k], t1 - t0, t2 - t1, d[n / 3]);
        munmap(d, n);
    }
    return 0;
}
