#include <math.h>
#include <stdint.h>
/* Verify every ordered pair, with the caller's row-major representation. */
#define CHECK(D) \
    for (int i = 0; i < n; i++) \
    for (int j = 0; j < n; j++) { \
        const double *a = u + i*D*D, *b = u + j*D*D, *c = u + tab[i*n+j]*D*D; \
        for (int x = 0; x < D; x++) \
        for (int y = 0; y < D; y++) { \
            double v = -c[x*D+y]; \
            for (int k = 0; k < D; k++) v += a[x*D+k]*b[k*D+y]; \
            if (!isfinite(v)) return INFINITY; \
            if (fabs(v) > worst) worst = fabs(v); \
        } \
    }

double check(int d, int n, const int64_t *tab, const double *u) {
    double worst = 0;
    if (d == 1) { CHECK(1) }
    else if (d == 2) { CHECK(2) }
    else if (d == 3) { CHECK(3) }
    else return INFINITY;
    return worst;
}
