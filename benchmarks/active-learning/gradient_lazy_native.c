/* Research prototype, no fast-math: lazy full-pool D² sampling. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static double dot(const double *a, const double *b, size_t d) {
    double result = 0;
    for (size_t i = 0; i < d; ++i) result += a[i]*b[i];
    return result;
}
static double dist(const double *z, const double *r, size_t d, size_t c,
                   const double *diag, size_t i, size_t j) {
    double v = diag[i]+diag[j]-2*(dot(z+i*d,z+j*d,d)*dot(r+i*c,r+j*c,c));
    return isfinite(v) ? fmax(v,0.) : NAN;
}
static void rebuild(double *tree, size_t base) {
    for (size_t i = base-1; i; --i) tree[i] = tree[2*i]+tree[2*i+1];
}
static void update(double *tree, size_t leaf, double value) {
    tree[leaf] = value;
    for (size_t i = leaf/2; i; i /= 2) tree[i] = tree[2*i]+tree[2*i+1];
}
static size_t draw(const double *tree, size_t base, double u) {
    u = fmin(u*tree[1], nextafter(tree[1],0.));
    size_t i = 1;
    while (i < base) {
        i *= 2;
        if (u >= tree[i]) {u -= tree[i]; ++i;}
    }
    return i-base;
}

/* stats: entries, proposals, rejections, refreshes, uniforms consumed.
 * Uniform tape has a bounded length; invalid states return nonzero. */
int tp_lazy(const double *z, const double *r, size_t m, size_t d, size_t c,
            size_t n, size_t max_reject, const double *tape, size_t tape_len,
            int64_t *chosen, uint64_t *stats) {
    if (!m || !d || !c || !n || n > m || !max_reject ||
        m > 1000000 || d > 4096 || c > 4096) return 1;
    size_t base = 1, pos = 0;
    while (base < m) base *= 2;
    double *diag = malloc(m*sizeof(*diag)), *tree = calloc(2*base,sizeof(*tree));
    size_t *seen = calloc(m,sizeof(*seen));
    unsigned char *used = calloc(m,1);
    int status = 1;
    if (!diag || !tree || !seen || !used) goto done;
    for (size_t i=0; i<5; ++i) stats[i]=0;
    size_t first=0;
    for (size_t i=0; i<m; ++i) {
        diag[i]=dot(z+i*d,z+i*d,d)*dot(r+i*c,r+i*c,c);
        if (!isfinite(diag[i])) goto done;
        if (diag[i]>diag[first]) first=i;
    }
    chosen[0]=(int64_t)first; used[first]=1;
    if (n==1) {status=0;goto done;}
    for (size_t i=0; i<m; ++i) {
        double v=dist(z,r,d,c,diag,i,first);
        if (!isfinite(v)) goto done;
        tree[base+i]=i==first?0.:v;
        seen[i]=1;
    }
    stats[0]=m;
    rebuild(tree,base);
    for (size_t k=1;k<n;++k) {
        size_t rejected=0,j;
        for (;;) {
            if (!isfinite(tree[1]) || pos>=tape_len) goto done;
            if (tree[1]==0.) {
                size_t rank=(size_t)(tape[pos++]*(m-k));
                for (j=0;j<m;++j) if (!used[j] && rank--==0) break;
                if (j>=m) goto done;
                break;
            }
            if (rejected>=max_reject) {
                for (size_t i=0;i<m;++i) if (!used[i]) {
                    double w=tree[base+i];
                    for (size_t s=seen[i];s<k;++s) {
                        double v=dist(z,r,d,c,diag,i,(size_t)chosen[s]);
                        if (!isfinite(v)) goto done;
                        w=fmin(w,v);++stats[0];
                    }
                    tree[base+i]=w;seen[i]=k;
                }
                rebuild(tree,base);++stats[3];rejected=0;continue;
            }
            j=draw(tree,base,tape[pos++]);
            if (j>=m || used[j] || tree[base+j]<=0.) goto done;
            double upper=tree[base+j], w=upper;
            for (size_t s=seen[j];s<k;++s) {
                double v=dist(z,r,d,c,diag,j,(size_t)chosen[s]);
                if (!isfinite(v)) goto done;
                w=fmin(w,v);++stats[0];
            }
            if (seen[j]<k) {update(tree,base+j,w);seen[j]=k;}
            ++stats[1];
            if (w==upper) break;
            if (pos>=tape_len) goto done;
            if (tape[pos++]<w/upper) break;
            ++stats[2];++rejected;
        }
        chosen[k]=(int64_t)j;used[j]=1;update(tree,base+j,0.);
    }
    status=0;
done:
    stats[4]=pos;
    free(diag);free(tree);free(seen);free(used);
    return status;
}
