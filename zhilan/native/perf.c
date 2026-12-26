/* SPDX-License-Identifier: GPL-3.0-or-later
 * Local AC9 numeric helpers, Windows x64. Callers own all input/output buffers.
 * No Blender, Python or GPU pointers, no global scratch, no retained buffers.
 * A nonzero status asks the Python wrapper to use the original algorithm.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <string.h>

#define API __declspec(dllexport) int __cdecl
typedef int64_t i64;
typedef uint64_t u64;
#define MAX_ELEMS INT32_MAX
#define CHECK_N(x) ((x) >= 0 && (x) <= MAX_ELEMS)

API ac9_kernel_abi(void) { return 1; }

static double segment_d2(double x, double y, const double *a, const double *d, double ll) {
    double t = ((x-a[0])*d[0]+(y-a[1])*d[1])/ll;
    if (t < 0.) t=0.;
    if (t > 1.) t=1.;
    const double dx=(a[0]+t*d[0])-x, dy=(a[1]+t*d[1])-y;
    return dx*dx+dy*dy;
}

API ac9_inside(i64 n, const double *q, i64 m, const double *p, uint8_t *out) {
    if (!CHECK_N(n) || !CHECK_N(m) || m==0) return 1;
    memset(out,0,(size_t)n);
    for (i64 j=0; j<m; ++j) {
        const double *a=p+j*2, *b=(j+1==m ? p : a+2);
        double x=a[0], y=a[1], dx=b[0]-x, dy=b[1]-y;
        if (dy==0.) continue;
        for (i64 i=0; i<n; ++i) {
            double v=q[2*i+1];
            if ((y>v)!=(b[1]>v) && q[2*i] < x+(v-y)*dx/dy) out[i]^=1;
        }
    }
    return 0;
}

API ac9_distances(i64 n, const double *q, i64 m, const double *a, const double *b, double *out) {
    if (!CHECK_N(n) || !CHECK_N(m) || !m) return 1;
    for (i64 i=0;i<n;++i) out[i]=INFINITY;
    for (i64 j=0; j<m; ++j) {
        const double *start=a+2*j;
        double v[2]={b[2*j]-start[0],b[2*j+1]-start[1]};
        double ll=v[0]*v[0]+v[1]*v[1];
        if (ll<1.e-12) ll=1.e-12;
        for (i64 i=0; i<n; ++i) {
            double d=segment_d2(q[2*i],q[2*i+1],start,v,ll);
            if (!isfinite(d)) return 1;
            if (d<out[i]) out[i]=d;
        }
    }
    for (i64 i=0;i<n;++i) out[i]=sqrt(out[i]);
    return 0;
}

static i64 lower_bound(const i64 *keys, i64 length, i64 value) {
    i64 lo=0, hi=length;
    while (lo<hi) {
        i64 mid=lo+(hi-lo)/2;
        if (keys[mid]<value) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

/* AC9's pre-existing sorted segment grid. The three neighbouring y cells
 * form a contiguous interval for each x. Test their union only once. */
API ac9_grid(i64 n,const double *q,i64 m,const double *a,const double *d,const double *ll,
             i64 nk,const i64 *keys,const i64 *segs,double ox,double oy,i64 stride,double radius,double *out) {
    if (!CHECK_N(n) || !CHECK_N(m) || !CHECK_N(nk) || stride<4 || stride>INT32_MAX ||
        !isfinite(radius) || radius<=0.) return 1;
    for (i64 i=0; i<n; ++i) {
        const double x=q[2*i], y=q[2*i+1];
        double cx=floor((x-ox)/radius)+1., cy=floor((y-oy)/radius)+1.;
        if (!isfinite(cx) || !isfinite(cy) || cx>INT32_MAX) return 1;
        out[i]=radius;
        if (cx<0. || cy<0. || cy>(double)(stride-2)) continue;
        double best=INFINITY;
        for (i64 dx=-1; dx<=1; ++dx) {
            i64 target=((i64)cx+dx)*stride+(i64)cy;
            i64 start=lower_bound(keys,nk,target-1);
            for (i64 k=start;k<nk && keys[k]<=target+1;++k) {
                i64 j=segs[k];
                if (j<0 || j>=m) return 1;
                double ds=segment_d2(x,y,a+2*j,d+2*j,ll[j]);
                if (!isfinite(ds)) return 1;
                if (ds<best) best=ds;
            }
        }
        double nearest=sqrt(best);
        if (nearest<radius) out[i]=nearest;
    }
    return 0;
}

/* Grid with explicit coordinates. Negative pattern positions, repeated
 * points and bucket collisions never change the order of candidates. */
typedef struct { i64 x,y,next; } Entry;
typedef struct { i64 *heads; Entry *nodes; u64 mask; } Grid;

static int make_grid(Grid *g,i64 n) {
    if (n<=0 || n>16000000) return 0;
    size_t slots=16;
    while (slots < (size_t)n*2) slots*=2;
    g->heads=malloc(slots*sizeof(i64));
    g->nodes=malloc((size_t)n*sizeof(Entry));
    if (!g->heads || !g->nodes) { free(g->heads); free(g->nodes); return 0; }
    memset(g->heads,0xff,slots*sizeof(i64));
    g->mask=slots-1;
    return 1;
}

static void free_grid(Grid *g) { free(g->nodes); free(g->heads); }
static u64 bucket(Grid *g,i64 x,i64 y) {
    u64 h=((u64)x*UINT64_C(0x9e3779b185ebca87))^((u64)y*UINT64_C(0xc2b2ae3d27d4eb4f));
    return (h^(h>>29)) & g->mask;
}

static int cell(const double *p,double size,i64 *x,i64 *y) {
    double a=floor(p[0]/size), b=floor(p[1]/size);
    if (!(fabs(a)<1.e15 && fabs(b)<1.e15)) return 0;
    *x=(i64)a; *y=(i64)b;
    return 1;
}

static void insert_node(Grid *g,i64 i,i64 cx,i64 cy) {
    u64 b=bucket(g,cx,cy);
    Entry *e=&g->nodes[i];
    e->x=cx; e->y=cy; e->next=g->heads[b];
    g->heads[b]=i;
}

/* Greedy placement retains AC9's strict comparison and traversal order. */
API ac9_lay(i64 n,const double *cand,i64 nf,const double *fixed,double gap,double gf,uint8_t *keep) {
    if (!CHECK_N(n) || !CHECK_N(nf) || !(gap>0.) || !isfinite(gap) || !isfinite(gf)) return 1;
    Grid g;
    if (!make_grid(&g,n+nf)) return 1;
    for (i64 i=0;i<n+nf;++i) {
        const double *p=i<nf?fixed+i*2:cand+(i-nf)*2;
        i64 x,y;
        if (!cell(p,gap,&x,&y)) {free_grid(&g);return 1;}
        if (i<nf) {insert_node(&g,i,x,y);continue;}
        int ok=1;
        for (i64 a=x-1;a<=x+1 && ok;++a) {
            for (i64 b=y-1;b<=y+1 && ok;++b) {
                for (i64 j=g.heads[bucket(&g,a,b)];j>=0;j=g.nodes[j].next) {
                    if (g.nodes[j].x!=a || g.nodes[j].y!=b) continue;
                    const double *q=j<nf?fixed+j*2:cand+(j-nf)*2;
                    double dx=q[0]-p[0], dy=q[1]-p[1];
                    if (dx*dx+dy*dy<(j<nf?gf*gf:gap*gap)) {ok=0;break;}
                }
            }
        }
        keep[i-nf]=(uint8_t)ok;
        if (ok) insert_node(&g,i,x,y);
    }
    free_grid(&g);
    return 0;
}

/* dx,dy,point,other is the stable order in pattern_build._pairs.
 * Adding in that exact order matters to the relaxation iterations. */
API ac9_pairs(i64 n,const double *p,double r,i64 cap,i64 *ii,i64 *jj,i64 *length) {
    if (!CHECK_N(n) || !CHECK_N(cap) || !(r>0.) || !isfinite(r)) return 1;
    Grid g;
    if (!make_grid(&g,n)) return 1;
    for (i64 i=n-1;i>=0;--i) {
        i64 x,y;
        if (!cell(p+2*i,r,&x,&y)) {free_grid(&g);return 1;}
        insert_node(&g,i,x,y);
    }
    i64 count=0;
    for (i64 dx=-1;dx<=1;++dx) {
        for (i64 dy=-1;dy<=1;++dy) {
            for (i64 i=0;i<n;++i) {
                i64 x=g.nodes[i].x+dx, y=g.nodes[i].y+dy;
                for (i64 j=g.heads[bucket(&g,x,y)];j>=0;j=g.nodes[j].next) {
                    if (i>=j || g.nodes[j].x!=x || g.nodes[j].y!=y) continue;
                    double a=p[2*i]-p[2*j], b=p[2*i+1]-p[2*j+1];
                    if (a*a+b*b<r*r) {
                        if (count<cap) {ii[count]=i;jj[count]=j;}
                        ++count;
                    }
                }
            }
        }
    }
    free_grid(&g);
    *length=count;
    return 0;
}

API ac9_accumulate(i64 n,i64 m,const i64 *ii,const i64 *jj,const double *u,double *out) {
    if (!CHECK_N(n) || !CHECK_N(m)) return 1;
    memset(out,0,sizeof(double)*2*(size_t)n);
    for (i64 k=0;k<m;++k) {
        i64 i=ii[k];
        if (i<0 || i>=n) return 1;
        out[2*i]+=u[2*k];out[2*i+1]+=u[2*k+1];
    }
    for (i64 k=0;k<m;++k) {
        i64 j=jj[k];
        if (j<0 || j>=n) return 1;
        out[2*j]-=u[2*k];out[2*j+1]-=u[2*k+1];
    }
    return 0;
}

/* Unit directions and normalized distances. Keep the nonlinear power
 * evaluation in NumPy so that tiny last-bit differences never compound. */
API ac9_directions(i64 n,const double *p,i64 m,const i64 *ii,const i64 *jj,
                   double h,double *unit,double *ratio) {
    if (!CHECK_N(n) || !CHECK_N(m) || !(h>0.) || !isfinite(h)) return 1;
    for (i64 k=0;k<m;++k) {
        const i64 i=ii[k], j=jj[k];
        if (i<0 || i>=n || j<0 || j>=n) return 1;
        const double dx=p[2*i]-p[2*j], dy=p[2*i+1]-p[2*j+1];
        double d=sqrt(dx*dx+dy*dy);
        if (!isfinite(d)) return 1;
        if (d<1.e-9) d=1.e-9;
        ratio[k]=d/h;
        unit[2*k]=dx/d;
        unit[2*k+1]=dy/d;
    }
    return 0;
}

/* Same two reductions as np.add.at (all i first, all j next).
 * Output has room for all n points. The caller returns just [fixed:n]. */
API ac9_project(i64 n,const double *p,i64 fixed,i64 m,const i64 *ii,const i64 *jj,
                double h,double dt,double *unit,const double *force,double *out) {
    if (!CHECK_N(n) || !CHECK_N(m) || fixed<0 || fixed>n || !(h>0.) ||
        !isfinite(h) || !isfinite(dt)) return 1;
    for (i64 k=0;k<m;++k) {
        unit[2*k]*=force[k];
        unit[2*k+1]*=force[k];
    }
    if (ac9_accumulate(n,m,ii,jj,unit,out)) return 1;
    const double scale=dt*h, maxstep=.25*h;
    for (i64 k=fixed;k<n;++k) {
        const double dx=scale*out[2*k], dy=scale*out[2*k+1];
        const double sn=sqrt(dx*dx+dy*dy);
        if (!isfinite(sn)) return 1;
        const double clamp=(sn<maxstep?sn:maxstep)/(sn>1.e-12?sn:1.e-12);
        out[2*k]=p[2*k]+dx*clamp;
        out[2*k+1]=p[2*k+1]+dy*clamp;
    }
    return 0;
}

/* Nearest vertex in 2D, with NumPy argmin's first-index tie break.
 * Do not materialize a (samples x vertices x 2) temporary. */
API ac9_nearest(i64 n,const double *q,i64 m,const double *v,i64 *out) {
    if (!CHECK_N(n) || !CHECK_N(m) || !m) return 1;
    for (i64 j=0;j<2*m;++j) if (!isfinite(v[j])) return 1;
    for (i64 i=0;i<n;++i) {
        double best=HUGE_VAL;
        i64 winner=-1;
        for (i64 j=0;j<m;++j) {
            const double x=q[2*i]-v[2*j], y=q[2*i+1]-v[2*j+1];
            const double d=x*x+y*y;
            if (d<best) {best=d;winner=j;}
        }
        if (winner<0) return 1;
        out[i]=winner;
    }
    return 0;
}

/* Directed authored segments only. The saved correspondence, validation
 * against the surface, and all interpolation stay with LayoutMap.
 * Fall back at ambiguous projections and tolerance boundaries. */
API ac9_map_outline(i64 n,const double *q,i64 m,const double *table,double perimeter,
                    double tolerance,double *out) {
    if (!CHECK_N(n) || !CHECK_N(m) || !m || !(perimeter>0.) || !isfinite(perimeter) ||
        !isfinite(tolerance) || tolerance<0.) return 1;
    for (i64 k=0;k<m;++k) {
        const double *s=table+10*k;
        for (int c=0;c<10;++c) if (!isfinite(s[c])) return 1;
        if (!(s[4]>0.) || !(s[7]>1.e-9)) return 1;
    }
    for (i64 i=0;i<n;++i) {
        const double x=q[2*i], y=q[2*i+1];
        double best=HUGE_VAL, value=0.;
        int ambiguous=0;
        for (i64 k=0;k<m;++k) {
            const double *s=table+10*k;
            double t=((x-s[0])*s[2]+(y-s[1])*s[3])/s[4];
            if (t<0.) t=0.;
            if (t>1.) t=1.;
            const double dx=x-(s[0]+t*s[2]), dy=y-(s[1]+t*s[3]);
            const double d=sqrt(dx*dx+dy*dy);
            const double ref=s[8]+((s[6]+t*s[5])/s[7])*s[9];
            if (d<best-1.e-10) ambiguous=0;
            else if (fabs(d-best)<=1.e-10) {
                const double diff=fabs(value-ref);
                if (diff>1.e-9 && fabs(diff-perimeter)>1.e-9) ambiguous=1;
            }
            if (d<best) {best=d;value=ref;}
        }
        if (!isfinite(best) || !isfinite(value) || ambiguous || fabs(best-tolerance)<=1.e-10) return 1;
        out[2*i]=value;
        out[2*i+1]=best;
    }
    return 0;
}

/* Gather only validated triangles for the stretch map. A degenerate face
 * rejects this fast path, so the original missing-material rules still run. */
API ac9_validated_corners(i64 n,const double *f,const double *w,i64 m,const i64 *t,double *out) {
    if (!CHECK_N(n) || !CHECK_N(m)) return 1;
    for (i64 k=0;k<m;++k) {
        i64 i=t[3*k],j=t[3*k+1],l=t[3*k+2];
        if (i<0 || i>=n || j<0 || j>=n || l<0 || l>=n) return 1;
        const double ux=f[2*j]-f[2*i], uy=f[2*j+1]-f[2*i+1];
        const double vx=f[2*l]-f[2*i], vy=f[2*l+1]-f[2*i+1];
        if (!(fabs(ux*vy-uy*vx)>1.e-9)) return 1;
        memcpy(out+9*k,w+3*i,3*sizeof(double));
        memcpy(out+9*k+3,w+3*j,3*sizeof(double));
        memcpy(out+9*k+6,w+3*l,3*sizeof(double));
    }
    return 0;
}

static double sat(double t) {return t<=0. ? 0. : (t>=1. ? 1. : t);}

/* Compact visible faces and repeat their colors in one pass. Each call
 * reserves at most m triangles in fresh output arrays owned by the caller. */
API ac9_colors(i64 m,const double *xyz,const double *a,const double *b,const double *s,
               double *pos,float *col,i64 *written) {
    if (!CHECK_N(m) || !(s[0]<s[1] && s[1]<s[2] && s[3]>s[4])) return 1;
    i64 count=0;
    for (i64 k=0;k<m;++k) {
        if (!isfinite(a[k]) || !isfinite(b[k])) return 1;
        float c[4];
        if (a[k]>s[0]) {
            const double low=sat((a[k]-s[0])/(s[1]-s[0])), high=sat((a[k]-s[1])/(s[2]-s[1]));
            for (int j=0;j<3;++j) c[j]=(float)(s[5+j]*(1.-high)+s[8+j]*high);
            c[3]=(float)(.25+.3*low+.15*high);
        } else if (b[k]<s[3]) {
            for (int j=0;j<3;++j) c[j]=(float)s[11+j];
            c[3]=(float)(.25+.4*sat((s[3]-b[k])/(s[3]-s[4])));
        } else continue;
        memcpy(pos+9*count,xyz+9*k,9*sizeof(double));
        for (int v=0;v<3;++v) memcpy(col+12*count+4*v,c,sizeof(c));
        ++count;
    }
    *written=count;
    return 0;
}

API ac9_stretches(i64 n,const double *f,const double *w,i64 m,const i64 *t,double *hi,double *lo) {
    if (!CHECK_N(n) || !CHECK_N(m)) return 1;
    for (i64 k=0;k<m;++k) {
        i64 i=t[3*k],j=t[3*k+1],l=t[3*k+2];
        if (i<0 || i>=n || j<0 || j>=n || l<0 || l>=n) return 1;
        const double ux=f[2*j]-f[2*i], uy=f[2*j+1]-f[2*i+1];
        const double vx=f[2*l]-f[2*i], vy=f[2*l+1]-f[2*i+1];
        const double det=ux*vy-uy*vx;
        if (!(fabs(det)>1.e-9)) {hi[k]=lo[k]=1.;continue;}
        double p=0.,q=0.,r=0.;
        for (i64 d=0;d<3;++d) {
            double U=w[3*j+d]-w[3*i+d],V=w[3*l+d]-w[3*i+d];
            double a=(U*vy-V*uy)/det,b=(V*ux-U*vx)/det;
            p+=a*a;q+=a*b;r+=b*b;
        }
        double mid=(p+r)*.5,delta=(p-r)*.5;
        delta=sqrt(delta*delta+q*q);
        if (!isfinite(mid) || !isfinite(delta)) return 1;
        hi[k]=sqrt(mid+delta);
        lo[k]=sqrt(mid>delta ? mid-delta : 0.);
    }
    return 0;
}


/* Closest two-sided hit on a moving triangle mesh. For a single ray per
 * preview frame, shear the vertices into ray space once instead of building
 * a fresh BVH. Shared edges use the same projected coordinates. */
API ac9_pick(i64 n, const float *xyz, i64 m, const int32_t *tri,
             const uint8_t *visible, const double *ray, double *xy, double *result) {
    if (!CHECK_N(n) || !CHECK_N(m) || !ray || !result || (n && (!xyz || !xy)) || (m && !tri)) return 1;
    for (int i = 0; i < 6; ++i) if (!isfinite(ray[i])) return 1;
    const double *d = ray + 3;
    int z = fabs(d[1]) > fabs(d[0]) ? 1 : 0;
    if (fabs(d[2]) > fabs(d[z])) z = 2;
    if (d[z] == 0.) return 1;
    const int x = (z + 1) % 3, y = (z + 2) % 3;
    const double sx = d[x] / d[z], sy = d[y] / d[z];
    for (i64 i = 0; i < n; ++i) {
        const float *v = xyz + 3*i;
        const double k = v[z] - ray[z];
        xy[2*i]   = (v[x] - ray[x]) - sx*k;
        xy[2*i+1] = (v[y] - ray[y]) - sy*k;
    }
    double best = -1.;
    i64 face = -1;
    for (i64 i = 0; i < m; ++i) {
        if (visible && !visible[i]) continue;
        const i64 ia = tri[3*i], ib = tri[3*i+1], ic = tri[3*i+2];
        if (ia < 0 || ia >= n || ib < 0 || ib >= n || ic < 0 || ic >= n) return 1;
        const double *a = xy + 2*ia, *b = xy + 2*ib, *c = xy + 2*ic;
        if ((a[0] < 0. && b[0] < 0. && c[0] < 0.) ||
            (a[0] > 0. && b[0] > 0. && c[0] > 0.)) continue;
        const double u = b[0]*c[1] - b[1]*c[0], v = c[0]*a[1] - c[1]*a[0], w = a[0]*b[1] - a[1]*b[0];
        if ((u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.)) continue;
        const double sum = u + v + w;
        if (sum == 0.) continue;
        const double hit = (u*(xyz[3*ia+z]-ray[z]) + v*(xyz[3*ib+z]-ray[z]) +
                            w*(xyz[3*ic+z]-ray[z])) / (sum*d[z]);
        if (hit >= 0. && isfinite(hit) && (face < 0 || hit < best)) {
            best = hit;
            face = i;
        }
    }
    result[0] = (double)face;
    result[1] = best;
    return 0;
}
