/* CPU array kernels. Row-major float32 XYZ, int32 topology, uint8 masks.
 * Caller owns all storage, including scratch. No retained Python buffers. */
#ifndef NEDO_FRAME_H
#define NEDO_FRAME_H
static float nf_sq3(const float *x) {return x[0]*x[0]+x[1]*x[1]+x[2]*x[2];}
static float nf_dist2(const float *x,const float *y){
    float d[3]; for(int k=0;k<3;k++) d[k]=x[k]-y[k]; return nf_sq3(d);
}
NEDO_EXPORT float nf_peak(int n,const float *x,const float *y){
    float peak=0;
    for(int i=0;i<n;i++,x+=3){
        float d=y?nf_dist2(x,y+3*i):nf_sq3(x);
        peak=fmaxf(peak,d);
    }
    return sqrtf(peak);
}
NEDO_EXPORT float nf_edges(int n,const int *e,const float *x,const float *inv){
    float peak=0;
    for(int i=0;i<n;i++,e+=2) peak=fmaxf(peak,nf_dist2(x+3*e[0],x+3*e[1])*inv[i]);
    return sqrtf(peak);
}
NEDO_EXPORT void nf_predict(int n,const float *x,const float *v,const float *prev,
    float dt,float damping,float gravity,const float *dir,int mode,float *inertia,float *target,
    int count,const int *indices,const float *pins){
    float h=dt*expf(-fmaxf(0,damping)*dt),g=gravity*dt*dt;
    for(int i=0;i<3*n;i++){
        inertia[i]=x[i]+h*v[i];
        target[i]=inertia[i]+(mode==1?g*dir[i%3]:0);
        if(mode==2 && i%3==1 && prev) target[i]-=fminf(g,fmaxf(0,(prev[i]-v[i])*dt));
    }
    if(pins) for(int i=0;i<count;i++) for(int k=0;k<3;k++)
        target[3*indices[i]+k]=inertia[3*indices[i]+k]=pins[3*i+k];
}
NEDO_EXPORT void nf_spring(int n,const float *x,const float *grab,float *grad){
    for(int i=0;i<n;i++,x+=3,grab+=4,grad+=3) if(grab[3]>0){
        float d=sqrtf(nf_dist2(x,grab));
        float s=grab[3]*(.08f*tanhf(d/.08f)/fmaxf(d,1e-8f));
        for(int k=0;k<3;k++) grad[k]+=s*(x[k]-grab[k]);
    }
}
NEDO_EXPORT void nf_propose(int n,const float *x,const float *u,const float *g,const float *old,
    const float *mass,float invdt2,float *out,int count,const int *indices,const float *pins){
    for(int i=0;i<n;i++,x+=3,u+=3,g+=3,old+=3){
        float mag=sqrtf(nf_sq3(g))+.5f*sqrtf(nf_sq3(old));
        float cap=fminf(.08f,20*mag/fmaxf(1e-8f,mass[i]*invdt2));
        float len=sqrtf(nf_sq3(u)),scale=len>cap?cap/fmaxf(len,1e-8f):1;
        for(int k=0;k<3;k++) out[3*i+k]=x[k]+scale*u[k];
    }
    if(pins) for(int i=0;i<count;i++) for(int k=0;k<3;k++) out[3*indices[i]+k]=pins[3*i+k];
}
NEDO_EXPORT void nf_delta(int n,const int *rows,const float *x,const float *base,float scale,float *out){
    for(int i=0;i<n;i++){
        int p=3*(rows?rows[i]:i);
        for(int k=p;k<p+3;k++) out[k]=(x[k]-base[k])*scale;
    }
}
NEDO_EXPORT void nf_lerp(int n,const float *a,const float *b,float t,float *out){
    for(int i=0;i<3*n;i++) out[i]=a[i]+t*(b[i]-a[i]);
}
NEDO_EXPORT void nf_velocity(int n,const float *x,const float *old,const float *v,
    const unsigned char *pin,int self,float dt,float *out){
    float inv=1/dt;
    for(int i=0;i<n;i++,x+=3,old+=3,v+=3,out+=3){
        float d[3];for(int k=0;k<3;k++) d[k]=(x[k]-old[k])*inv;
        float len=sqrtf(nf_sq3(d)),cap=15;
        if(self && !pin[i]) cap=fminf(cap,sqrtf(nf_sq3(v))+fmaxf(.65f,60*dt));
        float scale=len>cap?cap/len:1;
        for(int k=0;k<3;k++){
            float val=d[k]*scale;
            uint32_t bits; memcpy(&bits,&val,4);
            out[k]=(bits&0x7f800000u)==0x7f800000u?0:val;
        }
    }
}
NEDO_EXPORT void nf_diag(int n,int nt,const int *tet,const float *dm,const float *vol,
    const float *mass,float dt,float elastic,double *sum,float *out){
    memset(sum,0,n*sizeof(double));
    for(int i=0;i<nt;i++,tet+=4,dm+=9){
        float b[3]; for(int k=0;k<3;k++) b[k]=dm[k]+dm[k+3]+dm[k+6];
        sum[tet[0]]+=vol[i]*nf_sq3(b);
        for(int j=0;j<3;j++) sum[tet[j+1]]+=vol[i]*nf_sq3(dm+3*j);
    }
    for(int i=0;i<n;i++) out[i]=mass[i]/(dt*dt)+elastic*(float)sum[i];
}
NEDO_EXPORT void nf_descent(int n,float *x,const float *grad,const float *diag,const float *grab,
    const unsigned char *pin,const float *mass,int body,float stiffness){
    for(int i=0;i<n;i++) if(!pin[i]){
        float a=diag[i]+(grab?grab[4*i+3]:0);
        if(body) a+=2*fmaxf(mass[i]*30000,stiffness);
        float s=.9f/fmaxf(a,1e-8f);
        for(int k=3*i;k<3*i+3;k++) x[k]-=fminf(.08f,fmaxf(-.08f,grad[k]*s));
    }
}
/* Local coordinates from Y-up world positions or elastic offsets. */
NEDO_EXPORT int nf_skin(int n,int nv,int nodes,const float *x,const float *pose,const int *ids,
    const float *weights,const int *rows,const float *ref,const float *mask,const float *inv,float *out){
    for(int i=0;i<n;i++){
        int r=rows?rows[i]:i;
        if((unsigned)r>=(unsigned)nv) return 0;
        float a[3]={0};
        for(int j=0;j<(ids?4:1);j++){
            int p=ids?ids[4*i+j]:i;
            if((unsigned)p>=(unsigned)nodes) return 0;
            float w=ids?weights[4*i+j]:1;
            for(int k=0;k<3;k++) a[k]+=w*(x[3*p+k]-(pose?pose[3*p+k]:0));
        }
        float t=mask?mask[r]:1;
        for(int k=0;k<3;k++){
            const float *m=inv+k*4;
            float v=m[0]*a[0]-m[1]*a[2]+m[2]*a[1];
            float b=ref?ref[r*3+k]:0;
            out[r*3+k]=pose?b+t*v:t*(v+m[3])+(1-t)*b;
        }
    }
    return 1;
}
/* Fused single-pass skin + offset + velocity writer (eliminates 2 extra passes & temp allocations). */
NEDO_EXPORT int nf_skin_outputs(int n,int nv,int nodes,const float *x,const float *pose,const int *ids,
    const float *weights,const int *rows,const float *ref,const float *mask,const float *inv,
    const float *off_ref,const float *prev_local,float fps,
    float *out_local,float *out_off,float *out_vel){
    for(int i=0;i<n;i++){
        int r=rows?rows[i]:i;
        if((unsigned)r>=(unsigned)nv) return 0;
        float a[3]={0};
        for(int j=0;j<(ids?4:1);j++){
            int p=ids?ids[4*i+j]:i;
            if((unsigned)p>=(unsigned)nodes) return 0;
            float w=ids?weights[4*i+j]:1;
            for(int k=0;k<3;k++) a[k]+=w*(x[3*p+k]-(pose?pose[3*p+k]:0));
        }
        float t=mask?mask[r]:1;
        int r3=r*3;
        for(int k=0;k<3;k++){
            const float *m=inv+k*4;
            float v=m[0]*a[0]-m[1]*a[2]+m[2]*a[1];
            float b=ref?ref[r3+k]:0;
            float lv=pose?b+t*v:t*(v+m[3])+(1-t)*b;
            out_local[r3+k]=lv;
            if(out_off) out_off[r3+k]=lv-off_ref[r3+k];
            if(out_vel) out_vel[r3+k]=(lv-prev_local[r3+k])*fps;
        }
    }
    return 1;
}
/* Jacobi contact projection. Choose the largest correction per node,
 * preserving the last sample in a tie, including multiple colliders. */
NEDO_EXPORT void nf_project(int n,int count,int stride,const int *ids,const float *weights,
    const float *bias,const unsigned char *pin,float *x,const int *rows,const float *old,
    const float *points,const float *disp,const float *normal,float radius,float gain,float friction,float *best){
    for(int pass=0;pass<2;pass++){
        memset(best,0,4*n*sizeof(float));
        for(int i=0;i<count;i++){
            int r=rows[i],p=i*3;
            const float *b=bias+4*r,*norm=normal+p;
            float a[3]={b[0],b[1],b[2]},rel[3],gap=0,dot=0;
            for(int j=r*stride;j<(r+1)*stride;j++)
                for(int k=0;k<3;k++) a[k]+=weights[j]*x[3*ids[j]+k];
            for(int k=0;k<3;k++){
                gap+=(a[k]-points[p+k])*norm[k];
                rel[k]=a[k]-old[p+k]-disp[p+k];
                dot+=rel[k]*norm[k];
            }
            if(gap>=radius) continue;
            float depth=fminf(radius-gap,.025f);
            for(int k=0;k<3;k++) rel[k]-=norm[k]*dot;
            float drag=fminf(1,friction*depth/fmaxf(1e-8f,sqrtf(nf_sq3(rel))));
            for(int k=0;k<3;k++) a[k]=(norm[k]*depth-rel[k]*drag)*(gain*b[3]);
            for(int j=r*stride;j<(r+1)*stride;j++) if(!pin[ids[j]]){
                float *dst=best+4*ids[j],d[3];
                for(int k=0;k<3;k++) d[k]=weights[j]*a[k];
                float size=nf_sq3(d);
                if(size>0 && size>=dst[3]){ memcpy(dst,d,3*sizeof(float));dst[3]=size; }
            }
        }
        for(int i=0;i<n;i++) for(int k=0;k<3;k++) x[i*3+k]+=best[4*i+k];
    }
}
/* CPU collider queries use the same flat tree builder as the GPU upload.
 * Depth is bounded by 28 in nedo_bvh_build_rec. */
NEDO_EXPORT int nf_query(int n,const float *x,int nv,const float *v,const float *motion,
    int nt,const int *tri,float radius,int stride,int col,float *points,float *normals,float *disp){
    NedoFlatBVH tree={0};
    for(int i=0;i<3*nt;i++) if((unsigned)tri[i]>=(unsigned)nv) return 0;
    if(nt && !nedo_bvh_build(v,nv,tri,nt,&tree)) return 0;
    int i;
    #ifdef _OPENMP
    #pragma omp parallel for if(n>100000 && nt>64) schedule(static)
    #endif
    for(i=0;i<n;i++){
        const float *p=x+i*3;
        int offset=(stride*i+col)*3;
        float *out=points+offset,*norm=normals+offset;
        double limit=(double)radius*radius;
        out[0]=p[0];out[1]=p[1]-1e6f;out[2]=p[2];
        norm[0]=norm[2]=0;norm[1]=1;
        /* The vast majority of visible probes lie beyond the root bounds. */
        if(!nt || p[0]<tree.node_lo[0]-radius || p[0]>tree.node_hi[0]+radius ||
                  p[1]<tree.node_lo[1]-radius || p[1]>tree.node_hi[1]+radius ||
                  p[2]<tree.node_lo[2]-radius || p[2]>tree.node_hi[2]+radius) continue;
        /* At a shared edge/corner several faces can have the same nearest
         * point. Classify the side using their normals together. A single
         * face can report penetration while the sample is still outside. */
        float side=0;
        int stack[32]={0},top=nt?1:0;
        while(top){
            int node=stack[--top];
            double d=0;
            for(int k=0;k<3;k++){
                double t=fmax(0,fmax((double)tree.node_lo[4*node+k]-p[k],(double)p[k]-tree.node_hi[4*node+k]));
                d+=t*t;
            }
            if(d>limit+1e-15) continue;
            int l=tree.node_lr[2*node],r=tree.node_lr[2*node+1];
            if(l>=0){stack[top++]=r; stack[top++]=l;continue;}
            for(int j=~l;j<r;j++){
                const int *idx=tri+3*tree.tri_order[j];
                const float *a=v+idx[0]*3,*b=v+idx[1]*3,*c=v+idx[2]*3;
                /* Compare distances in double precision: at a box corner the
                 * wrong face can win a float tie several cm from contact. */
                RBVec ab=rb_vec((double)b[0]-a[0],(double)b[1]-a[1],(double)b[2]-a[2]);
                RBVec ac=rb_vec((double)c[0]-a[0],(double)c[1]-a[1],(double)c[2]-a[2]);
                RBVec ap=rb_vec((double)p[0]-a[0],(double)p[1]-a[1],(double)p[2]-a[2]);
                RBVec fn=rb_cross(ab,ac);
                double area=rb_dot(fn,fn);
                if(area<1e-30) continue;
                double u=rb_dot(rb_cross(ap,ac),fn)/area,vv=rb_dot(rb_cross(ab,ap),fn)/area;
                RBVec residual=rb_scale(fn,rb_dot(fn,ap)/area);
                if(u<0 || vv<0 || u+vv>1){
                    RBVec edges[3]={ab,rb_sub(ac,ab),ac},rel[3]={ap,rb_sub(ap,ab),ap};
                    double best=1e100;
                    for(int e=0;e<3;e++){
                        double t=rb_dot(rel[e],edges[e])/rb_dot(edges[e],edges[e]);
                        RBVec r0=rb_sub(rel[e],rb_scale(edges[e],fmin(1,fmax(0,t))));
                        double len=rb_dot(r0,r0);
                        if(len<best){best=len;residual=r0;}
                    }
                }
                double distance=rb_dot(residual,residual);
                if(distance>limit+1e-15) continue;
                float q[3]={(float)(p[0]-residual.x),(float)(p[1]-residual.y),(float)(p[2]-residual.z)};
                float signed_dist=(float)(rb_dot(fn,residual)/sqrt(area));
                if(nf_dist2(out,q)<=1e-14f && fabs(distance-limit)<1e-15) side+=signed_dist;
                else if(distance<limit) side=signed_dist;
                else continue;
                limit=distance;
                RBVec dir=side>=0 && distance>1e-12?rb_scale(residual,1/sqrt(distance)):rb_scale(fn,1/sqrt(area));
                norm[0]=(float)dir.x;norm[1]=(float)dir.y;norm[2]=(float)dir.z;
                for(int k=0;k<3;k++){
                    out[k]=q[k];
                    if(motion) disp[offset+k]=(motion[3*idx[0]+k]+motion[3*idx[1]+k]+motion[3*idx[2]+k])/3;
                }
            }
        }
    }
    nedo_bvh_free(&tree);
    return 1;
}
NEDO_EXPORT void nf_external(int n,RBVec *v,RBVec *w,const unsigned char *free_mask,
    const double *drag,const double *spin,const double *g,double dt,double gravity,int id,
    const RBVec *anchor,const RBVec *target,double strength,const RBMat *rot,const RBVec *pos,const RBVec *inertia){
    for(int i=0;i<n;i++){
        v[i]=rb_scale(v[i],exp(-dt*drag[i]));
        w[i]=rb_scale(w[i],exp(-dt*spin[i]));
        if(free_mask[i]) v[i].z-=dt*gravity*g[i];
    }
    if(id<0 || id>=n) return;
    RBMat R=rot[id];
    RBVec arm=rb_transform(R,*anchor);
    RBVec speed=rb_add(v[id],rb_cross(w[id],arm));
    RBVec pull=rb_sub(rb_scale(rb_sub(rb_sub(*target,pos[id]),arm),150*strength),rb_scale(speed,14));
    RBVec impulse=rb_scale(rb_limit(pull,100),dt);
    v[id]=rb_add(v[id],impulse);
    RBVec torque=rb_transform(rb_transpose(R),rb_cross(arm,impulse));
    torque.x/=inertia->x;torque.y/=inertia->y;torque.z/=inertia->z;
    w[id]=rb_add(w[id],rb_transform(R,torque));
}
NEDO_EXPORT int nf_tear(int n,const int *faces,const float *rest,const float *x,float threshold,unsigned char *active){
    int changed=0;
    for(int i=0;i<n;i++,faces+=3) if(active[i]){
        for(int j=0;j<3;j++){
            int a=faces[j]*3,b=faces[(j+1)%3]*3;
            if(sqrtf(nf_dist2(x+a,x+b))>threshold*fmaxf(1e-6f,sqrtf(nf_dist2(rest+a,rest+b)))){
                changed=1;active[i]=0;break;
            }
        }
    }
    return changed;
}
static void nf_basis(const float *x,const int *tet,float *m){
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) m[3*i+j]=x[3*tet[j+1]+i]-x[3*tet[0]+i];
}
static double nf_inv(const float *m,float *out){
    double cof[9];
    for(int i=0;i<3;i++) for(int j=0;j<3;j++){
        int a=3*((i+1)%3),b=3*((i+2)%3),c=(j+1)%3,d=(j+2)%3;
        cof[3*j+i]=(double)m[a+c]*m[b+d]-(double)m[a+d]*m[b+c];
    }
    double det=m[0]*cof[0]+m[1]*cof[3]+m[2]*cof[6];
    if(det && out) for(int i=0;i<9;i++) out[i]=(float)(cof[i]/det);
    return det;
}
static void nf_mult(const float *a,const float *b,float *out){
    for(int i=0;i<3;i++) for(int j=0;j<3;j++)
        out[3*i+j]=a[i*3]*b[j]+a[i*3+1]*b[j+3]+a[i*3+2]*b[j+6];
}
NEDO_EXPORT int nf_plastic(int n,const int *tet,const float *x,float yield,float rate,float *inv,float *scratch){
    int changed=0;
    for(int i=0;i<n;i++){
        float dm[9],f[9],strain=0;
        nf_basis(x,tet+4*i,dm);
        nf_mult(dm,inv+9*i,f);
        for(int k=0;k<9;k++){float a=f[k]-(k%4==0);strain+=a*a;}
        if(sqrtf(strain)<=yield) continue;
        if(!changed) memcpy(scratch,inv,n*9*sizeof(float));
        if(!nf_inv(dm,f)) return 0;
        changed=1;
        for(int k=0;k<9;k++) scratch[i*9+k]=(1-rate)*inv[i*9+k]+rate*f[k];
    }
    if(changed) memcpy(inv,scratch,n*9*sizeof(float));
    return changed;
}
NEDO_EXPORT void nf_goals(int n,const int *ids,const float *mass,const float *weights,
    const float *target,const float *offset,float inv,float strength,float *buf){
    for(int i=0;i<n;i++){
        int id=ids?ids[i]:i;
        float *b=buf+4*id;
        if(!weights){
            memcpy(b,target+3*i,3*sizeof(float));
            b[3]=mass[id]*400;
        }else if(!offset){
            memcpy(b,target+3*i,3*sizeof(float));
            b[3]=fmaxf(mass[id]*inv*2.5f,.2f)*(weights[i]*weights[i])*strength;
        }else{
            float k=fmaxf(mass[id]*inv*5,.5f)*weights[i]*strength;
            for(int j=0;j<3;j++) b[j]=(b[j]*b[3]+(target[j]+offset[3*i+j])*k)/fmaxf(1e-8f,b[3]+k);
            b[3]+=k;
        }
    }
}
NEDO_EXPORT void nf_world(int n,const float *x,const float *mat,float *out){
    for(int i=0;i<n;i++,x+=3,out+=3){
        for(int k=0;k<3;k++){
            const float *m=mat+4*k;
            float a=m[0]*x[0]+m[1]*x[1]+m[2]*x[2]+m[3];
            out[k==0?0:3-k]=k==1?-a:a;
        }
    }
}
/* Closest proper rotation by maximizing trace(R^T A) over unit
 * quaternions. Cyclic Jacobi handles rank deficient surface patches. */
static void nf_rotation(const float *a,float *r){
    double t=a[0]+a[4]+a[8];
    double h[4][4]={
        {t,a[7]-a[5],a[2]-a[6],a[3]-a[1]},
        {a[7]-a[5],2*a[0]-t,a[1]+a[3],a[2]+a[6]},
        {a[2]-a[6],a[1]+a[3],2*a[4]-t,a[5]+a[7]},
        {a[3]-a[1],a[2]+a[6],a[5]+a[7],2*a[8]-t}};
    double v[4][4]={{1},{0,1},{0,0,1},{0,0,0,1}};
    for(int it=0;it<12;it++){
        int any=0;
        for(int i=0;i<4;i++) for(int j=i+1;j<4;j++){
            double p=h[i][j];
            if(fabs(p)<=1e-13*(fabs(h[i][i])+fabs(h[j][j])+1e-20)) continue;
            double z=(h[j][j]-h[i][i])/(2*p);
            double s=(z<0?-1.:1.)/(fabs(z)+sqrt(1+z*z));
            double c=1/sqrt(1+s*s);
            h[i][i]-=s*p; h[j][j]+=s*p;
            h[i][j]=h[j][i]=0;
            for(int k=0;k<4;k++){
                double x=v[k][i],y=v[k][j];
                v[k][i]=c*(x-s*y);v[k][j]=c*(s*x+y);
                if(k==i || k==j) continue;
                x=h[k][i];y=h[k][j];
                h[i][k]=h[k][i]=c*(x-s*y);
                h[j][k]=h[k][j]=c*(s*x+y);
            }
            any=1;
        }
        if(!any) break;
    }
    int best=0;
    for(int i=1;i<4;i++) if(h[i][i]>h[best][best]) best=i;
    double w=v[0][best],x=v[1][best],y=v[2][best],z=v[3][best];
    r[0]=(float)(1-2*(y*y+z*z));r[1]=(float)(2*(x*y-w*z));r[2]=(float)(2*(x*z+w*y));
    r[3]=(float)(2*(x*y+w*z));r[4]=(float)(1-2*(x*x+z*z));r[5]=(float)(2*(y*z-w*x));
    r[6]=(float)(2*(x*z-w*y));r[7]=(float)(2*(y*z+w*x));r[8]=(float)(1-2*(x*x+y*y));
}
static void nf_rotate3(const float *r,float *v){
    float a[3]={v[0],v[1],v[2]};
    for(int k=0;k<3;k++,r+=3) v[k]=r[0]*a[0]+r[1]*a[1]+r[2]*a[2];
}
NEDO_EXPORT int nf_fit(int n,int ns,int nt,int k,float eps,const float *surf,const float *centered,
    const float *origin,const float *rest,const int *neighbors,const float *weights,const float *deriv,
    const int *tet,const float *bind,float *res,float *bend,float *target,float *frame,float *inv){
    float center[3]={0},cov[9]={0},rot[9],maximum=0;
    for(int i=0;i<ns;i++) for(int j=0;j<3;j++) center[j]+=surf[i*3+j];
    for(int j=0;j<3;j++) center[j]/=ns;
    for(int i=0;i<ns;i++) for(int j=0;j<3;j++) for(int l=0;l<3;l++)
        cov[3*j+l]+=(surf[3*i+j]-center[j])*centered[3*i+l];
    nf_rotation(cov,rot);
    for(int i=0;i<ns;i++){
        float *p=res+3*i;
        memcpy(p,centered+3*i,3*sizeof(float));nf_rotate3(rot,p);
        for(int j=0;j<3;j++){
            p[j]=surf[3*i+j]-center[j]-p[j];
            maximum=fmaxf(maximum,fabsf(p[j]));
        }
    }
    float amount=maximum<eps?0:1;
    for(int i=0;i<n;i++){
        float *b=bend+3*i,*g=frame+9*i;
        memset(b,0,3*sizeof(float)); memset(g,0,9*sizeof(float));
        if(amount) for(int j=0;j<k;j++){
            const float *p=res+3*neighbors[i*k+j];
            for(int l=0;l<3;l++){
                b[l]+=weights[i*k+j]*p[l];
                for(int m=0;m<3;m++) g[3*l+m]+=deriv[(i*3+m)*k+j]*p[l];
            }
        }
    }
    for(;;){
        for(int i=0;i<n;i++){
            float *p=target+3*i;
            for(int j=0;j<3;j++) p[j]=rest[3*i+j]-origin[j];
            nf_rotate3(rot,p);
            for(int j=0;j<3;j++) p[j]+=center[j]+amount*bend[3*i+j];
        }
        int ok=1;
        for(int i=0;i<nt;i++){
            float dm[9];
            nf_basis(target,tet+i*4,dm);
            double det=nf_inv(dm,inv+i*9);
            if(!amount){
                if(!det) return 0;
            }else if(det*nf_inv(bind+9*i,NULL)<=.08){ok=0;break;}
        }
        if(ok) break;
        amount*=.5f;
        if(amount<.01f) amount=0;
    }
    for(int i=0;i<n;i++){
        float a[9];
        for(int j=0;j<9;j++) a[j]=rot[j]+amount*frame[9*i+j];
        if(amount) nf_rotation(a,frame+9*i);
        else memcpy(frame+9*i,rot,sizeof(rot));
    }
    return 1;
}
NEDO_EXPORT void nf_transport(int n,const float *target,const float *old,const float *frame,const float *prev,
    float *x,float *v,float *pv,float *g,float *u,const unsigned char *free_mask,
    float *motion,const float *last,float gain,float limit){
    for(int i=0;i<n;i++){
        int p=3*i;
        float d[9],kick[3];
        if(frame){
            for(int a=0;a<3;a++) for(int b=0;b<3;b++){
                const float *r=frame+9*i+3*a,*s=prev+9*i+3*b;
                d[3*a+b]=r[0]*s[0]+r[1]*s[1]+r[2]*s[2];
            }
            for(int j=p;j<p+3;j++) x[j]-=old[j];
            nf_rotate3(d,x+p);
            for(int j=p;j<p+3;j++) x[j]+=target[j];
            nf_rotate3(d,v+p);
            if(pv) nf_rotate3(d,pv+p);
            nf_rotate3(d,g+p); nf_rotate3(d,u+p);
        }
        for(int j=0;j<3;j++){
            motion[p+j]=target[p+j]-old[p+j];
            kick[j]=(last?last[p+j]:0)-motion[p+j];
        }
        if(gain>0 && free_mask[i]){
            float scale=gain*fminf(1,limit/fmaxf(1e-9f,sqrtf(nf_sq3(kick))));
            for(int j=0;j<3;j++) v[p+j]+=scale*kick[j];
        }
    }
}
NEDO_EXPORT void nf_compose(int nt,const float *x,const int *tet,const float *old,float *inv){
    for(int i=0;i<nt;i++){
        float a[9],b[9];
        nf_basis(x,tet+4*i,a); nf_mult(a,old+9*i,b);
        nf_mult(inv+9*i,b,a); memcpy(inv+9*i,a,sizeof(a));
    }
}
/* 5-tet Cartesian cells and skin binding, maximum resolution 14. */
static int nf_root(int *p,int i){
    while(i!=p[i]){p[i]=p[p[i]];i=p[i];}
    return i;
}
NEDO_EXPORT int nf_labels(int n,int ne,const int *edges,int *map,int *p){
    for(int i=0;i<n;i++) p[i]=i;
    for(int i=0;i<ne;i++){
        int a=map[edges[i*2]],b=map[edges[i*2+1]];
        if(a<0||b<0) continue;
        a=nf_root(p,a);b=nf_root(p,b);
        if(a<b) p[b]=a; else p[a]=b;
    }
    for(int i=0;i<n;i++) p[i]=nf_root(p,i);
    int count=0;
    for(int i=0;i<n;i++) p[i]=p[i]==i?count++:p[p[i]];
    return count;
}
NEDO_EXPORT int nf_grid(int nx,int ny,int nz,const float *xs,const float *ys,const float *zs,
    const unsigned char *occupied,int *cells,float *nodes,int *tet,double *volume){
    static const int pattern[2][20]={
        {0,1,3,5, 0,3,2,6, 0,5,4,6, 3,5,7,6, 0,3,5,6},
        {1,3,2,7, 0,1,2,4, 1,5,4,7, 2,4,6,7, 1,2,4,7}};
    int map[3375]={0},nv=0,nt=0;
    if(nx>14||ny>14||nz>14) return -1;
    for(int x=0;x<nx;x++) for(int y=0;y<ny;y++) for(int z=0;z<nz;z++){
        int id=(x*ny+y)*nz+z;
        cells[id]=-1;
        if(!occupied[id]) continue;
        cells[id]=nt;
        int corners[8];
        for(int i=0;i<8;i++){
            int a=x+(i&1),b=y+((i>>1)&1),c=z+(i>>2);
            int key=(a*(ny+1)+b)*(nz+1)+c;
            if(!map[key]){
                nodes[3*nv]=xs[a];nodes[3*nv+1]=ys[b];nodes[3*nv+2]=zs[c];
                map[key]=++nv;
            }
            corners[i]=map[key]-1;
        }
        for(int i=0;i<5;i++,nt++){
            int *t=tet+4*nt;
            for(int j=0;j<4;j++) t[j]=corners[pattern[(x+y+z)&1][i*4+j]];
            float dm[9];nf_basis(nodes,t,dm);
            double det=nf_inv(dm,NULL);
            if(det<0){ int tmp=t[1];t[1]=t[2];t[2]=tmp; }
            volume[nt]=fabs(det);
        }
    }
    return nv;
}
NEDO_EXPORT void nf_snap(int nv,int nt,float *nodes,const int *tet,const double *vol,
    const int *boundary,int nb,const float *hits,const unsigned char *locked,float margin){
    /* A Cartesian grid node belongs to at most eight five-tet cells. */
    int *incident=(int*)calloc((size_t)nv,41*sizeof(int));
    if(!incident) return;
    for(int i=0;i<4*nt;i++){
        int *list=incident+41*tet[i];
        list[++list[0]]=i/4;
    }
    const double steps[]={.95,.70,.45,.25};
    for(int i=0;i<nb;i++){
        int id=boundary[i],*list=incident+41*id;
        float *v=nodes+id*3,orig[3]={v[0],v[1],v[2]};
        const float *q=hits+3*i;
        double dist=sqrt(nf_dist2(orig,q));
        if(dist<=margin) continue;
        for(int a=0;a<4;a++){
            for(int k=0;k<3;k++) if(!locked[3*i+k])
                v[k]=(float)(orig[k]+steps[a]*(q[k]-orig[k])*(1-margin/dist));
            int ok=1;
            for(int j=1;j<=list[0];j++){
                int t=list[j]; float m[9];nf_basis(nodes,tet+4*t,m);
                if(nf_inv(m,NULL)<.25*vol[t]){ok=0;break;}
            }
            if(ok) break;
            memcpy(v,orig,sizeof(orig));
        }
    }
    free(incident);
}
NEDO_EXPORT int nf_bind(int n,const float *points,const int *coords,int nx,int ny,int nz,
    const int *cells,int nt,const float *nodes,const int *tet,int *selected,float *weights){
    double *inv=(double*)calloc((size_t)nt,10*sizeof(double));
    if(!inv && nt) return 0;
    for(int i=0;i<nt;i++){
        double *m=inv+10*i;
        const int *t=tet+4*i;
        const float *a=nodes+t[0]*3;
        RBVec e[3],c[3];
        for(int j=0;j<3;j++){
            const float *p=nodes+t[j+1]*3;
            e[j]=rb_vec((double)p[0]-a[0],(double)p[1]-a[1],(double)p[2]-a[2]);
        }
        for(int j=0;j<3;j++) c[j]=rb_cross(e[(j+1)%3],e[(j+2)%3]);
        double det=rb_dot(e[0],c[0]);
        if(fabs(det)<=1e-15) continue;
        for(int j=0;j<3;j++){
            m[3*j]=c[j].x/det;m[3*j+1]=c[j].y/det;m[3*j+2]=c[j].z/det;
        }
        m[9]=1;
    }
    int bad=0,i;
    #ifdef _OPENMP
    #pragma omp parallel for if(n>16384) reduction(+:bad)
    #endif
    for(i=0;i<n;i++){
        const int *r=coords+3*i;
        double best=-1e100;
        for(int step=-1;step<27;step++){
            if(step==0 && best>=-.02) break;
            if(step==13) continue;
            int x=r[0],y=r[1],z=r[2];
            if(step>=0){x+=step/9-1;y+=step/3%3-1;z+=step%3-1;}
            if(x<0||x>=nx||y<0||y>=ny||z<0||z>=nz) continue;
            int base=cells[(x*ny+y)*nz+z];
            if(base<0) continue;
            for(int t=base;t<base+5;t++){
                const double *m=inv+10*t;
                if(!m[9]) continue;
                const float *a=nodes+tet[4*t]*3,*p=points+3*i;
                double u[4],score=1e100;
                for(int j=0;j<3;j++){
                    u[j+1]=0;
                    for(int k=0;k<3;k++) u[j+1]+=m[3*j+k]*((double)p[k]-a[k]);
                    score=fmin(score,u[j+1]);
                }
                u[0]=1-(u[1]+u[2]+u[3]);score=fmin(score,u[0]);
                if(score>best){
                    selected[i]=t;best=score;
                    for(int j=0;j<4;j++) weights[4*i+j]=(float)u[j];
                }
            }
        }
        if(best==-1e100) bad++;
    }
    free(inv);
    return !bad;
}
NEDO_EXPORT void nf_bias(int n,int count,int stride,int offset,const int *original,const float *ref,
    const float *blend,const float *scale,const float *mat,const float *target,const int *ids,
    const float *weights,float *bias){
    for(int i=0;i<n;i++){
        float v[4]={0};
        for(int j=i*count;j<(i+1)*count;j++){
            float w=blend[j]*(target||!scale?1:1-scale[j]);
            for(int k=0;k<3;k++) v[k]+=w*ref[3*original[j]+k];
            v[3]+=w;
        }
        for(int k=0;k<3;k++){
            const float *m=mat+4*k;
            float a=m[0]*v[0]+m[1]*v[1]+m[2]*v[2]+m[3]*v[3];
            bias[i*4+(k==0?0:3-k)]=k==1?-a:a;
        }
        if(target) for(int k=0;k<3;k++){
            float sum=0;
            for(int j=i*stride;j<(i+1)*stride;j++) sum+=weights[j]*target[3*(ids[j]-offset)+k];
            bias[4*i+k]-=sum;
        }
    }
}
NEDO_EXPORT int nf_tetrahedra(int nv,int nt,const float *x,int *tets,float *vol,float *inv,float *per){
    int n=0;
    for(int i=0;i<nt;i++){
        int t[4];
        memcpy(t,tets+4*i,sizeof(t));
        for(int j=0;j<4;j++) if((unsigned)t[j]>=(unsigned)nv) return -1;
        RBVec e[3],c[3];
        const float *a=x+3*t[0];
        for(int j=0;j<3;j++){
            const float *p=x+3*t[j+1];
            e[j]=rb_vec((double)p[0]-a[0],(double)p[1]-a[1],(double)p[2]-a[2]);
        }
        double det=rb_dot(e[0],rb_cross(e[1],e[2]));
        if(fabs(det)<=1e-12) continue;
        if(det<0){
            int tmp=t[1]; t[1]=t[2]; t[2]=tmp;
            RBVec v=e[0];e[0]=e[1];e[1]=v;
            det=-det;
        }
        for(int j=0;j<3;j++){
            c[j]=rb_cross(e[(j+1)%3],e[(j+2)%3]);
            float *m=inv+9*n+3*j;
            m[0]=(float)(c[j].x/det);m[1]=(float)(c[j].y/det);m[2]=(float)(c[j].z/det);
        }
        vol[n]=(float)(det/6);
        memcpy(tets+4*n,t,sizeof(t)); n++;
    }
    memset(per,0,nv*sizeof(float));
    for(int j=0;j<4;j++) for(int i=0;i<n;i++) per[tets[4*i+j]]+=vol[i]*.25f;
    for(int i=0;i<nv;i++) per[i]=fmaxf(per[i],1e-9f);
    return n;
}
NEDO_EXPORT int nf_triangles(int nv,int n,const float *x,const int *faces,float *area,float *inv,float *per){
    for(int i=0;i<n;i++){
        const int *t=faces+3*i;
        for(int k=0;k<3;k++) if((unsigned)t[k]>=(unsigned)nv) return 0;
        float u[3],v[3],normal[3],b[3],c[3];
        for(int k=0;k<3;k++){
            u[k]=x[t[1]*3+k]-x[t[0]*3+k];
            v[k]=x[t[2]*3+k]-x[t[0]*3+k];
        }
        cross3(u,v,normal);
        float h=sqrtf(nf_sq3(normal)),len=sqrtf(nf_sq3(u));
        area[i]=fmaxf(.5f*h,1e-10f);
        for(int k=0;k<3;k++){
            b[k]=u[k]/fmaxf(len,1e-10f);normal[k]/=fmaxf(h,1e-10f);
        }
        cross3(normal,b,c);
        len=fmaxf(sqrtf(nf_sq3(c)),1e-10f);
        for(int k=0;k<3;k++) c[k]/=len;
        double a0=dot3(b,u),a1=dot3(b,v),a2=dot3(c,u),a3=dot3(c,v);
        double det=a0*a3-a1*a2;
        if(fabs(det)<1e-12) det=1e-12;
        inv[4*i]=(float)(a3/det);inv[4*i+1]=(float)(-a1/det);
        inv[4*i+2]=(float)(-a2/det);inv[4*i+3]=(float)(a0/det);
    }
    memset(per,0,nv*sizeof(float));
    for(int j=0;j<3;j++) for(int i=0;i<n;i++) per[faces[3*i+j]]+=area[i]/3;
    for(int i=0;i<nv;i++) per[i]=fmaxf(per[i],1e-8f);
    return 1;
}
NEDO_EXPORT void nf_lengths(int n,const float *x,const int *edge,float lower,float *out){
    for(int i=0;i<n;i++) out[i]=fmaxf(lower,sqrtf(nf_dist2(x+3*edge[2*i],x+3*edge[2*i+1])));
}
NEDO_EXPORT void nf_material(int n,const float *x,const float *values,float uniform,const unsigned char *mask,float *out){
    for(int i=0;i<n;i++) out[i]=mask&&!mask[i]?0:x[i]*(values?values[i]:uniform);
}
/* Affine shape functions for the local pose fit. Nearest samples come
 * from Blender's KDTree, all moments and the ridge solve use doubles. */
NEDO_EXPORT int nf_weights(int n,int k,double h,const float *surface,const int *ids,const float *rest,
    float *weights,float *derivative){
    if(k<1 || k>48 || !(h>0)) return 0;
    for(int i=0;i<n;i++){
        double x[48][3],w[48],sum=0,mean[3]={0};
        double m[3][3]={{.03},{0,.03},{0,0,.03}};
        for(int j=0;j<k;j++){
            double d=1;
            for(int l=0;l<3;l++){
                double a=((double)surface[3*ids[i*k+j]+l]-rest[3*i+l])/h;
                x[j][l]=a;d+=a*a;
            }
            w[j]=1/(d*d);sum+=w[j];
        }
        for(int j=0;j<k;j++){
            w[j]/=sum;
            for(int l=0;l<3;l++) mean[l]+=w[j]*x[j][l];
        }
        for(int j=0;j<k;j++){
            for(int l=0;l<3;l++) x[j][l]-=mean[l];
            for(int u=0;u<3;u++) for(int v=0;v<3;v++) m[u][v]+=x[j][u]*w[j]*x[j][v];
        }
        double inv[3][3];
        for(int u=0;u<3;u++) for(int v=0;v<3;v++){
            int a=(u+1)%3,b=(u+2)%3,c=(v+1)%3,d=(v+2)%3;
            inv[v][u]=m[a][c]*m[b][d]-m[a][d]*m[b][c];
        }
        double det=m[0][0]*inv[0][0]+m[0][1]*inv[1][0]+m[0][2]*inv[2][0];
        for(int j=0;j<k;j++){
            double value=w[j];
            for(int u=0;u<3;u++){
                double c=0;
                for(int v=0;v<3;v++) c+=inv[u][v]*x[j][v];
                c*=w[j]/det;
                derivative[(i*3+u)*k+j]=(float)(c/h);
                value-=mean[u]*c;
            }
            weights[i*k+j]=(float)value;
        }
    }
    return 1;
}
typedef struct {int a,b,slot;} NFEdge;
static int nf_compare_edges(const void *a,const void *b){
    const NFEdge *x=(const NFEdge*)a,*y=(const NFEdge*)b;
    if(x->a!=y->a) return x->a<y->a?-1:1;
    if(x->b!=y->b) return x->b<y->b?-1:1;
    return x->slot-y->slot;
}
NEDO_EXPORT int nf_topology(int n,const int *faces,int *edges,int *pair,int *shared,int *count){
    int m=n*3;
    NFEdge *work=(NFEdge*)malloc(m*sizeof(NFEdge));
    int *match=(int*)malloc(m*sizeof(int));
    if(m && (!work||!match)){free(work);free(match);return 0;}
    for(int i=0;i<m;i++){
        int a=faces[i],b=faces[i%3==2?i-2:i+1];
        work[i].a=a<b?a:b;work[i].b=a<b?b:a;work[i].slot=i;match[i]=-1;
    }
    if(m) qsort(work,m,sizeof(NFEdge),nf_compare_edges);
    int ne=0,nh=0;
    for(int i=0;i<m;){
        int j=i+1;
        while(j<m && work[i].a==work[j].a && work[i].b==work[j].b) j++;
        edges[ne*2]=work[i].a;edges[ne*2+1]=work[i].b;ne++;
        if(j>i+1) match[work[i].slot]=work[i+1].slot;
        i=j;
    }
    /* Preserve first encounter order and first pair on non-manifold edges. */
    for(int i=0;i<m;i++) if(match[i]>=0){
        int a=faces[i],b=faces[i%3==2?i-2:i+1];
        pair[2*nh]=i/3;pair[2*nh+1]=match[i]/3;
        shared[2*nh]=a<b?a:b;shared[2*nh+1]=a<b?b:a;nh++;
    }
    count[0]=ne;count[1]=nh;
    free(work);free(match);return 1;
}
NEDO_EXPORT void nf_hinges(int n,const int *faces,const int *pairs,const int *edges,int *out){
    for(int i=0;i<n;i++){
        int a=edges[2*i],b=edges[2*i+1];
        for(int j=0;j<2;j++){
            const int *tri=faces+3*pairs[2*i+j];
            int opp=tri[0];
            for(int k=0;k<3;k++) if(tri[k]!=a && tri[k]!=b){opp=tri[k];break;}
            out[4*i+j]=opp;
        }
        out[4*i+2]=a;out[4*i+3]=b;
    }
}
NEDO_EXPORT void nf_axes(int n,const float *x,float *out,int inverse){
    for(int i=0;i<n;i++,x+=3,out+=3){
        out[0]=x[0];out[1]=inverse?-x[2]:x[2];out[2]=inverse?x[1]:-x[1];
    }
}
/* Ray parity uses the same bounded, fixed direction as the Blender path.
 * Skip repeated hits across a shared edge and cap at 16 intersections. */
static int nf_inside(const NedoFlatBVH *tree,const float *x,const int *tri,const float *p){
    const double ray[3]={.37139,.55709,.74278};
    RBVec dir=rb_vec(ray[0],ray[1],ray[2]);
    double start=0;
    for(int hit=0;hit<16;hit++){
        int stack[32]={0},top=1;
        double best=1e100;
        while(top){
            int id=stack[--top];
            double lo=start,hi=best;
            for(int k=0;k<3;k++){
                lo=fmax(lo,((double)tree->node_lo[4*id+k]-p[k])/ray[k]);
                hi=fmin(hi,((double)tree->node_hi[4*id+k]-p[k])/ray[k]);
            }
            if(lo>hi) continue;
            int a=tree->node_lr[2*id],b=tree->node_lr[2*id+1];
            if(a>=0){stack[top++]=b;stack[top++]=a; continue;}
            for(int j=~a;j<b;j++){
                const int *t=tri+3*tree->tri_order[j];
                const float *v=x+3*t[0],*u=x+3*t[1],*w=x+3*t[2];
                RBVec ab=rb_vec((double)u[0]-v[0],(double)u[1]-v[1],(double)u[2]-v[2]);
                RBVec ac=rb_vec((double)w[0]-v[0],(double)w[1]-v[1],(double)w[2]-v[2]);
                RBVec ap=rb_vec((double)p[0]-v[0],(double)p[1]-v[1],(double)p[2]-v[2]);
                RBVec h=rb_cross(dir,ac),q=rb_cross(ap,ab);
                double det=rb_dot(ab,h);
                if(fabs(det)<1e-24) continue;
                double r=rb_dot(ap,h)/det,s=rb_dot(dir,q)/det;
                if(r<0||s<0||r+s>1) continue;
                double d=rb_dot(ac,q)/det;
                if(d>=start && d<best) best=d;
            }
        }
        if(best==1e100) return hit&1;
        start=best+1e-4;
    }
    return 0;
}
NEDO_EXPORT int nf_classify(int nv,const float *x,int nt,const int *tri,int n,const float *points,
    unsigned char *inside){
    if(!nt){memset(inside,0,n);return 1;}
    NedoFlatBVH tree={0};
    for(int i=0;i<3*nt;i++) if((unsigned)tri[i]>=(unsigned)nv) return 0;
    if(!nedo_bvh_build(x,nv,tri,nt,&tree)) return 0;
    for(int i=0;i<n;i++) inside[i]=(unsigned char)nf_inside(&tree,x,tri,points+3*i);
    nedo_bvh_free(&tree);
    return 1;
}
/* Fused CPU inner loop for a single cloth or volume. All arrays are
 * borrowed. Special contact refreshes (self collision / hybrid) use
 * individual kernels via the same ABI instead. */
NEDO_EXPORT int nf_iterate(
    int n,int width,int iters,int volume,int elements,int hinges,int stitches,int bodies,
    float dt,float inv_dt2,float mu,float bulk,float slope,float sewing,float wind_strength,
    float radius,float stiffness,float friction,float eps,
    float *x,const float *inertia,const float *current,const float *mass,const uint8_t *pin,
    const float *gravity,const float *wind,const float *grab,const float *bp,const float *bd,const float *bn,
    const int *indices,const float *dm,const float *size,const int *bend,const float *bend_weight,
    const int *seams,const float *ratios,const int *neighbors,const int *ptr,const float *const *w,
    float *last_g,float *last_u,float *logs,float *scratch,const float *diag){
    float *grad=scratch,*wind_buf=grad+3*n,*raw=wind_buf+3*n,*update=raw+3*n,*trial=update+3*n;
    float scale[3];
    for(int iter=0;iter<iters;iter++){
        int use_wind=!volume && wind_strength!=0;
        if(use_wind) nedo_wind_force(n,x,elements,indices,wind,wind_strength,wind_buf);
        nedo_vertex_grad(n,x,inertia,current,mass,dt,gravity,use_wind?wind_buf:NULL,
            bodies,bp,bd,bn,radius,stiffness,friction,eps,grad);
        if(grab) nf_spring(n,x,grab,grad);
        if(volume) nedo_tet_elasticity_grad(x,elements,indices,dm,size,mu,bulk,grad);
        else{
            nedo_cloth_elasticity_grad(x,elements,indices,dm,size,hinges,bend,bend_weight,mu,bulk,slope,grad);
            if(stitches) nedo_stitch_grad(x,stitches,seams,ratios,sewing,grad);
        }
        if(diag){
            nf_descent(n,x,grad,diag,grab,pin,mass,bodies,stiffness);
            continue;
        }
        int rc=nedo_network_forward_d1(n,width,grad,last_g,last_u,logs,pin,neighbors,ptr,
            w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],
            w[12],w[13],w[14],w[15],w[16],w[17],w[18],w[19],w[20],w[21],w[22],w[23],
            raw,update,scale);
        if(rc) return rc;
        nf_propose(n,x,update,raw,last_g,mass,inv_dt2,trial,0,NULL,NULL);
        for(int i=0;i<n;i++) for(int k=3*i;k<3*i+3;k++){
            if(pin[i]) trial[k]=x[k];
            last_u[k]=trial[k]-x[k];
            x[k]=trial[k];last_g[k]=raw[k];
        }
        memcpy(logs,scale,sizeof(scale));
    }
    return 0;
}
static inline void nf_qmul(const double a[4],const double b[4],double o[4]){
    o[0]=a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3];
    o[1]=a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2];
    o[2]=a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1];
    o[3]=a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0];
}
NEDO_EXPORT void nf_rigid_bone_quats(
    int n,const int *pairs,const double *rot,
    const double *authored_inv,const double *source_q,
    const double *influences,double *prev_q,double *out_q){
    for(int i=0;i<n;i++){
        const double *p=rot+pairs[2*i]*9,*c=rot+pairs[2*i+1]*9;
        double r00=p[0]*c[0]+p[3]*c[3]+p[6]*c[6], r01=p[0]*c[1]+p[3]*c[4]+p[6]*c[7], r02=p[0]*c[2]+p[3]*c[5]+p[6]*c[8];
        double r10=p[1]*c[0]+p[4]*c[3]+p[7]*c[6], r11=p[1]*c[1]+p[4]*c[4]+p[7]*c[7], r12=p[1]*c[2]+p[4]*c[5]+p[7]*c[8];
        double r20=p[2]*c[0]+p[5]*c[3]+p[8]*c[6], r21=p[2]*c[1]+p[5]*c[4]+p[8]*c[7], r22=p[2]*c[2]+p[5]*c[5]+p[8]*c[8];
        double q[4],tr=r00+r11+r22;
        if(tr>0.0){
            double s=2.0*sqrt(tr+1.0);
            q[0]=0.25*s; q[1]=(r21-r12)/s; q[2]=(r02-r20)/s; q[3]=(r10-r01)/s;
        }else if(r00>=r11 && r00>=r22){
            double s=2.0*sqrt(fmax(1.0+r00-r11-r22,1e-30));
            q[0]=(r21-r12)/s; q[1]=0.25*s; q[2]=(r01+r10)/s; q[3]=(r02+r20)/s;
        }else if(r11>=r22){
            double s=2.0*sqrt(fmax(1.0+r11-r00-r22,1e-30));
            q[0]=(r02-r20)/s; q[1]=(r01+r10)/s; q[2]=0.25*s; q[3]=(r12+r21)/s;
        }else{
            double s=2.0*sqrt(fmax(1.0+r22-r00-r11,1e-30));
            q[0]=(r10-r01)/s; q[1]=(r02+r20)/s; q[2]=(r12+r21)/s; q[3]=0.25*s;
        }
        double delta[4];
        nf_qmul(authored_inv+4*i,q,delta);
        if(delta[0]<0.0){delta[0]=-delta[0];delta[1]=-delta[1];delta[2]=-delta[2];delta[3]=-delta[3];}
        double inf=influences[i],mixed[4];
        if(inf>=1.0-1e-12){
            mixed[0]=delta[0];mixed[1]=delta[1];mixed[2]=delta[2];mixed[3]=delta[3];
        }else if(inf<=1e-12){
            mixed[0]=1.0;mixed[1]=0.0;mixed[2]=0.0;mixed[3]=0.0;
        }else{
            double cw=fmax(-1.0,fmin(1.0,delta[0]));
            double th=acos(cw);
            if(th<1e-7){
                mixed[0]=1.0+inf*(delta[0]-1.0);mixed[1]=inf*delta[1];mixed[2]=inf*delta[2];mixed[3]=inf*delta[3];
                double nrm=sqrt(mixed[0]*mixed[0]+mixed[1]*mixed[1]+mixed[2]*mixed[2]+mixed[3]*mixed[3]);
                if(nrm>1e-15){mixed[0]/=nrm;mixed[1]/=nrm;mixed[2]/=nrm;mixed[3]/=nrm;}
            }else{
                double s=sin(inf*th)/sin(th);
                mixed[0]=cos(inf*th);mixed[1]=delta[1]*s;mixed[2]=delta[2]*s;mixed[3]=delta[3]*s;
            }
        }
        double res[4];
        nf_qmul(source_q+4*i,mixed,res);
        double nrm=sqrt(res[0]*res[0]+res[1]*res[1]+res[2]*res[2]+res[3]*res[3]);
        if(nrm>1e-15){res[0]/=nrm;res[1]/=nrm;res[2]/=nrm;res[3]/=nrm;}
        if(prev_q){
            double *pq=prev_q+4*i;
            if(res[0]*pq[0]+res[1]*pq[1]+res[2]*pq[2]+res[3]*pq[3]<0.0){
                res[0]=-res[0];res[1]=-res[1];res[2]=-res[2];res[3]=-res[3];
            }
            pq[0]=res[0];pq[1]=res[1];pq[2]=res[2];pq[3]=res[3];
        }
        double *oq=out_q+4*i;
        oq[0]=res[0];oq[1]=res[1];oq[2]=res[2];oq[3]=res[3];
    }
}
#endif
