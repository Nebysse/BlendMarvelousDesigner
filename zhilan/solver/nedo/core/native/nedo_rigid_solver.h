#include "nedo_rigid_math.h"
#include "nedo_rigid_contacts.h"
#include "nedo_rope.h"

typedef struct {
    double linear, angular, count, slope, curvature;
} RBGroup;

static inline RBVec rb_at(RBMotion motion, RBVec arm) {
    return rb_add(motion.linear,rb_cross(motion.angular,arm));
}

static inline int rb_is_pgs_hit(const RBContact *hit, const uint8_t *in_joint) {
    return (hit->first < 0 || !in_joint[hit->first]) && !in_joint[hit->second];
}

static void rb_forces(int count, int links, const RBInput *input, RBState *state,
                      const RBManifold *manifold, const uint8_t *in_joint, double dt, double inv_dt2) {
    for (int index=0; index<count; index++) {
        RBState *body = state + index;
        if (links > 0 && !in_joint[index]) {
            memset(&body->gradient, 0, sizeof(RBMotion));
            continue;
        }
        const RBMaterial *material = input->materials + index;
        RBVec error = rb_rotvec(rb_compose(rb_transpose(body->frame),body->rot));
        body->gradient.linear = rb_scale(rb_sub(body->pos,body->goal),material->mass*inv_dt2);
        body->gradient.angular = rb_scale(rb_transform(body->rot,rb_mul(material->inertia,error)),inv_dt2);
    }
    for (int index=0; index<links; index++) {
        RBLink link = input->links[index];
        const RBJoint *joint = input->joints + index;
        RBState *parent = state + link.parent, *child = state + link.child;
        RBVec arm_a = rb_transform(parent->rot,joint->anchor_a);
        RBMat relative = rb_compose(rb_transpose(parent->rot),child->rot);
        RBVec inertia = input->materials[link.child].inertia;
        double stiffness = fmax(inertia.x,fmax(inertia.y,inertia.z));
        RBVec torque = rb_scale(rb_rotvec(rb_compose(relative,rb_transpose(joint->rest))),joint->stiffness*stiffness);
        if (link.kind == RB_HINGE || link.kind == RB_FIXED) {
            RBMat limit = rb_limited(relative,link,joint);
            RBVec error = rb_rotvec(rb_compose(relative,rb_transpose(limit)));
            torque = rb_add(torque,rb_scale(error,2*stiffness*inv_dt2));
        }
        torque = rb_transform(parent->rot,torque);
        if (rb_stretch_enabled(joint)) {
            RBVec y = rb_transform(child->rot,rb_vec(0,1,0));
            RBVec r = rb_sub(child->pos,rb_add(parent->pos,arm_a));
            double l = rb_dot(r,y);
            RBVec q = rb_sub(r,rb_scale(y,l));
            double k_perp = 6*inv_dt2/(parent->inverse+child->inverse);
            RBVec y_prev = rb_transform(input->rot[link.child],rb_vec(0,1,0));
            RBVec arm_prev = rb_transform(input->rot[link.parent],joint->anchor_a);
            RBVec r_prev = rb_sub(input->pos[link.child],rb_add(input->pos[link.parent],arm_prev));
            double l_prev = rb_dot(r_prev,y_prev);
            double f = joint->stretch_stiffness*(l-rb_stretch_rest(joint)) + joint->stretch_damping/dt*(l-l_prev);
            RBVec force = rb_add(rb_scale(q,k_perp),rb_scale(y,f));
            parent->gradient.linear = rb_sub(parent->gradient.linear,force);
            child->gradient.linear = rb_add(child->gradient.linear,force);
            parent->gradient.angular = rb_sub(parent->gradient.angular,rb_add(rb_cross(arm_a,force),torque));
            child->gradient.angular = rb_add(child->gradient.angular,
                rb_add(rb_scale(rb_cross(y,q),f-k_perp*l),torque));
            continue;
        }
        RBVec arm_b = rb_transform(child->rot,joint->anchor_b);
        RBVec delta = rb_sub(rb_add(child->pos,arm_b),rb_add(parent->pos,arm_a));
        RBVec force = rb_scale(delta,6*inv_dt2/(parent->inverse+child->inverse));
        parent->gradient.linear = rb_sub(parent->gradient.linear,force);
        child->gradient.linear = rb_add(child->gradient.linear,force);
        parent->gradient.angular = rb_sub(parent->gradient.angular,rb_add(rb_cross(arm_a,force),torque));
        child->gradient.angular = rb_add(child->gradient.angular,rb_add(rb_cross(arm_b,force),torque));
    }
    for (size_t index=0; index<manifold->size; index++) {
        const RBContact *hit = manifold->hits + index;
        if (rb_is_pgs_hit(hit, in_joint)) continue;
        RBState *first = hit->first >= 0 ? state + hit->first : NULL, *second = state + hit->second;
        RBVec arm_a = first ? rb_transform(first->rot,hit->arm_a) : hit->arm_a;
        RBVec arm_b = rb_transform(second->rot,hit->arm_b);
        RBVec diff = rb_sub(rb_add(second->pos,arm_b),first ? rb_add(first->pos,arm_a) : arm_a);
        double depth = hit->gap-rb_dot(diff,hit->normal);
        if (depth <= 0) continue;
        RBVec slip = rb_sub(diff,hit->previous);
        double approach = rb_dot(slip,hit->normal);
        slip = rb_sub(slip,rb_scale(hit->normal,approach));
        double load = hit->mass*(6*depth-fmin(0,approach))*inv_dt2;
        double friction = fmin(hit->friction*load/fmax(rb_length(slip),1e-9),hit->mass*inv_dt2);
        RBVec force = rb_sub(rb_scale(hit->normal,load),rb_scale(slip,friction));
        second->gradient.linear = rb_sub(second->gradient.linear,force);
        second->gradient.angular = rb_sub(second->gradient.angular,rb_cross(arm_b,force));
        if (first) {
            first->gradient.linear = rb_add(first->gradient.linear,force);
            first->gradient.angular = rb_add(first->gradient.angular,rb_cross(arm_a,force));
        }
    }
}

static inline void rb_feature(float *values, RBVec local, double factor) {
    values[0] = (float)(10*tanh(.1*local.x*factor));
    values[1] = (float)(10*tanh(.1*local.y*factor));
    values[2] = (float)(10*tanh(.1*local.z*factor));
}

static void rb_features(int count, int links, const RBInput *input, RBState *state, RBGroup *groups,
                        const uint8_t *in_joint, int precision, float *data) {
    memset(groups,0,count*sizeof(RBGroup));
    for (int index=0; index<count; index++) {
        RBState *body = state + index;
        if (!body->inverse || (links > 0 && !in_joint[index])) {
            memset(&body->gradient,0,sizeof(RBMotion));
            continue;
        }
        RBGroup *group = groups + input->groups[index];
        group->linear += rb_dot(body->gradient.linear,body->gradient.linear);
        group->angular += rb_dot(body->gradient.angular,body->gradient.angular);
        group->count += 3;
    }
    for (int index=0; index<count; index++) {
        RBGroup *group = groups + index;
        double divisor = fmax(group->count,3);
        group->linear = 1/fmax(sqrt(group->linear/divisor),1.17549435e-38);
        group->angular = 1/fmax(sqrt(group->angular/divisor),1.17549435e-38);
    }
    for (int index=0; index<count; index++) {
        RBState *body = state + index;
        RBMat local = rb_transpose(body->rot);
        RBGroup *group = groups + input->groups[index];
        float values[42];
        for (int slot=0; slot<7; slot++) {
            RBMotion sample = slot ? body->history[slot-1] : body->gradient;
            int normalize = !slot || (slot & 1);
            rb_feature(values+slot*6,rb_transform(local,sample.linear),normalize ? group->linear : 1);
            rb_feature(values+slot*6+3,rb_transform(local,sample.angular),normalize ? group->angular : 1);
        }
        if (precision == 16) {
            uint16_t *packed = (uint16_t *)data + index*48;
            for (int channel=0; channel<42; channel++) packed[channel] = nedo_f32_to_f16_cpu(values[channel]);
            memset(packed+42,0,6*sizeof(uint16_t));
        } else {
            memcpy(data+index*42,values,sizeof(values));
        }
    }
}

static int rb_network(int count, const RBInput *input, int precision, int refresh, float *features,
                      float *output, float *hidden, double *scales) {
    (void)hidden;
    const float *const *weights = input->weights;
    if (!precision) return 0;
    if (rigid_opencl(count,input->rows,input->neighbors,weights,features,output,1,refresh)) return 0;
    float mid[192], control[2];
    sgemm_rows_fused(0,1,192,192,output,weights[20],weights[21],mid,SGEMM_ACT_SILU);
    sgemm_rows_fused(0,1,2,192,mid,weights[22],weights[23],control,SGEMM_ACT_NONE);
    for (int part=0; part<2; part++) {
        double delta = copysign(log1p(log1p(fabs(control[part]))),control[part]);
        scales[part] = fmin(log(1e4),fmax(log(1e-12),scales[part]+delta));
    }
    return 1;
}

static inline RBVec rb_direction(RBMat frame, const float *values, RBVec gradient, double scale) {
    RBVec motion = rb_transform(frame,rb_vec(values[0],values[1],values[2]));
    return rb_vec(fabs(gradient.x)<1e-10 ? 0 : motion.x*scale,
                  fabs(gradient.y)<1e-10 ? 0 : motion.y*scale,
                  fabs(gradient.z)<1e-10 ? 0 : motion.z*scale);
}

static void rb_update(int count, int links, const RBInput *input, RBState *state, const RBManifold *manifold,
                      RBGroup *groups, const uint8_t *in_joint, const float *direction, const double *scales,
                      double dt, double dt2) {
    double length = exp(scales[0]), angle = exp(scales[1]);
    for (int index=0; index<count; index++) {
        RBState *body = state + index;
        if (!body->inverse || (links > 0 && !in_joint[index])) {
            memset(&body->motion, 0, sizeof(RBMotion));
            continue;
        }
        const RBMaterial *material = input->materials + index;
        RBGroup *group = groups + input->groups[index];
        const float *values = direction + index*6;
        RBVec linear = rb_direction(body->rot,values,body->gradient.linear,length);
        RBVec angular = rb_direction(body->rot,values+3,body->gradient.angular,angle);
        body->motion.linear = linear;
        body->motion.angular = angular;
        RBVec local = rb_transform(rb_transpose(body->rot),angular);
        group->curvature += material->mass*rb_dot(linear,linear) + rb_dot(rb_mul(material->inertia,local),local);
        group->slope -= dt2*(rb_dot(linear,body->gradient.linear)+rb_dot(angular,body->gradient.angular));
    }
    for (size_t idx=0; idx<manifold->size; idx++) {
        const RBContact *hit = manifold->hits + idx;
        if (rb_is_pgs_hit(hit, in_joint)) continue;
        for (int side=0; side<2; side++) {
            int index = side ? hit->second : hit->first;
            if (index<0 || !state[index].inverse) continue;
            RBState *body = state + index;
            RBVec arm = rb_transform(body->rot,side ? hit->arm_b : hit->arm_a);
            RBVec movement = rb_at(body->motion,arm);
            double normal = rb_dot(movement,hit->normal);
            double stiffness = hit->mass*(hit->first<0 ? 1 : 2);
            groups[input->groups[index]].curvature += stiffness*(6*normal*normal+rb_dot(movement,movement));
        }
    }
    for (int index=0; index<links; index++) {
        RBLink link = input->links[index];
        const RBJoint *joint = input->joints + index;
        RBState *parent = state + link.parent, *child = state + link.child;
        RBVec arm_a = rb_transform(parent->rot,joint->anchor_a);
        if (rb_stretch_enabled(joint)) {
            RBVec y = rb_transform(child->rot,rb_vec(0,1,0));
            RBVec r = rb_sub(child->pos,rb_add(parent->pos,arm_a));
            double l = rb_dot(r,y);
            RBVec dr = rb_sub(child->motion.linear,rb_at(parent->motion,arm_a));
            RBVec dy = rb_cross(child->motion.angular,y);
            double dl = rb_dot(dr,y) + rb_dot(r,dy);
            RBVec dq = rb_sub(rb_sub(dr,rb_scale(y,dl)),rb_scale(dy,l));
            groups[input->groups[link.child]].curvature += 6*rb_dot(dq,dq)/(parent->inverse+child->inverse)
                + (dt2*joint->stretch_stiffness + dt*joint->stretch_damping)*dl*dl;
            continue;
        }
        RBVec delta = rb_sub(rb_at(parent->motion,arm_a),
                             rb_at(child->motion,rb_transform(child->rot,joint->anchor_b)));
        groups[input->groups[link.child]].curvature += 6*rb_dot(delta,delta)/(parent->inverse+child->inverse);
    }
    for (int index=0; index<count; index++) {
        RBState *body = state + index;
        if (!body->inverse || (links > 0 && !in_joint[index])) continue;
        RBGroup *group = groups + input->groups[index];
        double factor = fmin(1,fmax(0,1.2*group->slope/fmax(1e-30,group->curvature)));
        RBVec linear = rb_scale(body->motion.linear,factor);
        RBVec angular = rb_limit(rb_scale(body->motion.angular,factor),.25);
        body->pos = rb_add(body->pos,linear);
        body->rot = rb_compose(rb_rotation(angular),body->rot);
        memmove(body->history+2,body->history,4*sizeof(RBMotion));
        body->history[0] = body->gradient;
        body->history[1].linear = rb_scale(linear,1/length);
        body->history[1].angular = rb_scale(angular,1/angle);
    }
}

static void rb_impact(RBInput *input, RBState *state, const RBContact *hit) {
    double speed = rb_speed(input,state,hit->second,hit->arm_b,hit->normal);
    if (hit->first>=0) speed -= rb_speed(input,state,hit->first,hit->arm_a,hit->normal);
    if (speed >= hit->rebound) return;
    double inverse = 1/hit->mass;
    RBVec response[2];
    for (int side=0; side<2; side++) {
        int index = side ? hit->second : hit->first;
        if (index < 0 || !state[index].inverse) continue;
        RBMat frame = state[index].rot;
        RBVec axis = rb_transform(rb_transpose(frame),rb_scale(hit->normal,side ? 1 : -1));
        RBVec moment = rb_cross(side ? hit->arm_b : hit->arm_a,axis);
        RBVec inertia = input->materials[index].inertia;
        RBVec angular = rb_vec(moment.x/inertia.x,moment.y/inertia.y,moment.z/inertia.z);
        inverse += rb_dot(moment,angular);
        response[side] = rb_transform(frame,angular);
    }
    double impulse = (hit->rebound-speed)/inverse;
    for (int side=0; side<2; side++) {
        int index = side ? hit->second : hit->first;
        if (index < 0 || !state[index].inverse) continue;
        double weight = state[index].inverse*(side ? impulse : -impulse);
        input->velocity[index] = rb_add(input->velocity[index],rb_scale(hit->normal,weight));
        input->omega[index] = rb_add(input->omega[index],rb_scale(response[side],impulse));
    }
}

typedef struct {
    RBVec ra, rb, t1, t2;
    double k_n, k_t1, k_t2;
    double jn, jt1, jt2;
    int active;
} RBPgsHit;

static inline RBMat rb_world_inv_I(double inverse, RBVec inertia, RBMat frame) {
    RBMat zero = {{{0,0,0},{0,0,0},{0,0,0}}};
    if (inverse <= 0.0) return zero;
    RBMat inv_diag = {{{1.0/inertia.x,0,0},{0,1.0/inertia.y,0},{0,0,1.0/inertia.z}}};
    return rb_compose(rb_compose(frame, inv_diag), rb_transpose(frame));
}

static int rb_pgs_free_step(int count, int links, int iterations, double dt, RBInput *input,
                            RBState *state, const RBManifold *manifold, const uint8_t *in_joint) {
    size_t nh = manifold->size;
    if (nh == 0) {
        if (links == 0) {
            for (int i = 0; i < count; ++i) {
                input->pos[i] = state[i].pos;
                input->rot[i] = state[i].rot;
            }
        }
        return 1;
    }
    RBMat *inv_I = (RBMat *)calloc((size_t)count, sizeof(RBMat));
    uint8_t *touched = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
    RBPgsHit *pgs = (RBPgsHit *)calloc(nh, sizeof(RBPgsHit));
    if (!inv_I || !touched || !pgs) {
        free(inv_I); free(touched); free(pgs);
        return 0;
    }
    for (int i = 0; i < count; ++i) {
        if (state[i].inverse > 0.0 && (links == 0 || !in_joint[i])) {
            inv_I[i] = rb_world_inv_I(state[i].inverse, input->materials[i].inertia, state[i].frame);
        }
    }
    int any_pgs = 0;
    for (size_t c = 0; c < nh; ++c) {
        const RBContact *hit = manifold->hits + c;
        if (links > 0 && !rb_is_pgs_hit(hit, in_joint)) continue;
        int fi = hit->first, se = hit->second;
        RBVec nrm = hit->normal;
        RBVec ra = (fi >= 0) ? rb_transform(state[fi].frame, hit->arm_a) : rb_vec(0,0,0);
        RBVec rb = rb_transform(state[se].frame, hit->arm_b);
        double inv_ma = (fi >= 0) ? state[fi].inverse : 0.0;
        double inv_mb = state[se].inverse;
        RBMat inv_Ia = (fi >= 0) ? inv_I[fi] : rb_world_inv_I(0.0, rb_vec(1,1,1), state[se].frame);
        RBMat inv_Ib = inv_I[se];
        RBVec ref = (fabs(nrm.x) < 0.9) ? rb_vec(1,0,0) : rb_vec(0,1,0);
        RBVec t1 = rb_cross(nrm, ref);
        double tl = rb_length(t1);
        t1 = (tl > 1e-12) ? rb_scale(t1, 1.0 / tl) : rb_vec(0,1,0);
        RBVec t2 = rb_cross(nrm, t1);
        RBVec rn_a = (fi >= 0) ? rb_cross(ra, nrm) : rb_vec(0,0,0), rn_b = rb_cross(rb, nrm);
        RBVec rt1_a = (fi >= 0) ? rb_cross(ra, t1) : rb_vec(0,0,0), rt1_b = rb_cross(rb, t1);
        RBVec rt2_a = (fi >= 0) ? rb_cross(ra, t2) : rb_vec(0,0,0), rt2_b = rb_cross(rb, t2);
        pgs[c].ra = ra; pgs[c].rb = rb; pgs[c].t1 = t1; pgs[c].t2 = t2;
        pgs[c].k_n  = inv_ma + inv_mb + rb_dot(rn_a,  rb_transform(inv_Ia, rn_a))  + rb_dot(rn_b,  rb_transform(inv_Ib, rn_b));
        pgs[c].k_t1 = inv_ma + inv_mb + rb_dot(rt1_a, rb_transform(inv_Ia, rt1_a)) + rb_dot(rt1_b, rb_transform(inv_Ib, rt1_b));
        pgs[c].k_t2 = inv_ma + inv_mb + rb_dot(rt2_a, rb_transform(inv_Ia, rt2_a)) + rb_dot(rt2_b, rb_transform(inv_Ib, rt2_b));
        pgs[c].active = 1;
        any_pgs = 1;
        if (inv_mb > 0.0) touched[se] = 1;
        if (fi >= 0 && inv_ma > 0.0) touched[fi] = 1;
    }
    if (any_pgs) {
        int vel_iters = iterations > 8 ? iterations : 8;
        for (int it = 0; it < vel_iters; ++it) {
            for (size_t c = 0; c < nh; ++c) {
                if (!pgs[c].active) continue;
                const RBContact *hit = manifold->hits + c;
                int fi = hit->first, se = hit->second;
                double inv_ma = (fi >= 0) ? state[fi].inverse : 0.0;
                double inv_mb = state[se].inverse;
                RBVec ra = pgs[c].ra, rb = pgs[c].rb, nrm = hit->normal;
                if (pgs[c].k_n > 1e-30) {
                    RBVec vb = rb_add(input->velocity[se], rb_cross(input->omega[se], rb));
                    RBVec va = (fi >= 0) ? rb_add(input->velocity[fi], rb_cross(input->omega[fi], ra)) : rb_vec(0,0,0);
                    double vn = rb_dot(rb_sub(vb, va), nrm);
                    double njn = fmax(0.0, pgs[c].jn + (hit->rebound - vn) / pgs[c].k_n);
                    double djn = njn - pgs[c].jn;
                    pgs[c].jn = njn;
                    if (djn != 0.0) {
                        RBVec P = rb_scale(nrm, djn);
                        if (inv_mb > 0.0) {
                            input->velocity[se] = rb_add(input->velocity[se], rb_scale(P, inv_mb));
                            input->omega[se] = rb_add(input->omega[se], rb_transform(inv_I[se], rb_cross(rb, P)));
                        }
                        if (fi >= 0 && inv_ma > 0.0) {
                            input->velocity[fi] = rb_sub(input->velocity[fi], rb_scale(P, inv_ma));
                            input->omega[fi] = rb_sub(input->omega[fi], rb_transform(inv_I[fi], rb_cross(ra, P)));
                        }
                    }
                }
                if (pgs[c].jn > 0.0 && hit->friction > 0.0) {
                    RBVec vb = rb_add(input->velocity[se], rb_cross(input->omega[se], rb));
                    RBVec va = (fi >= 0) ? rb_add(input->velocity[fi], rb_cross(input->omega[fi], ra)) : rb_vec(0,0,0);
                    RBVec vrel = rb_sub(vb, va);
                    double nt1 = pgs[c].jt1 + (pgs[c].k_t1 > 1e-30 ? -rb_dot(vrel, pgs[c].t1) / pgs[c].k_t1 : 0.0);
                    double nt2 = pgs[c].jt2 + (pgs[c].k_t2 > 1e-30 ? -rb_dot(vrel, pgs[c].t2) / pgs[c].k_t2 : 0.0);
                    double max_f = hit->friction * pgs[c].jn;
                    double mag = hypot(nt1, nt2);
                    if (mag > max_f && mag > 1e-30) {
                        double sc = max_f / mag;
                        nt1 *= sc; nt2 *= sc;
                    }
                    double djt1 = nt1 - pgs[c].jt1, djt2 = nt2 - pgs[c].jt2;
                    pgs[c].jt1 = nt1; pgs[c].jt2 = nt2;
                    if (djt1 != 0.0 || djt2 != 0.0) {
                        RBVec Pt = rb_add(rb_scale(pgs[c].t1, djt1), rb_scale(pgs[c].t2, djt2));
                        if (inv_mb > 0.0) {
                            input->velocity[se] = rb_add(input->velocity[se], rb_scale(Pt, inv_mb));
                            input->omega[se] = rb_add(input->omega[se], rb_transform(inv_I[se], rb_cross(rb, Pt)));
                        }
                        if (fi >= 0 && inv_ma > 0.0) {
                            input->velocity[fi] = rb_sub(input->velocity[fi], rb_scale(Pt, inv_ma));
                            input->omega[fi] = rb_sub(input->omega[fi], rb_transform(inv_I[fi], rb_cross(ra, Pt)));
                        }
                    }
                }
            }
        }
        for (int i = 0; i < count; ++i) {
            if (state[i].inverse > 0.0 && (links == 0 || !in_joint[i]) && touched[i]) {
                state[i].pos = rb_add(input->pos[i], rb_scale(input->velocity[i], dt));
                state[i].rot = rb_compose(rb_rotation(rb_scale(input->omega[i], dt)), input->rot[i]);
            }
        }
        int pos_iters = (iterations / 2) > 4 ? (iterations / 2) : 4;
        for (int it = 0; it < pos_iters; ++it) {
            for (size_t c = 0; c < nh; ++c) {
                if (!pgs[c].active) continue;
                const RBContact *hit = manifold->hits + c;
                int fi = hit->first, se = hit->second;
                RBVec rb_c = rb_transform(state[se].rot, hit->arm_b);
                RBVec pb = rb_add(state[se].pos, rb_c);
                RBVec ra_c = (fi >= 0) ? rb_transform(state[fi].rot, hit->arm_a) : rb_vec(0,0,0);
                RBVec pa = (fi >= 0) ? rb_add(state[fi].pos, ra_c) : hit->arm_a;
                double dep = hit->gap - rb_dot(rb_sub(pb, pa), hit->normal);
                if (dep <= 1e-6) continue;
                double inv_ma = (fi >= 0) ? state[fi].inverse : 0.0;
                double inv_mb = state[se].inverse;
                RBVec rn_a = (fi >= 0) ? rb_cross(ra_c, hit->normal) : rb_vec(0,0,0);
                RBVec rn_b = rb_cross(rb_c, hit->normal);
                double w_n = inv_ma + inv_mb +
                             (fi >= 0 ? rb_dot(rn_a, rb_transform(inv_I[fi], rn_a)) : 0.0) +
                             rb_dot(rn_b, rb_transform(inv_I[se], rn_b));
                if (w_n <= 1e-30) continue;
                RBVec P = rb_scale(hit->normal, 0.8 * dep / w_n);
                if (inv_mb > 0.0) {
                    state[se].pos = rb_add(state[se].pos, rb_scale(P, inv_mb));
                    state[se].rot = rb_compose(rb_rotation(rb_limit(rb_transform(inv_I[se], rb_cross(rb_c, P)), 0.25)), state[se].rot);
                }
                if (fi >= 0 && inv_ma > 0.0) {
                    state[fi].pos = rb_sub(state[fi].pos, rb_scale(P, inv_ma));
                    state[fi].rot = rb_compose(rb_rotation(rb_limit(rb_transform(inv_I[fi], rb_cross(ra_c, rb_scale(P, -1.0))), 0.25)), state[fi].rot);
                }
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        if (links == 0 || (state[i].inverse > 0.0 && !in_joint[i])) {
            input->pos[i] = state[i].pos;
            input->rot[i] = state[i].rot;
        }
    }
    free(inv_I); free(touched); free(pgs);
    return 1;
}

static void rb_finish(int count, int links, RBInput *input, RBState *state, const RBManifold *manifold,
                      const uint8_t *in_joint, RBRopeRow *rope, double dt) {
    for (int index=0; index<count; index++) {
        RBState *root = state + rb_island(state,index);
        double mass = input->materials[index].mass;
        root->anchored |= state[index].anchored;
        root->total_mass += mass;
        root->drift = rb_add(root->drift,rb_scale(rb_sub(state[index].pos,state[index].goal),mass));
    }
    for (int index=0; index<count; index++) {
        if (links > 0 && state[index].inverse > 0.0 && !in_joint[index]) continue;
        RBState *root = state + rb_island(state,index);
        if (!root->anchored && root->total_mass > 0) {
            state[index].pos = rb_sub(state[index].pos,rb_scale(root->drift,1/root->total_mass));
        }
    }
    for (int begin=0; rope && begin<links;) {
        if (input->links[begin].kind != RB_ROPE) { begin++; continue; }
        int end = begin+1;
        while (end<links && input->links[end].kind == RB_ROPE &&
               input->links[end].parent == input->links[end-1].child) end++;
        rb_rope_project(input,state,begin,end,rope);
        begin = end;
    }
    for (int index=0; index<links; index++) {
        RBLink link = input->links[index];
        const RBJoint *joint = input->joints + index;
        RBState *parent = state + link.parent, *child = state + link.child;
        RBMat relative = rb_compose(rb_transpose(parent->rot),child->rot);
        child->rot = rb_compose(parent->rot,rb_limited(relative,link,joint));
        RBVec arm_a = rb_transform(parent->rot,joint->anchor_a);
        if (rb_stretch_enabled(joint)) {
            RBVec anchor = rb_add(parent->pos,arm_a);
            RBVec y = rb_transform(child->rot,rb_vec(0,1,0));
            double length = rb_stretch_clamp(joint,rb_dot(rb_sub(child->pos,anchor),y));
            child->pos = rb_add(anchor,rb_scale(y,length));
        } else {
            child->pos = rb_sub(rb_add(parent->pos,arm_a),rb_transform(child->rot,joint->anchor_b));
        }
    }
    for (int index=0; index<count; index++) {
        RBState *body = state + index;
        if (links > 0 && body->inverse > 0.0 && !in_joint[index]) continue;
        if (body->inverse) {
            input->velocity[index] = rb_scale(rb_sub(body->pos,input->pos[index]),1/dt);
            RBMat delta = rb_compose(body->rot,rb_transpose(input->rot[index]));
            input->omega[index] = rb_scale(rb_rotvec(delta),1/dt);
        }
        input->pos[index] = body->pos;
        input->rot[index] = body->rot;
    }
    for (size_t idx=0; idx<manifold->size; idx++) {
        if (rb_is_pgs_hit(manifold->hits+idx, in_joint)) continue;
        rb_impact(input,state,manifold->hits+idx);
    }
}

NEDO_EXPORT int nedo_rigid_step_v3(int count, int links, int targets, int iterations, int precision,
                                 double dt, double ground, RBInput *input) {
    if (count <= 0 || count > 1000000 || dt <= 0 || !precision || precision != nedo_rigid_gpu_precision()) return -1;
    RBManifold manifold = {0};
    RBRopeRow *rope = NULL;
    for (int index=0; index<links; index++) {
        if (input->links[index].kind != RB_ROPE) continue;
        rope = (RBRopeRow *)malloc(links*sizeof(RBRopeRow));
        if (!rope) return -1;
        break;
    }
    uint8_t *in_joint = (uint8_t *)calloc((size_t)count, sizeof(uint8_t));
    RBState *state = (RBState *)calloc(count,sizeof(RBState));
    RBOrder *order = (RBOrder *)malloc(count*sizeof(RBOrder));
    RBVec *points = (RBVec *)malloc(input->slices[count].point*sizeof(RBVec));
    RBGroup *groups = (RBGroup *)malloc(count*sizeof(RBGroup));
    float *workspace = (float *)malloc((192 + (precision ? 48 : 432)*(size_t)count)*sizeof(float));
    int status = -1;
    if (in_joint && state && order && points && groups && workspace) {
        for (int idx=0; idx<links; idx++) {
            in_joint[input->links[idx].parent] = 1;
            in_joint[input->links[idx].child] = 1;
            state[input->links[idx].child].incoming_link = idx + 1;
        }
        int has_free_bodies = 0;
        float *output = workspace + 42*count;
        float *hidden = output + 192 + 6*count;
        double scales[2] = {input->log_scale[0], input->log_scale[1]};
        for (int index=0; index<count; index++) {
            RBState *body = state + index;
            double mass = input->materials[index].mass;
            body->island = index;
            body->anchored = mass == 0;
            body->inverse = mass ? 1/mass : 0;
            if (!mass) {
                input->velocity[index] = rb_vec(0,0,0);
                input->omega[index] = rb_vec(0,0,0);
            } else if (!in_joint[index]) {
                has_free_bodies = 1;
            }
            body->pos = mass ? rb_add(input->pos[index],rb_scale(input->velocity[index],dt)) : input->pos[index];
            body->rot = mass ? rb_compose(rb_rotation(rb_scale(input->omega[index],dt)),input->rot[index]) : input->rot[index];
            body->goal = body->pos;
            body->frame = body->rot;
            memcpy(body->history,input->history+index*6,sizeof(body->history));
        }
        for (int idx=0; idx<targets; idx++) {
            int id = input->targets[idx];
            RBState *body = state + id;
            body->goal = body->pos = input->target_pos[idx];
            body->frame = body->rot = input->target_rot[idx];
            input->velocity[id] = rb_scale(rb_sub(body->pos, input->pos[id]), 1.0 / dt);
            input->omega[id] = rb_scale(rb_rotvec(rb_compose(body->rot, rb_transpose(input->rot[id]))), 1.0 / dt);
        }
        for (int idx=0; idx<links; idx++) state[input->links[idx].child].anchored = 1;
        double reb_thresh = fmax(0.08, 20.0 * dt);
        if (!rb_collide(count,input,state,&manifold,points,order,ground,reb_thresh)) goto cleanup;
        if (links == 0) {
            if (!rb_pgs_free_step(count, 0, iterations, dt, input, state, &manifold, in_joint)) goto cleanup;
            status = 0;
            goto cleanup;
        }
        int active = links || manifold.size;
        for (int iteration=0; active && iteration<iterations; iteration++) {
            rb_forces(count,links,input,state,&manifold,in_joint,dt,1/(dt*dt));
            rb_features(count,links,input,state,groups,in_joint,precision,workspace);
            if (!rb_network(count,input,precision,iteration==0,workspace,output,hidden,scales)) goto cleanup;
            rb_update(count,links,input,state,&manifold,groups,in_joint,output+192,scales,dt,dt*dt);
        }
        if (!active || fabs(scales[0]-log(1e-4))>log(1e4) || fabs(scales[1]-log(1e-4))>log(1e4)) {
            memset(input->history,0,count*6*sizeof(RBMotion));
            input->log_scale[0] = input->log_scale[1] = log(1e-4);
        } else {
            for (int index=0; index<count; index++) {
                memcpy(input->history+6*index,state[index].history,6*sizeof(RBMotion));
            }
            memcpy(input->log_scale,scales,sizeof(scales));
        }
        if (has_free_bodies) {
            if (!rb_pgs_free_step(count, links, iterations, dt, input, state, &manifold, in_joint)) goto cleanup;
        }
        rb_finish(count,links,input,state,&manifold,in_joint,rope,dt);
        status = 0;
    }
cleanup:
    free(in_joint);
    free(rope);
    free(manifold.hits);
    free(state);
    free(order);
    free(points);
    free(groups);
    free(workspace);
    return status;
}
