typedef struct {
    double mass;
    RBVec inertia;
    double radius, friction, bounce;
} RBMaterial;

typedef struct { int32_t point, edge, normal, skip; } RBSlice;
typedef struct { int32_t first, second; } RBEdge;

typedef struct {
    RBVec *pos;
    RBMat *rot;
    RBVec *velocity, *omega;
    RBMotion *history;
    double *log_scale;
    const RBMaterial *materials;
    const RBLink *links;
    const RBJoint *joints;
    const RBSlice *slices;
    const RBVec *points, *normals;
    const RBEdge *edges;
    const int32_t *skip, *groups, *rows, *neighbors;
    const float *const *weights;
    const int32_t *targets;
    const RBVec *target_pos;
    const RBMat *target_rot;
} RBInput;

typedef struct {
    RBVec pos, goal;
    RBMat rot, frame;
    double inverse;
    RBMotion gradient, motion, history[6];
    RBVec low, high;
    int island, anchored, incoming_link;
    RBVec drift;
    double total_mass;
} RBState;

typedef struct {
    int first, second;
    RBVec normal, arm_a, arm_b, previous;
    double gap, mass, friction, rebound;
} RBContact;

typedef struct {
    RBContact *hits;
    size_t size, capacity;
} RBManifold;

typedef struct { int index; double low; } RBOrder;

static int rb_order(const void *left, const void *right) {
    const RBOrder *first = (const RBOrder *)left, *second = (const RBOrder *)right;
    if (first->low == second->low) return first->index - second->index;
    return first->low < second->low ? -1 : 1;
}

static inline RBVec rb_min(RBVec lhs, RBVec rhs) {
    return rb_vec(fmin(lhs.x,rhs.x),fmin(lhs.y,rhs.y),fmin(lhs.z,rhs.z));
}

static inline RBVec rb_max(RBVec lhs, RBVec rhs) {
    return rb_vec(fmax(lhs.x,rhs.x),fmax(lhs.y,rhs.y),fmax(lhs.z,rhs.z));
}

static inline int rb_island(RBState *state, int index) {
    while (state[index].island != index) {
        state[index].island = state[state[index].island].island;
        index = state[index].island;
    }
    return index;
}

static inline double rb_speed(const RBInput *input, RBState *state, int index, RBVec anchor, RBVec normal) {
    RBVec arm = rb_transform(state[index].rot,anchor);
    return rb_dot(rb_add(input->velocity[index],rb_cross(input->omega[index],arm)),normal);
}

static int rb_contact(const RBInput *input, RBState *state, RBManifold *manifold,
                      int first, int second, RBVec point, RBVec normal, double gap, double reb_thresh) {
    if (manifold->size == manifold->capacity) {
        size_t capacity = 2*manifold->capacity + 64;
        RBContact *hits = (RBContact *)realloc(manifold->hits, capacity*sizeof(RBContact));
        if (!hits) return 0;
        manifold->hits = hits;
        manifold->capacity = capacity;
    }
    RBContact *hit = &manifold->hits[manifold->size++];
    hit->first = first;
    hit->second = second;
    hit->normal = normal;
    hit->gap = gap;
    RBState *right = &state[second];
    const RBMaterial *material = &input->materials[second];
    double bounce = material->bounce;
    hit->friction = material->friction;
    hit->arm_b = rb_transform(rb_transpose(right->rot),rb_sub(point,right->pos));
    hit->previous = rb_add(input->pos[second],rb_transform(input->rot[second],hit->arm_b));
    double speed = rb_speed(input,state,second,hit->arm_b,normal);
    if (first >= 0) {
        RBState *left = &state[first];
        hit->mass = 1/(left->inverse + right->inverse);
        hit->arm_a = rb_transform(rb_transpose(left->rot),rb_sub(point,left->pos));
        hit->previous = rb_sub(hit->previous,rb_add(input->pos[first],rb_transform(input->rot[first],hit->arm_a)));
        hit->friction = sqrt(hit->friction * input->materials[first].friction);
        bounce = fmax(bounce,input->materials[first].bounce);
        speed -= rb_speed(input,state,first,hit->arm_a,normal);
        int root = rb_island(state,first);
        state[rb_island(state,second)].island = root;
    } else {
        hit->mass = material->mass;
        hit->arm_a = point;
        hit->previous = rb_sub(hit->previous,point);
        right->anchored = 1;
    }
    hit->rebound = speed < -reb_thresh ? -speed*bounce : 0;
    return 1;
}

typedef struct {
    const RBVec *points;
    int count;
    double radius;
} RBConvex;

typedef struct {
    RBVec normal;
    double top, bottom;
} RBSeparation;

static inline int rb_axis(RBConvex lhs, RBConvex rhs, RBVec axis, RBSeparation *best) {
    double size = rb_length(axis);
    if (size <= 1e-10) return 1;
    axis = rb_scale(axis,1/size);
    double low_a = rb_dot(lhs.points[0],axis), high_a = low_a;
    double low_b = rb_dot(rhs.points[0],axis), high_b = low_b;
    for (int idx=1; idx<lhs.count; idx++) {
        double value = rb_dot(lhs.points[idx],axis);
        low_a = fmin(low_a,value);
        high_a = fmax(high_a,value);
    }
    for (int idx=1; idx<rhs.count; idx++) {
        double value = rb_dot(rhs.points[idx],axis);
        low_b = fmin(low_b,value);
        high_b = fmax(high_b,value);
    }
    double top = high_a, bottom = low_b;
    if (low_a-high_b > low_b-high_a) {
        top = -low_a;
        bottom = -high_b;
        axis = rb_scale(axis,-1);
    }
    top += lhs.radius;
    bottom -= rhs.radius;
    if (top <= bottom) return 0;
    if (top-bottom < best->top-best->bottom) {
        best->normal = axis;
        best->top = top;
        best->bottom = bottom;
    }
    return 1;
}

typedef struct { int count; RBVec low, high, sum; } RBSupport;

static RBSupport rb_face(RBConvex shape, RBVec normal, double height) {
    RBSupport face = {0};
    for (int idx=0; idx<shape.count; idx++) {
        RBVec point = shape.points[idx];
        if (rb_dot(point,normal) <= height-shape.radius-1e-6) continue;
        face.low = face.count ? rb_min(face.low,point) : point;
        face.high = face.count ? rb_max(face.high,point) : point;
        face.sum = rb_add(face.sum,point);
        face.count++;
    }
    return face;
}

static int rb_pair(const RBInput *input, RBState *state, RBManifold *manifold,
                   const RBVec *points, int first, int second, double reb_thresh) {
    const RBSlice *slices = input->slices;
    const RBSlice *left = slices + first, *right = slices + second;
    RBConvex lhs = {points + left->point, left[1].point-left->point, input->materials[first].radius};
    RBConvex rhs = {points + right->point, right[1].point-right->point, input->materials[second].radius};
    RBSeparation best = {{0,0,1},1e300,0};
    for (int side=0; side<2; side++) {
        int index = side ? second : first;
        const RBSlice *slice = slices + index;
        for (int idx=slice->normal; idx<slice[1].normal; idx++) {
            RBVec axis = rb_transform(state[index].rot,input->normals[idx]);
            if (!rb_axis(lhs,rhs,axis,&best)) return 1;
        }
    }
    for (int idx=left->edge; idx<left[1].edge; idx++) {
        RBEdge edge = input->edges[idx];
        RBVec axis = rb_sub(points[edge.second],points[edge.first]);
        for (int other=right->edge; other<right[1].edge; other++) {
            RBEdge segment = input->edges[other];
            RBVec direction = rb_sub(points[segment.second],points[segment.first]);
            if (!rb_axis(lhs,rhs,rb_cross(axis,direction),&best)) return 1;
        }
    }
    for (int side=0; side<2; side++) {
        RBConvex round_shape = side ? rhs : lhs, target = side ? lhs : rhs;
        const RBSlice *slice = side ? left : right;
        if (round_shape.radius == 0) continue;
        for (int idx=0; idx<round_shape.count; idx++) {
            RBVec point = round_shape.points[idx];
            for (int vertex=0; vertex<target.count; vertex++) {
                if (!rb_axis(lhs,rhs,rb_sub(point,target.points[vertex]),&best)) return 1;
            }
            for (int other=slice->edge; other<slice[1].edge; other++) {
                RBEdge edge = input->edges[other];
                RBVec offset = rb_sub(point,points[edge.first]);
                RBVec direction = rb_sub(points[edge.second],points[edge.first]);
                double factor = rb_dot(offset,direction)/fmax(1e-20,rb_dot(direction,direction));
                if (!rb_axis(lhs,rhs,rb_sub(offset,rb_scale(direction,factor)),&best)) return 1;
            }
        }
    }
    if (best.top == 1e300 && !rb_axis(lhs,rhs,best.normal,&best)) return 1;
    RBSupport face_a = rb_face(lhs,best.normal,best.top);
    RBSupport face_b = rb_face(rhs,rb_scale(best.normal,-1),-best.bottom);
    if (!face_a.count || !face_b.count) return 1;
    RBVec center;
    if (face_a.count < face_b.count) center = rb_scale(face_a.sum,1./face_a.count);
    else if (face_b.count < face_a.count) center = rb_scale(face_b.sum,1./face_b.count);
    else center = rb_scale(rb_add(rb_max(face_a.low,face_b.low),rb_min(face_a.high,face_b.high)),.5);
    center = rb_add(center,rb_scale(best.normal,(best.top + best.bottom)*.5-rb_dot(center,best.normal)));
    return rb_contact(input,state,manifold,first,second,center,best.normal,best.top-best.bottom,reb_thresh);
}

static int rb_collide(int count, const RBInput *input, RBState *state, RBManifold *manifold,
                      RBVec *points, RBOrder *order, double ground, double reb_thresh) {
    const RBSlice *slices = input->slices;
    RBVec up = rb_vec(0,0,1);
    for (int index=0; index<count; index++) {
        RBState *body = &state[index];
        double radius = input->materials[index].radius;
        int start = slices[index].point, end = slices[index+1].point;
        int link = body->incoming_link - 1;
        const RBJoint *stretch = link >= 0 ? input->joints + link : NULL;
        int sliding_cap = stretch && rb_stretch_enabled(stretch) && end-start == 2;
        double first_y = 0;
        if (sliding_cap) {
            const RBState *parent = &state[input->links[link].parent];
            RBVec anchor = rb_add(parent->pos,rb_transform(parent->rot,stretch->anchor_a));
            RBVec y = rb_transform(body->rot,rb_vec(0,1,0));
            double length = rb_stretch_clamp(stretch,rb_dot(rb_sub(body->pos,anchor),y));
            first_y = radius - fmax(length,2*radius);
        }
        RBVec low = rb_vec(1e300,1e300,1e300), high = rb_scale(low,-1);
        for (int idx=start; idx<end; idx++) {
            RBVec local = input->points[idx];
            if (sliding_cap && idx == start) local.y = first_y;
            points[idx] = rb_add(body->pos,rb_transform(body->rot,local));
            low = rb_min(low,points[idx]);
            high = rb_max(high,points[idx]);
        }
        RBVec extent = rb_vec(radius,radius,radius);
        body->low = rb_sub(low,extent);
        body->high = rb_add(high,extent);
        order[index].index = index;
        order[index].low = body->low.x;
        if (!body->inverse || body->low.z >= ground) continue;
        int active = 0;
        double minimum = 1e300, maximum = 0;
        RBVec sum = {0};
        for (int idx=start; idx<end; idx++) {
            double depth = ground + radius - points[idx].z;
            if (depth <= 0) continue;
            minimum = fmin(minimum,depth);
            maximum = fmax(maximum,depth);
            sum = rb_add(sum,points[idx]);
            active++;
        }
        if (active && maximum-minimum < 1e-7) {
            RBVec center = rb_sub(rb_scale(sum,1./active),rb_scale(up,radius));
            if (!rb_contact(input,state,manifold,-1,index,center,up,ground-center.z,reb_thresh)) return 0;
        } else {
            for (int idx=start; idx<end; idx++) {
                RBVec point = rb_sub(points[idx],rb_scale(up,radius));
                if (point.z < ground && !rb_contact(input,state,manifold,-1,index,point,up,ground-point.z,reb_thresh)) return 0;
            }
        }
    }
    qsort(order,count,sizeof(RBOrder),rb_order);
    for (int offset=0; offset<count; offset++) {
        int first = order[offset].index;
        const RBState *left = state + first;
        for (int other=offset+1; other<count && order[other].low <= left->high.x; other++) {
            int second = order[other].index;
            const RBState *right = state + second;
            if ((!left->inverse && !right->inverse) || left->low.y > right->high.y || left->high.y < right->low.y ||
                left->low.z > right->high.z || left->high.z < right->low.z) continue;
            int skip = 0;
            for (int idx=slices[first].skip; idx<slices[first+1].skip; idx++) {
                if (input->skip[idx] == second) { skip = 1; break; }
            }
            if (!skip && !rb_pair(input,state,manifold,points,first,second,reb_thresh)) return 0;
        }
    }
    return 1;
}
