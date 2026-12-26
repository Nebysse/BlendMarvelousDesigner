typedef struct { double x, y, z; } RBVec;
typedef struct { RBVec row[3]; } RBMat;
typedef struct { RBVec linear, angular; } RBMotion;

static inline RBVec rb_vec(double x, double y, double z) {
    RBVec result = {x,y,z};
    return result;
}

static inline RBVec rb_add(RBVec lhs, RBVec rhs) {
    return rb_vec(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z);
}

static inline RBVec rb_sub(RBVec lhs, RBVec rhs) {
    return rb_vec(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z);
}

static inline RBVec rb_mul(RBVec lhs, RBVec rhs) {
    return rb_vec(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z);
}

static inline RBVec rb_scale(RBVec value, double factor) {
    return rb_vec(value.x*factor, value.y*factor, value.z*factor);
}

static inline double rb_dot(RBVec lhs, RBVec rhs) {
    return lhs.x*rhs.x + lhs.y*rhs.y + lhs.z*rhs.z;
}

static inline RBVec rb_cross(RBVec lhs, RBVec rhs) {
    return rb_vec(lhs.y*rhs.z - lhs.z*rhs.y, lhs.z*rhs.x - lhs.x*rhs.z, lhs.x*rhs.y - lhs.y*rhs.x);
}

static inline double rb_length(RBVec value) {
    return sqrt(rb_dot(value,value));
}

static inline RBVec rb_limit(RBVec value, double bound) {
    double size = rb_length(value);
    return size > bound ? rb_scale(value, bound / size) : value;
}

static inline RBVec rb_transform(RBMat frame, RBVec vector) {
    return rb_vec(rb_dot(frame.row[0],vector),rb_dot(frame.row[1],vector),rb_dot(frame.row[2],vector));
}

static inline RBMat rb_transpose(RBMat frame) {
    RBVec *rows = frame.row;
    RBMat result = {{{rows[0].x,rows[1].x,rows[2].x},
                     {rows[0].y,rows[1].y,rows[2].y},
                     {rows[0].z,rows[1].z,rows[2].z}}};
    return result;
}

static inline RBMat rb_compose(RBMat lhs, RBMat rhs) {
    RBMat transposed = rb_transpose(rhs), result;
    for (int row=0; row<3; row++) result.row[row] = rb_transform(transposed,lhs.row[row]);
    return result;
}

static inline RBMat rb_rotation(RBVec vector) {
    double angle = rb_length(vector);
    if (angle < 1e-14) {
        RBMat identity = {{{1,0,0},{0,1,0},{0,0,1}}};
        return identity;
    }
    RBVec axis = rb_scale(vector,1/angle);
    double sine = sin(angle), cosine = cos(angle), delta = 1-cosine;
    double xx = axis.x, yy = axis.y, zz = axis.z;
    RBMat result = {{{cosine+xx*xx*delta, xx*yy*delta-zz*sine, xx*zz*delta+yy*sine},
                     {yy*xx*delta+zz*sine, cosine+yy*yy*delta, yy*zz*delta-xx*sine},
                     {zz*xx*delta-yy*sine, zz*yy*delta+xx*sine, cosine+zz*zz*delta}}};
    return result;
}

static inline RBVec rb_rotvec(RBMat frame) {
    RBVec *rows = frame.row;
    RBVec vector = rb_vec(rows[2].y-rows[1].z, rows[0].z-rows[2].x, rows[1].x-rows[0].y);
    double size = rb_length(vector), cosine = rows[0].x+rows[1].y+rows[2].z-1;
    if (cosine < -1.99999999) {
        int best = rows[0].x >= rows[1].y ? 0 : 1;
        if (rows[2].z > fmax(rows[0].x,rows[1].y)) best=2;
        RBVec axis = rb_add(rows[best],rb_transpose(frame).row[best]);
        axis = rb_add(axis,rb_vec(2*(best==0),2*(best==1),2*(best==2)));
        return rb_scale(axis,(rb_dot(axis,vector)<0 ? -1 : 1)*atan2(size,cosine)/rb_length(axis));
    }
    return rb_scale(vector, size < 1e-12 ? .5 : atan2(size,cosine)/size);
}

enum { RB_BALL, RB_HINGE, RB_FIXED, RB_ROPE };

typedef struct {
    int32_t parent, child, kind, axis;
} RBLink;

typedef struct {
    RBVec anchor_a, anchor_b;
    RBMat rest;
    double stiffness, swing, twist;
    double stretch_stiffness, stretch_damping, min_stretch, max_stretch;
} RBJoint;

static inline int rb_stretch_enabled(const RBJoint *joint) {
    return joint->stretch_stiffness > 0;
}

static inline double rb_stretch_rest(const RBJoint *joint) {
    return -joint->anchor_b.y;
}

static inline double rb_stretch_clamp(const RBJoint *joint, double length) {
    double rest = rb_stretch_rest(joint);
    double low = rest*fmin(joint->min_stretch,joint->max_stretch);
    double high = rest*fmax(joint->min_stretch,joint->max_stretch);
    return fmax(low,fmin(high,length));
}

static RBMat rb_limited(RBMat relative, RBLink link, const RBJoint *joint) {
    if (link.kind == RB_FIXED) return joint->rest;
    RBMat delta = rb_compose(rb_transpose(joint->rest),relative);
    int axis = link.kind == RB_HINGE ? link.axis : 1;
    RBVec unit = rb_vec(axis==0,axis==1,axis==2);
    RBVec *rows = delta.row;
    double angle = axis == 0 ? atan2(rows[2].y-rows[1].z,rows[1].y+rows[2].z)
                 : axis == 1 ? atan2(rows[0].z-rows[2].x,rows[2].z+rows[0].x)
                             : atan2(rows[1].x-rows[0].y,rows[0].x+rows[1].y);
    double bound = link.kind == RB_HINGE ? joint->swing : joint->twist;
    RBMat twist = rb_rotation(rb_scale(unit,fmax(-bound,fmin(bound,angle))));
    RBMat base = joint->rest;
    if (link.kind != RB_HINGE) {
        RBVec swing = rb_rotvec(rb_compose(delta,rb_rotation(rb_scale(unit,-angle))));
        base = rb_compose(base, rb_rotation(rb_limit(swing,joint->swing)));
    }
    return rb_compose(base,twist);
}
