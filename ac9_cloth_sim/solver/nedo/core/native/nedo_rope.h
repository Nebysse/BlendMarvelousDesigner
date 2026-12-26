typedef struct {
    RBMat inverse, coupling;
    RBVec rhs, arm_a, arm_b;
} RBRopeRow;

static inline RBMat rb_skew(RBVec arm) {
    RBMat result = {{{0,-arm.z,arm.y},{arm.z,0,-arm.x},{-arm.y,arm.x,0}}};
    return result;
}

static inline RBMat rb_matrix_sub(RBMat left, RBMat right) {
    for (int row=0; row<3; row++) left.row[row] = rb_sub(left.row[row],right.row[row]);
    return left;
}

static inline RBMat rb_diagonal(RBVec diagonal) {
    RBMat result = {{{diagonal.x,0,0},{0,diagonal.y,0},{0,0,diagonal.z}}};
    return result;
}

static inline RBMat rb_world_inverse(const RBInput *input, const RBState *state, int index) {
    if (!state[index].inverse) return rb_diagonal(rb_vec(0,0,0));
    RBVec inertia = input->materials[index].inertia;
    RBMat frame = state[index].rot;
    RBMat local = rb_diagonal(rb_vec(1/inertia.x,1/inertia.y,1/inertia.z));
    return rb_compose(rb_compose(frame,local),rb_transpose(frame));
}

static inline RBMat rb_symmetric_inverse(RBMat matrix) {
    RBMat result;
    result.row[0] = rb_cross(matrix.row[1],matrix.row[2]);
    result.row[1] = rb_cross(matrix.row[2],matrix.row[0]);
    result.row[2] = rb_cross(matrix.row[0],matrix.row[1]);
    double determinant = rb_dot(matrix.row[0],result.row[0]);
    if (determinant <= 1e-30) return rb_diagonal(rb_vec(0,0,0));
    for (int row=0; row<3; row++) result.row[row] = rb_scale(result.row[row],1/determinant);
    return result;
}

static inline RBMat rb_response(double inverse, RBMat tensor, RBVec arm, RBVec source) {
    RBMat translation = rb_diagonal(rb_vec(inverse,inverse,inverse));
    return rb_matrix_sub(translation,rb_compose(rb_skew(arm),rb_compose(tensor,rb_skew(source))));
}

static void rb_rope_project(const RBInput *input, RBState *state, int begin, int end, RBRopeRow *rows) {
    for (int pass=0; pass<2; pass++) {
        double largest = 0;
        RBMat inertia_a = rb_world_inverse(input,state,input->links[begin].parent);
        for (int index=begin; index<end; index++) {
            RBLink link = input->links[index];
            const RBJoint *joint = input->joints + index;
            RBState *parent = state + link.parent, *child = state + link.child;
            RBRopeRow *row = rows + index;
            RBMat inertia_b = rb_world_inverse(input,state,link.child);
            row->arm_a = rb_transform(parent->rot,joint->anchor_a);
            row->arm_b = rb_transform(child->rot,joint->anchor_b);
            row->rhs = rb_sub(rb_add(parent->pos,row->arm_a),rb_add(child->pos,row->arm_b));
            largest = fmax(largest,rb_dot(row->rhs,row->rhs));
            RBMat diagonal = rb_response(parent->inverse,inertia_a,row->arm_a,row->arm_a);
            RBMat other = rb_response(child->inverse,inertia_b,row->arm_b,row->arm_b);
            for (int axis=0; axis<3; axis++) diagonal.row[axis] = rb_add(diagonal.row[axis],other.row[axis]);
            if (index > begin) {
                RBRopeRow *previous = row-1;
                RBMat off = rb_response(parent->inverse,inertia_a,row->arm_a,previous->arm_b);
                row->coupling = rb_compose(off,previous->inverse);
                diagonal = rb_matrix_sub(diagonal,rb_compose(row->coupling,rb_transpose(off)));
                row->rhs = rb_add(row->rhs,rb_transform(row->coupling,previous->rhs));
            }
            row->inverse = rb_symmetric_inverse(diagonal);
            inertia_a = inertia_b;
        }
        if (largest < 1e-20) break;
        RBVec next = {0};
        for (int index=end-1; index>=begin; index--) {
            RBRopeRow *row = rows + index;
            RBVec impulse = rb_transform(row->inverse,row->rhs);
            if (index+1 < end) {
                impulse = rb_add(impulse,rb_transform(rb_transpose(row[1].coupling),next));
            }
            RBLink link = input->links[index];
            RBState *child = state + link.child;
            RBVec force = rb_sub(impulse,next);
            RBVec torque = rb_cross(row->arm_b,impulse);
            if (index+1 < end) torque = rb_sub(torque,rb_cross(row[1].arm_a,next));
            RBVec turn = rb_transform(rb_world_inverse(input,state,link.child),torque);
            child->pos = rb_add(child->pos,rb_scale(force,child->inverse));
            child->rot = rb_compose(rb_rotation(rb_limit(turn,.5)),child->rot);
            next = impulse;
        }
    }
}
