"""The smooth MANO surface for a pose of Dexonomy's rigid MANO hand (mean shape), for select_grasp_views.py."""
import numpy as np
from scipy.spatial.transform import Rotation

# Dexonomy's hand bodies in MANO joint order, and each one's parent in that list.
BONES = ["rh_palm", "index1x", "index2", "index3", "middle1x", "middle2", "middle3", "pinky1x", "pinky2",
         "pinky3", "ring1x", "ring2", "ring3", "thumb1z", "thumb2", "thumb3"]
PARENT = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
# MANO is open at the wrist; these faces close it without adding a vertex (manotorch get_mano_closed_faces,
# https://github.com/lixiny/manotorch/blob/master/manotorch/manolayer.py).
WRIST_FACES = [[92, 38, 122], [234, 92, 122], [239, 234, 122], [279, 239, 122], [215, 279, 122], [215, 122, 118],
               [215, 118, 117], [215, 117, 119], [215, 119, 120], [215, 120, 108], [215, 108, 79], [215, 79, 78],
               [215, 78, 121], [214, 215, 121]]


class ManoHand:
    def __init__(self, mano_file, env):
        """mano_file: MANO right-hand arrays (v_template, weights, posedirs, f, J_regressor). env: Dexonomy's
        MuJoCo_VisEnv of the same hand, whose forward_kinematics gives the body rotations and positions."""
        z = np.load(mano_file)
        self.template, self.weights, self.posedirs = z["v_template"], z["weights"], z["posedirs"]
        self.joints = z["J_regressor"] @ self.template
        self.skin_faces = z["f"].astype(np.int32)  # the 1538 MANO faces
        self.faces = np.concatenate([self.skin_faces, np.array(WRIST_FACES, np.int32)])
        self.face_body = np.array(BONES)[self.weights[self.faces].mean(1).argmax(1)]  # hand body of each face
        self.body_ids = [env.get_body_id(b) for b in BONES]
        flat = np.zeros(27)  # hand base at the origin (unit quaternion), all 20 joints at zero
        flat[3] = 1
        self.rest = env.forward_kinematics(flat)[0][self.body_ids].astype(np.float64)

    def rotations(self, xmat):
        """Each bone's rotation from the flat hand, in the world frame and relative to its parent."""
        world = xmat[self.body_ids].astype(np.float64) @ self.rest.transpose(0, 2, 1)
        local = np.stack([world[PARENT[i]].T @ world[i] for i in range(1, 16)])
        return world, local

    def vertices(self, xmat, xpos):
        """The 778 MANO vertices (m, Dexonomy's frame): MANO's pose corrections, then linear blend skinning."""
        world, local = self.rotations(xmat)
        v = self.template + self.posedirs @ (local - np.eye(3)).reshape(-1)
        moved = np.einsum("vk,kij,vkj->vi", self.weights, world, v[:, None, :] - self.joints[None])
        return moved + self.weights @ xpos[self.body_ids].astype(np.float64)

    def pose(self, xmat, xpos):
        """MANO parameters of the same pose: 48 axis-angle values (wrist, then 15 joints; flat hand = zeros) and
        the translation, as smplx / manotorch take them with flat_hand_mean."""
        world, local = self.rotations(xmat)
        pose = Rotation.from_matrix(np.concatenate([world[:1], local])).as_rotvec().reshape(-1)
        return pose, xpos[self.body_ids[0]].astype(np.float64) - self.joints[0]
