import numpy as np
import torch
from scipy import ndimage

from text2motion.motion.geometry import (
    cont6d_to_matrix,
    qbetween_np,
    qinv_np,
    qmul_np,
    qrot_np,
)


def unit_np(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.sqrt((vectors**2).sum(axis=-1))[..., np.newaxis]


def face_across_np(joints: np.ndarray, face_joint_idx: tuple[int, ...]) -> np.ndarray:
    assert len(face_joint_idx) == 4
    l_hip, r_hip, sdr_r, sdr_l = face_joint_idx
    across1 = joints[:, r_hip] - joints[:, l_hip]
    across2 = joints[:, sdr_r] - joints[:, sdr_l]
    return unit_np(across1 + across2)


def facing_direction_np(across: np.ndarray, sigma_frames: float) -> np.ndarray:
    forward = np.cross(np.array([[0, 1, 0]]), across, axis=-1)
    if sigma_frames > 0:
        forward = ndimage.gaussian_filter1d(forward, sigma_frames, axis=0, mode="nearest")
    return unit_np(forward)


def root_quat_np(
    joints: np.ndarray, face_joint_idx: tuple[int, ...], sigma_frames: float
) -> np.ndarray:
    forward = facing_direction_np(face_across_np(joints, face_joint_idx), sigma_frames)
    target = np.array([[0, 0, 1]]).repeat(len(forward), axis=0)
    return qbetween_np(forward, target)


def chain_rotations_np(
    raw_offset_np: np.ndarray,
    chain: tuple[int, ...],
    joints: np.ndarray,
    root_quat: np.ndarray,
    quat_params: np.ndarray,
) -> None:
    R = root_quat
    for j in range(len(chain) - 1):
        u = raw_offset_np[chain[j + 1]][np.newaxis, ...].repeat(len(joints), axis=0)
        v = unit_np(joints[:, chain[j + 1]] - joints[:, chain[j]])
        rot_u_v = qbetween_np(u, v)

        R_loc = qmul_np(qinv_np(R), rot_u_v)

        quat_params[:, chain[j + 1], :] = R_loc
        R = qmul_np(R, R_loc)


class SkeletonOffsets:
    def __init__(self, offset: torch.Tensor, parents: list[int], device: str) -> None:
        self.device = device
        self._raw_offset = offset.clone().detach().to(device).float()
        self._offset = None
        self._parents = parents

    def njoints(self) -> int:
        return len(self._raw_offset)

    def offset(self) -> torch.Tensor | None:
        return self._offset

    def set_offset(self, offsets: torch.Tensor) -> None:
        self._offset = offsets.clone().detach().to(self.device).float()

    def get_offsets_joints_batch(self, joints: torch.Tensor) -> torch.Tensor:
        assert len(joints.shape) == 3
        _offsets = self._raw_offset.expand(joints.shape[0], -1, -1).clone()
        for i in range(1, self._raw_offset.shape[0]):
            _offsets[:, i] = (
                torch.norm(joints[:, i] - joints[:, self._parents[i]], p=2, dim=1)[:, None]
                * _offsets[:, i]
            )

        self._offset = _offsets.detach()
        return _offsets

    def get_offsets_joints(self, joints: torch.Tensor) -> torch.Tensor:
        assert len(joints.shape) == 2
        _offsets = self._raw_offset.clone()
        for i in range(1, self._raw_offset.shape[0]):
            _offsets[i] = torch.norm(joints[i] - joints[self._parents[i]], p=2, dim=0) * _offsets[i]

        self._offset = _offsets.detach()
        return _offsets

    def batch_offsets(self, skel_joints: torch.Tensor | None, batch: int) -> torch.Tensor:
        table = self._offset
        if table is not None and len(table.shape) == 2:
            return table.expand(batch, -1, -1)
        if skel_joints is None:
            raise ValueError("forward kinematics needs skeleton joints or a 2-D offset table")
        return self.get_offsets_joints_batch(skel_joints)


############################################################
#       Skeleton
############################################################
class Skeleton:
    def __init__(
        self, offset: torch.Tensor, kinematic_tree: tuple[tuple[int, ...], ...], device: str
    ) -> None:
        self.device = device
        self._raw_offset_np = offset.detach().cpu().numpy().copy()
        self._kinematic_tree = kinematic_tree
        self._parents = [0] * len(offset)
        self._parents[0] = -1
        for chain in self._kinematic_tree:
            for j in range(1, len(chain)):
                self._parents[chain[j]] = chain[j - 1]
        self.offsets = SkeletonOffsets(offset, self._parents, device)

    def kinematic_tree(self) -> tuple[tuple[int, ...], ...]:
        return self._kinematic_tree

    def parents(self) -> list[int]:
        return self._parents

    def inverse_kinematics_np(
        self,
        joints: np.ndarray,
        face_joint_idx: tuple[int, ...],
        facing_sigma_frames: float = 0.0,
    ) -> np.ndarray:
        root_quat = root_quat_np(joints, face_joint_idx, facing_sigma_frames)
        quat_params = np.zeros(joints.shape[:-1] + (4,))
        root_quat[0] = np.array([[1.0, 0.0, 0.0, 0.0]])
        quat_params[:, 0] = root_quat
        for chain in self._kinematic_tree:
            chain_rotations_np(self._raw_offset_np, chain, joints, root_quat, quat_params)

        return quat_params

    def forward_kinematics_np(
        self,
        quat_params: np.ndarray,
        root_pos: np.ndarray,
        skel_joints: np.ndarray | None = None,
        do_root_R: bool = True,
    ) -> np.ndarray:
        joint_tensor = None if skel_joints is None else torch.from_numpy(skel_joints)
        offsets = self.offsets.batch_offsets(joint_tensor, quat_params.shape[0]).numpy()
        joints = np.zeros(quat_params.shape[:-1] + (3,))
        joints[:, 0] = root_pos
        for chain in self._kinematic_tree:
            if do_root_R:
                R = quat_params[:, 0]
            else:
                R = np.array([[1.0, 0.0, 0.0, 0.0]]).repeat(len(quat_params), axis=0)
            for i in range(1, len(chain)):
                R = qmul_np(R, quat_params[:, chain[i]])
                offset_vec = offsets[:, chain[i]]
                joints[:, chain[i]] = qrot_np(R, offset_vec) + joints[:, chain[i - 1]]
        return joints

    def forward_kinematics_cont6d(
        self,
        cont6d_params: torch.Tensor,
        root_pos: torch.Tensor,
        skel_joints: torch.Tensor | None = None,
        do_root_R: bool = True,
    ) -> torch.Tensor:
        offsets = self.offsets.batch_offsets(skel_joints, cont6d_params.shape[0])
        joints = torch.zeros(cont6d_params.shape[:-1] + (3,)).to(cont6d_params.device)
        joints[..., 0, :] = root_pos
        for chain in self._kinematic_tree:
            if do_root_R:
                matR = cont6d_to_matrix(cont6d_params[:, 0])
            else:
                matR = (
                    torch.eye(3)
                    .expand((len(cont6d_params), -1, -1))
                    .detach()
                    .to(cont6d_params.device)
                )
            for i in range(1, len(chain)):
                matR = torch.matmul(matR, cont6d_to_matrix(cont6d_params[:, chain[i]]))
                offset_vec = offsets[:, chain[i]].unsqueeze(-1)
                joints[:, chain[i]] = (
                    torch.matmul(matR, offset_vec).squeeze(-1) + joints[:, chain[i - 1]]
                )
        return joints
