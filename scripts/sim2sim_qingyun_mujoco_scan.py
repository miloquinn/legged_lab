from collections import deque
import numpy as np
import mujoco
import onnxruntime as ort

xml = "source/legged_lab/legged_lab/data/Robots/qingyun_z1_A_rev_1_0/mjcf/qingyun_z1_A_rev_1_0_free.xml"
onnx_path = "logs/rsl_rl/qingyun_z1_A_rev_1_0_amp/2026-05-18_22-52-00/exported_direct/policy_14998.onnx"

KEY_BODY_NAMES = [
    "lp_foot_roll_link",
    "rp_foot_roll_link",
    "lp_elbow_pitch_link",
    "rp_elbow_pitch_link",
    "lp_arm_roll_link",
    "rp_arm_roll_link",
]
WAIST_BODY_NAME = "p_waist_yaw_link"

CONTROL_DECIMATION = 10
BASE_Z = 0.60
ACTION_CLIP = 2.0
STEPS = 3000

# MuJoCo qpos/qvel order -> Isaac policy joint obs order
isaac_from_mj = np.array([
    4, 0, 8, 5, 1,
    15, 9, 6, 2, 16,
    10, 7, 3, 17, 11,
    18, 12, 19, 13, 20,
    14
], dtype=np.int64)

# Isaac policy action order -> MuJoCo actuator order
mj_from_isaac = np.array([
    1, 4, 8, 12, 0,
    3, 7, 11, 2, 6,
    10, 14, 16, 18, 20,
    5, 9, 13, 15, 17,
    19
], dtype=np.int64)

def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)

def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)

def quat_apply_inv(q, v):
    vq = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul(quat_mul(quat_conj(q), vq), q)[1:4]

def yaw_quat(q):
    w, x, y, z = q
    yaw = np.arctan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)

def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def root_local_rot_tan_norm_like_isaac(q):
    q_local = quat_mul(quat_conj(yaw_quat(q)), q)
    rot = quat_to_mat(q_local)
    return np.concatenate([rot[:, 0], rot[:, 2]], axis=0).astype(np.float32)

model = mujoco.MjModel.from_xml_path(xml)
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

waist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, WAIST_BODY_NAME)
key_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in KEY_BODY_NAMES]

default_joint_pos_mj = np.zeros(model.nu, dtype=np.float64)

kp = np.array([
    10, 10, 10, 10,
    10, 10, 10, 10,
    15,
    30, 30, 30, 30, 30, 30,
    30, 30, 30, 30, 30, 30,
], dtype=np.float64)

kd = np.array([
    0.7, 0.7, 0.7, 0.7,
    0.7, 0.7, 0.7, 0.7,
    1.0,
    3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
], dtype=np.float64)

effort_limit = np.array([
    7, 7, 4, 4,
    7, 7, 4, 4,
    17,
    27, 27, 27, 27, 27, 27,
    27, 27, 27, 27, 27, 27,
], dtype=np.float64)

def get_body_ang_vel_b(data, root_quat, mode):
    vel6 = np.zeros(6, dtype=np.float64)
    if mode == "world":
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, waist_id, vel6, 0)
        return quat_apply_inv(root_quat, vel6[0:3]).astype(np.float32)
    else:
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, waist_id, vel6, 1)
        return vel6[0:3].astype(np.float32)

def run_case(history_order, vel_mode, command_x, verbose=False):
    data = mujoco.MjData(model)

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    data.qpos[0:3] = np.array([0.0, 0.0, BASE_Z])
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qpos[7:7 + model.nu] = default_joint_pos_mj
    mujoco.mj_forward(model, data)

    command = np.array([command_x, 0.0, 0.0], dtype=np.float32)

    hist_base_ang = deque(maxlen=5)
    hist_root_rot = deque(maxlen=5)
    hist_command = deque(maxlen=5)
    hist_joint_pos = deque(maxlen=5)
    hist_joint_vel = deque(maxlen=5)
    hist_action = deque(maxlen=5)
    hist_key_pos = deque(maxlen=5)

    last_action_isaac = np.zeros(model.nu, dtype=np.float32)

    def get_terms():
        mujoco.mj_forward(model, data)

        root_quat = data.xquat[waist_id].copy()
        root_pos = data.xpos[waist_id].copy()

        base_ang_vel_b = get_body_ang_vel_b(data, root_quat, vel_mode)
        root_rot = root_local_rot_tan_norm_like_isaac(root_quat)

        joint_pos_mj = data.qpos[7:7 + model.nu].copy() - default_joint_pos_mj
        joint_vel_mj = data.qvel[6:6 + model.nu].copy()

        joint_pos_isaac = joint_pos_mj[isaac_from_mj].astype(np.float32)
        joint_vel_isaac = joint_vel_mj[isaac_from_mj].astype(np.float32)

        key_pos = []
        for bid in key_body_ids:
            rel_world = data.xpos[bid].copy() - root_pos
            key_pos.append(quat_apply_inv(root_quat, rel_world))
        key_pos = np.concatenate(key_pos).astype(np.float32)

        return (
            base_ang_vel_b,
            root_rot,
            command,
            joint_pos_isaac,
            joint_vel_isaac,
            last_action_isaac.copy(),
            key_pos,
        )

    def append_terms(terms):
        hist_base_ang.append(terms[0])
        hist_root_rot.append(terms[1])
        hist_command.append(terms[2])
        hist_joint_pos.append(terms[3])
        hist_joint_vel.append(terms[4])
        hist_action.append(terms[5])
        hist_key_pos.append(terms[6])

    first = get_terms()
    for _ in range(5):
        append_terms(first)

    def stack_hist(h):
        items = list(h)
        if history_order == "newest_first":
            items = items[::-1]
        return np.concatenate(items, axis=0)

    def build_obs():
        # 关键修复：Isaac 是按 observation term 拼 history，不是按整帧拼 history
        obs = np.concatenate([
            stack_hist(hist_base_ang),   # 15
            stack_hist(hist_root_rot),   # 30
            stack_hist(hist_command),    # 15
            stack_hist(hist_joint_pos),  # 105
            stack_hist(hist_joint_vel),  # 105
            stack_hist(hist_action),     # 105
            stack_hist(hist_key_pos),    # 90
        ]).astype(np.float32)

        if obs.shape[0] != 465:
            raise RuntimeError(f"obs dim wrong: {obs.shape[0]}")
        return obs

    action_isaac = np.zeros(model.nu, dtype=np.float32)
    target_mj = default_joint_pos_mj.copy()

    alive_step = 0
    min_z = 999.0
    max_x = -999.0

    for step in range(STEPS):
        if step % CONTROL_DECIMATION == 0:
            obs = build_obs()
            action_isaac = session.run(
                [output_name],
                {input_name: obs.reshape(1, -1)}
            )[0][0].astype(np.float32)

            action_isaac = np.clip(action_isaac, -ACTION_CLIP, ACTION_CLIP)

            # 关键修复：Isaac action 顺序 -> MuJoCo actuator 顺序
            action_mj = action_isaac[mj_from_isaac]
            target_mj = default_joint_pos_mj + 0.25 * action_mj.astype(np.float64)

        q = data.qpos[7:7 + model.nu]
        dq = data.qvel[6:6 + model.nu]

        tau = kp * (target_mj - q) - kd * dq
        tau = np.clip(tau, -effort_limit, effort_limit)

        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

        if step % CONTROL_DECIMATION == 0:
            last_action_isaac[:] = action_isaac
            append_terms(get_terms())

        z = float(data.qpos[2])
        x = float(data.qpos[0])

        min_z = min(min_z, z)
        max_x = max(max_x, x)

        if z > 0.35:
            alive_step = step

        if verbose and step % 200 == 0:
            print(
                "step", step,
                "base_z", round(z, 4),
                "base_x", round(x, 4),
                "ncon", data.ncon,
                "obs_norm", round(float(np.linalg.norm(build_obs())), 4),
                "act_norm", round(float(np.linalg.norm(action_isaac)), 4),
                "tau_norm", round(float(np.linalg.norm(tau)), 4),
            )

    return {
        "history_order": history_order,
        "vel_mode": vel_mode,
        "command_x": command_x,
        "alive_step": alive_step,
        "min_z": min_z,
        "max_x": max_x,
        "final_x": float(data.qpos[0]),
        "final_y": float(data.qpos[1]),
        "final_z": float(data.qpos[2]),
    }

print("model dt:", model.opt.timestep)
print("policy dt:", model.opt.timestep * CONTROL_DECIMATION)
print("waist_id:", waist_id)
print("key_body_ids:", key_body_ids)
print("scan term-major history + action mapping")

results = []

print("\nhistory\tvel_mode\tcmd_x\talive\tmin_z\tmax_x\tfinal_x\tfinal_z")
for history_order in ["oldest_first", "newest_first"]:
    for vel_mode in ["world", "local"]:
        for command_x in [0.6, -0.6]:
            r = run_case(history_order, vel_mode, command_x, verbose=False)
            results.append(r)
            print(
                f"{r['history_order']}\t{r['vel_mode']}\t{r['command_x']:+.1f}\t"
                f"{r['alive_step']}\t{r['min_z']:.4f}\t{r['max_x']:.4f}\t"
                f"{r['final_x']:.4f}\t{r['final_z']:.4f}"
            )

best = sorted(results, key=lambda r: r["alive_step"], reverse=True)[0]

print("\nbest:")
print(best)

print("\nrerun best verbose:")
run_case(best["history_order"], best["vel_mode"], best["command_x"], verbose=True)
