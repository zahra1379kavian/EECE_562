"""Rotate the dressed SMPL-X body about the ankle axis and view forward sway obliquely."""

import json

import av
import numpy as np
import torch

from scenes import ANGLES, CASES, FPS, TIMES, lean, setup

setup()
from render_sway import DIST, F, H, SMPL, W, Meshes, rasterize_meshes, smplx, surface


def model():
    body = smplx.SMPLX(str(SMPL), use_pca=False, flat_hand_mean=True)
    pose = torch.zeros(1, 63)
    pose[0, 47], pose[0, 50] = -1.32, 1.32
    out = body(body_pose=pose)
    j = out.joints[0].numpy()
    ankle = j[7:9].mean(0)
    hip = j[1:3].mean(0)
    trunk = float(j[16:18, 1].mean() - hip[1])
    shin = float(np.linalg.norm(j[4] - j[7]))
    thigh = float(np.linalg.norm(j[1] - j[4]))
    share = float(np.clip((j[6, 1] - hip[1] - .12 * trunk) / (.65 * trunk), .05, .95))
    geometry = [shin, thigh, .38 * shin, .65 * trunk, float(j[3, 1] - hip[1]), share]
    pivot = torch.tensor(ankle, device='cuda')
    v = out.vertices[0].cuda()
    center = float((v[:, 1].max() + v[:, 1].min()) / 2)
    info = dict(lever=float(j[3, 1] - ankle[1]), lumbar_z=float(j[3, 2] - .08 - ankle[2]), geometry=geometry, center_y=center, azimuth=ANGLES)
    info.update(height=float(v[:, 1].max() - v[:, 1].min()), focal_px=float(F), distance_m=DIST, metres_per_pixel=DIST / (F * np.sin(np.radians(ANGLES))))
    return v - pivot, pivot, body.faces_tensor.cuda(), info


def render(v, pivot, faces, info, bg, x):
    angle = lean(x, info['lever'], info['lumbar_z']) * torch.clamp(v[:, 1] / .18, 0, 1)
    c, s = angle.cos(), angle.sin()
    y = c * v[:, 1] - s * v[:, 2] + pivot[1]
    z = s * v[:, 1] + c * v[:, 2]
    yaw = np.radians(ANGLES)
    horizontal = np.cos(yaw) * v[:, 0] - np.sin(yaw) * z
    depth = np.sin(yaw) * v[:, 0] + np.cos(yaw) * z
    pts = torch.stack([horizontal, y, depth], 1)
    normals = Meshes(verts=[pts], faces=[faces]).verts_normals_packed()
    d = DIST - depth
    ndc = torch.stack([horizontal * F / d * 2 / H, (y - info['center_y']) * F / d * 2 / H, d], 1)
    mesh = Meshes(verts=[ndc], faces=[faces])
    ids, _, bary, _ = rasterize_meshes(mesh, image_size=(2 * H, 2 * W), faces_per_pixel=1, perspective_correct=True, max_faces_per_bin=22000)
    ids = ids[0, :, :, 0]
    keep = ids >= 0
    vertices = faces[ids[keep]]
    weights = bary[0, :, :, 0][keep][:, :, None]
    tex = (weights * v[vertices]).sum(1) + pivot
    ns = (weights * normals[vertices]).sum(1)
    img = bg.clone()
    img[keep] = surface(tex, ns)
    return img.reshape(H, 2, W, 2, 3).mean((1, 3)).clamp(0, 255).byte().cpu().numpy()


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    args = model()
    info = args[-1]
    print(info, flush=True)
    rng = torch.Generator(device='cuda').manual_seed(184)
    y, x = torch.meshgrid(torch.arange(2 * H, device='cuda'), torch.arange(2 * W, device='cuda'), indexing='ij')
    wall = torch.tensor([217., 213., 204.], device='cuda')
    bg = wall + 13 * torch.randn((H // 3, W // 3, 1), device='cuda', generator=rng).repeat_interleave(6, 0).repeat_interleave(6, 1)
    bg[y > 1.68 * H] *= .73
    bg[(y > 1.64 * H) & (y < 1.68 * H)] *= .5
    bg *= (1 - .3 * torch.exp(-((x - W) / 210.) ** 2 - ((y - 1.86 * H) / 22.) ** 2))[:, :, None]
    for folder, a, f in CASES:
        if (folder / 'scene.json').exists():
            continue
        folder.mkdir(exist_ok=True)
        frames = {}
        with av.open(str(folder / 'input.mp4'), 'w') as out:
            stream = out.add_stream('libx264', rate=FPS)
            stream.width, stream.height, stream.pix_fmt = W, H, 'yuv420p'
            stream.options = dict(crf='18', threads='2', preset='veryfast')
            for shift in np.round(.001 * a * np.sin(2 * np.pi * f * TIMES), 10):
                if shift not in frames:
                    frames[shift] = render(*args, bg, shift)
                frame = av.VideoFrame.from_ndarray(frames[shift], format='rgb24')
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        (folder / 'scene.json').write_text(json.dumps(dict(**info, mm=a, hz=f), indent=2))
        print(folder.name, flush=True)


if __name__ == '__main__':
    main()
