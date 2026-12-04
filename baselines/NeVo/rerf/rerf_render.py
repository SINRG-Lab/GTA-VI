import argparse
import json
import itertools
import os
import sys
import torch

from tqdm import tqdm, trange
import cv2
import mmcv
import imageio
from PIL import Image
import numpy as np
import math
from lib import utils, dvgo, dvgo_video
from run import seed_everything,load_everything_frame

from codec.frame_decoder import decode_frame, install_decoded_frame

def rodrigues_rotation_matrix(axis, theta):
    axis = np.asarray(axis)
    theta = np.asarray(theta)
    axis = axis / math.sqrt(np.dot(axis, axis))
    a = math.cos(theta / 2.0)
    b, c, d = -axis * math.sin(theta / 2.0)
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
    return np.array([[aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
                     [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
                     [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]])

def list_type(string):
    my_list=string.split(',')
    return [int(x) for x in my_list]


def projected_volume_window(corners, camera_to_world, K, width, height):
    """Native pixels covering the volume. Rays outside this rectangle miss the AABB."""
    camera = np.linalg.solve(camera_to_world[:3, :3],
                             (corners - camera_to_world[:3, 3]).T).T
    if np.any(camera[:, 2] <= 0):
        return (0, 0, width, height)
    pixels = camera @ K.T
    xy = pixels[:, :2] / pixels[:, 2:3]
    lo = np.maximum(0, np.floor(xy.min(axis=0)).astype(int) - 2)
    hi = np.minimum((width, height), np.ceil(xy.max(axis=0)).astype(int) + 2)
    if np.any(hi <= lo):
        return (0, 0, width, height)
    return (*lo, *hi)


@torch.no_grad()
def render_viewpoints_frames(model, cfg,render_poses, HW, Ks, frame_ids,ndc, render_kwargs,
                      gt_imgs=None, savedir=None, render_factor=0,
                      eval_ssim=False, eval_lpips_alex=False, eval_lpips_vgg=False,
                      model_callback=None, save_rgba=False, retain_results=True, volume_corners=None, scene_depths=None, scene_depth_scale=1.):
    '''Render images for the given viewpoints; run evaluation if gt given.
    '''
    assert len(render_poses) == len(HW) and len(HW) == len(Ks)

    if render_factor != 0:
        HW = np.copy(HW)
        Ks = np.copy(Ks)
        HW //= render_factor
        Ks[:, :2, :3] //= render_factor

    rgbs = []
    depths = []
    psnrs = []
    ssims = []
    lpips_alex = []
    lpips_vgg = []

    if model_callback is None:
        model_callback = lambda x, y, z: (x, y)


    for i, c2w in enumerate(tqdm(render_poses)):

        model, render_kwargs = model_callback(model, render_kwargs, frame_ids[i])

        H, W = HW[i]
        K = Ks[i]
        full_h, full_w = H, W
        if volume_corners is not None:
            x, y, right, bottom = projected_volume_window(
                volume_corners, c2w.cpu().numpy(), K.cpu().numpy(), int(W), int(H))
            H, W = bottom - y, right - x
            K = K.clone()
            K[0, 2] -= x
            K[1, 2] -= y
        rays_o, rays_d, viewdirs = dvgo.get_rays_of_a_view(
            H, W, K, c2w, ndc, inverse_y=render_kwargs['inverse_y'],
            flip_x=cfg.data.flip_x, flip_y=cfg.data.flip_y)
        keys = ['rgb_marched', 'depth', 'rgb_marched_raw', 'alphainv_last']
        rays_o = rays_o.flatten(0, -2).cuda()
        rays_d = rays_d.flatten(0, -2).cuda()
        viewdirs = viewdirs.flatten(0, -2).cuda()

        scene_limit = None
        if scene_depths is not None:
            depth_map = np.load(scene_depths[i], mmap_mode="r")
            if depth_map.shape != (int(full_h), int(full_w)):
                raise ValueError("Scene depth dimensions differ from the rendered view")
            if volume_corners is not None:
                depth_map = depth_map[y:bottom, x:right]
            scene_limit = torch.from_numpy(np.array(depth_map)).cuda().reshape(-1) * scene_depth_scale

        render_result_chunks = [
            {k: v for k, v in model(ro, rd, vd, scene_depth_limit=limit, **render_kwargs).items() if k in keys}
            for ro, rd, vd, limit in zip(rays_o.split(8192*64), rays_d.split(8192*64), viewdirs.split(8192*64),
                scene_limit.split(8192*64) if scene_limit is not None else [None]*len(rays_o.split(8192*64)))
        ]

        render_result = {
            k: torch.cat([ret[k] for ret in render_result_chunks]).reshape(H, W, -1)
            for k in render_result_chunks[0].keys()
        }
        rgb = render_result['rgb_marched'].cpu().numpy()
        depth = render_result['depth'].cpu().numpy()

        if retain_results:
            rgbs.append(rgb)
            depths.append(depth)

        if savedir is not None:
            print(f'Writing images to {savedir}')
            if save_rgba:
                alpha = 1.0 - render_result['alphainv_last'].cpu().numpy()[..., 0]
                foreground = np.zeros_like(rgb)
                visible = alpha > 1e-5
                background = float(render_kwargs['bg'])
                foreground[visible] = ((rgb[visible]
                                        - background * (1.0 - alpha[visible, None]))
                                       / alpha[visible, None])
                rgba8 = np.concatenate([
                    utils.to8b(np.clip(foreground, 0.0, 1.0)),
                    utils.to8b(np.clip(alpha, 0.0, 1.0))[..., None],
                ], axis=-1)
                filename = os.path.join(savedir, '{:05d}.png'.format(i))
                if volume_corners is None:
                    imageio.imwrite(filename, rgba8)
                else:
                    image = Image.new('RGBA', (int(full_w), int(full_h)))
                    image.paste(Image.fromarray(rgba8), (int(x), int(y)))
                    image.save(filename, compress_level=1)
            else:
                rgb8 = utils.to8b(rgb)
                filename = os.path.join(savedir, '{:03d}.jpg'.format(i))
                imageio.imwrite(filename, rgb8)
                depth8 = utils.to8b(1 - depth / np.max(depth))
                filename = os.path.join(savedir, '{:03d}_depth.jpg'.format(i))
                imageio.imwrite(filename, depth8)

        if gt_imgs is not None and render_factor == 0:
            p = -10. * np.log10(np.mean(np.square(rgb - gt_imgs[i])))
            psnrs.append(p)
            if eval_ssim:
                ssims.append(utils.rgb_ssim(rgb, gt_imgs[i], max_val=1))
            if eval_lpips_alex:
                lpips_alex.append(utils.rgb_lpips(rgb, gt_imgs[i], net_name='alex', device=c2w.device))
            if eval_lpips_vgg:
                lpips_vgg.append(utils.rgb_lpips(rgb, gt_imgs[i], net_name='vgg', device=c2w.device))

    if len(psnrs):
        print('Testing psnr', np.mean(psnrs), '(avg)')
        if eval_ssim: print('Testing ssim', np.mean(ssims), '(avg)')
        if eval_lpips_vgg: print('Testing lpips (vgg)', np.mean(lpips_vgg), '(avg)')
        if eval_lpips_alex: print('Testing lpips (alex)', np.mean(lpips_alex), '(avg)')

    rgbs = np.array(rgbs)
    depths = np.array(depths)

    return rgbs, depths


def config_parser():
    '''Define command line arguments
    '''

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', required=True,
                        help='config file path')
    parser.add_argument("--seed", type=int, default=777,
                        help='Random seed')

    parser.add_argument("--compression_path", type=str, default='', help='path to the folder stored compressed files')
    parser.add_argument("--pca", action='store_true', help='Whether to use pca to compress')
    parser.add_argument('--pca_chs', type=list_type, help='Determine the channels to be used for each component of PCA',
                        default='7,13')

    parser.add_argument("--render_start_frame", type=int, default=0, help='start frame')
    parser.add_argument("--render_360", type=int, default=-1, help='total num of frames to render')
    parser.add_argument("--render_views", type=int, default=1,
                        help='evenly spaced yaw views rendered for every decoded frame')
    parser.add_argument("--output_dir", type=str, default='',
                        help='optional render directory instead of cfg.basedir/cfg.expname')
    parser.add_argument("--pose_file", type=str, default='',
                        help='Quest Open3D pose-replay request JSON')

    parser.add_argument("--group_size", type=int, default=-1,
                       help='key frame cover how many frames')
    parser.add_argument("--frame_num", type=int, default=20000,
                        help='frame_num')

    parser.add_argument('--fp16', action='store_true')

    return parser


parser = config_parser()
args = parser.parse_args()
cfg = mmcv.Config.fromfile(args.config)

voxel_size=cfg.voxel_size


# init enviroment
if torch.cuda.is_available():
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
seed_everything(args)

file_path=args.compression_path
os.makedirs(os.path.join(cfg.basedir, cfg.expname), exist_ok=True)

frame_id = args.render_start_frame
camera_path = os.path.join(cfg.data.datadir, 'fixed_render_cameras.npz')
if os.path.isfile(camera_path):
    # Fixed-rig playback packages retain calibrated rays and clipping planes.
    with np.load(camera_path, allow_pickle=False) as cameras:
        data_dict = {key: cameras[key] for key in ('poses', 'HW', 'Ks', 'i_train')}
        data_dict.update(near=float(cameras['near']), far=float(cameras['far']))
else:
    data_dict = load_everything_frame(args=args, cfg=cfg, frame_id=frame_id, only_current=True)

model = dvgo_video.DirectVoxGO_Video()
model.current_frame_id = frame_id
if os.path.exists( os.path.join(args.compression_path, f'rgb_net.tar')):
    last_ckpt_path = os.path.join(args.compression_path, f'rgb_net.tar')
else:
    last_ckpt_path = os.path.join(cfg.basedir, cfg.expname, f'rgb_net.tar')

ckpt = torch.load(last_ckpt_path)
model.load_rgb_net_mmap(cfg,ckpt)

jsonfile = os.path.join(file_path, f'model_kwargs.json')
with open(jsonfile) as f:
    model_kwargs = json.load(f)

model_kwargs['rgbnet'] = model.rgbnet
dvgo_model=dvgo.DirectVoxGO(**model_kwargs)

def mmap_decode():
    previous = None
    start = args.render_start_frame
    while start > 0 and os.path.isfile(os.path.join(file_path, f'deform_{start}.npy')):
        start -= 1
    for index in range(start, cfg.frame_num):
        previous, _, _ = decode_frame(file_path, index, previous, model_kwargs, device, voxel_size)
        if index >= args.render_start_frame:
            yield previous

mmap_iter=mmap_decode()
model_receive=next(mmap_iter)
dvgo_model.density=torch.nn.Parameter(model_receive[:,:1])
dvgo_model.k0.k0=torch.nn.Parameter(model_receive[:,1:])
dvgo_model.k0.eval()

stepsize = cfg.fine_model_and_render.stepsize
render_viewpoints_kwargs = {
    'model': dvgo_model,
    'ndc': cfg.data.ndc,
    'render_kwargs': {
        'near': data_dict['near'],
        'far': data_dict['far'],
        'bg': 1 if cfg.data.white_bkgd else 0,
        'stepsize': stepsize,
        'inverse_y': cfg.data.inverse_y,
        'flip_x': cfg.data.flip_x,
        'flip_y': cfg.data.flip_y,
        'render_depth': True,
        'frame_ids': frame_id
    },
}


def sequential_callback():
    decoded_frame = [args.render_start_frame]

    def callback(model, render_kwargs, requested_frame):
        if requested_frame < decoded_frame[0]:
            raise ValueError('pose requests must be sorted by source frame')
        while decoded_frame[0] < requested_frame:
            install_decoded_frame(model, next(mmap_iter), model_kwargs)
            decoded_frame[0] += 1
        return model, render_kwargs

    return callback


if args.pose_file:
    with open(args.pose_file, 'r') as handle:
        pose_payload = json.load(handle)
    if pose_payload.get('format') != 'vs4d-nevo-quest-pose-replay':
        raise ValueError('unsupported NeVo Quest pose replay file')
    requests = pose_payload.get('requests') or []
    if not requests:
        raise ValueError('NeVo Quest pose replay contains no requests')
    source_frames = [int(value['sourceFrame']) for value in requests]
    if source_frames != sorted(source_frames):
        raise ValueError('NeVo Quest pose requests must be sorted by sourceFrame')
    with open(os.path.join(cfg.data['datadir'], 'nevo_corpus.json'), 'r') as handle:
        corpus = json.load(handle)
    world_center = np.asarray(corpus['world_centre'], dtype=np.float64)
    world_scale = float(corpus['world_scale'])
    if any('sceneDepthPath' in value for value in requests):
        render_viewpoints_kwargs.update(scene_depths=[v['sceneDepthPath'] for v in requests],
                                        scene_depth_scale=world_scale)
    target_width = int(pose_payload['width'])
    target_height = int(pose_payload['height'])
    sTs, sKs, HWs = [], [], []
    for value in requests:
        viewpoint = value['viewpoint']
        source_intrinsic = viewpoint['intrinsic']
        intrinsic = np.asarray(source_intrinsic['intrinsic_matrix'], dtype=np.float64).reshape(
            (3, 3), order='F')
        intrinsic[0, :] *= target_width / int(source_intrinsic['width'])
        intrinsic[1, :] *= target_height / int(source_intrinsic['height'])
        world_to_camera = np.asarray(viewpoint['extrinsic'], dtype=np.float64).reshape(
            (4, 4), order='F')
        camera_to_world = np.linalg.inv(world_to_camera)
        camera_to_world[:3, 3] *= float(pose_payload.get('worldUnitsPerExtrinsicUnit', 0.001))
        camera_to_world[:3, 3] = (camera_to_world[:3, 3] - world_center) * world_scale
        sTs.append(camera_to_world)
        sKs.append(intrinsic)
        HWs.append((target_height, target_width))
    if not args.output_dir:
        raise ValueError('--output_dir is required with --pose_file')
    os.makedirs(args.output_dir, exist_ok=True)
    if pose_payload.get('clipToVolume'):
        # A headset can be further from the subject than the training rig.
        # The ray sampler intersects the learned AABB itself. Cover its most
        # distant corner from every requested camera in normalized field units.
        origins = np.stack(sTs)[:, :3, 3]
        delta = np.maximum(np.abs(origins - model_kwargs['xyz_min']),
                           np.abs(origins - model_kwargs['xyz_max']))
        render_viewpoints_kwargs['render_kwargs'].update(
            near=0.0, far=float(np.linalg.norm(delta, axis=1).max()) + 1.0)
    if (target_width >= 1920 and pose_payload.get('clipToVolume') and cfg.data.inverse_y
            and not (cfg.data.ndc or cfg.data.flip_x or cfg.data.flip_y)):
        render_viewpoints_kwargs['volume_corners'] = np.array(list(itertools.product(
            *zip(model_kwargs['xyz_min'], model_kwargs['xyz_max']))))
    render_viewpoints_kwargs['model_callback'] = sequential_callback()
    with torch.cuda.amp.autocast(enabled=args.fp16):
        render_viewpoints_frames(
            cfg=cfg,
            render_poses=torch.tensor(np.stack(sTs)).float(),
            HW=HWs,
            Ks=torch.tensor(np.stack(sKs)).float(),
            frame_ids=source_frames,
            gt_imgs=None,
            savedir=args.output_dir,
            save_rgba=True,
            retain_results=False,
            **render_viewpoints_kwargs)
    sys.exit(0)

if args.render_360 > 0:
    render_poses = data_dict['poses'][data_dict['i_train']]
    render_poses = torch.tensor(render_poses).cpu()

    bbox_path = os.path.join(cfg.data['datadir'], 'bbox.json')
    with open(bbox_path, 'r') as f:
        bbox_json = json.load(f)
    xyz_min_fine = torch.tensor(bbox_json['xyz_min'])
    xyz_max_fine = torch.tensor(bbox_json['xyz_max'])
    bbox = torch.stack([xyz_min_fine, xyz_max_fine]).cpu()

    center = torch.mean(bbox.float(), dim=0)
    up = -torch.mean(render_poses[:, 0:3, 1], dim=0)
    up = up / torch.norm(up)

    radius = torch.norm(render_poses[0, 0:3, 3] - center) * 2
    center = center + up * radius * 0.002

    v = torch.tensor([0, 0, -1], dtype=torch.float32).cpu()
    v = v - up.dot(v) * up
    v = v / torch.norm(v)

    #
    s_pos = center - v * radius - up * radius * 0

    center = center.numpy()
    up = up.numpy()
    radius = radius.item()
    s_pos = s_pos.numpy()

    lookat = center - s_pos
    lookat = lookat / np.linalg.norm(lookat)

    xaxis = np.cross(lookat, up)
    xaxis = xaxis / np.linalg.norm(xaxis)


    sTs = []
    sKs = []
    HWs = []
    frame_ids=[]

    HW=data_dict['HW'][data_dict['i_train']][0]
    sK=data_dict['Ks'][data_dict['i_train']][0]

    if args.render_views < 1:
        raise ValueError('--render_views must be at least one')

    # Time-major ordering is intentional: the ReRF decoder advances once per
    # temporal frame, then that decoded voxel grid is rendered from every yaw.
    # The upstream loop mixed time and angle (frame i used angle i degrees),
    # which produced only a 29-degree arc for a 30-frame Quest clip.
    for frame_id in range(0, args.render_360, 1):
      for view_id in range(0, args.render_views, 1):
        angle = 3.1415926 * 2 * view_id / args.render_views
        pos = s_pos - center
        pos = rodrigues_rotation_matrix(up, -angle).dot(pos)
        pos = pos + center

        lookat = center - pos
        lookat = lookat / np.linalg.norm(lookat)

        xaxis = np.cross(lookat, up)
        xaxis = xaxis / np.linalg.norm(xaxis)

        yaxis = -np.cross(xaxis, lookat)
        yaxis = yaxis / np.linalg.norm(yaxis)

        nR = np.array([xaxis, yaxis, lookat, pos]).T
        nR = np.concatenate([nR, np.array([[0, 0, 0, 1]])])

        sTs.append(nR)
        sKs.append(sK)
        HWs.append(HW)
        frame_ids.append(frame_id%cfg.frame_num)

    sTs = np.stack(sTs)
    sKs = np.stack(sKs)

    render_viewpoints_kwargs['model_callback'] = sequential_callback()

    testsavedir = args.output_dir or os.path.join(
        cfg.basedir, cfg.expname,
        (f'render_views_rerf_{args.render_360}x{args.render_views}'
         if args.render_views > 1 else f'render_360_rerf_{args.render_360}'))
    os.makedirs(testsavedir, exist_ok=True)

    with torch.cuda.amp.autocast(enabled=args.fp16):
        rgbs, depths = render_viewpoints_frames(
            cfg=cfg,
            render_poses=torch.tensor(sTs).float(),
            HW=HWs,
            Ks=torch.tensor(sKs).float(),frame_ids=frame_ids,
            gt_imgs=None,
            savedir=testsavedir,
            **render_viewpoints_kwargs)
