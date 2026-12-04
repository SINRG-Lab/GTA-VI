"""Facade over the split utility modules (rendering, simulate, ladderlib, state).

Kept so existing `from vstream.util import ...` imports continue to work.
"""
from vstream.rendering import (
    flip_uv_v_inplace,
    render_mesh,
    render_meshes,
    select_viewpoints,
    select_viewpoint,
    compute_ssim,
    compute_psnr,
    evaluate_meshes,
    get_prim_id_image,
    build_raycast_scenes,
    object_view_stats,
    compose_object_id_and_tri_id,
    visualize_object_id_map,
    masked_psnr,
    masked_ssim,
)
from vstream.simulate import (
    simulate_requests,
    simulate_requests_mixture,
    simulate_bandwidth_trace,
    rep_signature,
    load_request_record_for_seg,
    build_stats_r_from_record,
    build_sig_to_bitrate_from_df_pred,
    client_rid_to_bitrate,
    expand_counts_to_bitrate_samples,
    project_bitrate_samples_floor,
    make_bitrate_bins,
)
from vstream.ladderlib import (
    compute_bitrate,
    run,
    get_size_bytes,
    run_draco,
    parse_mtl_textures,
    ensure_mtllib,
    make_rep_id,
    solve_mckp_dp,
    write_ladder,
)
from vstream.state import (
    load_state,
    save_state_atomic,
    stall_cost_from_state,
    qoe_for_segment,
)
from vstream.simulate import _REP_RE_A, _REP_RE_B
