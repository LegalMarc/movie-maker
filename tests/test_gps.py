from datetime import datetime, timedelta

from src.core.models import MediaAsset, MediaType
from src.geo.gps import apply_camera_offsets, infer_gps

T0 = datetime(2025, 5, 29, 12, 0, 0)


def mk(i, minutes, lat=None, lon=None, cam=None):
    return MediaAsset(id=str(i), file_path=f"/x/{i}.jpg", media_type=MediaType.PHOTO,
                      created_at=T0 + timedelta(minutes=minutes), gps_lat=lat, gps_lon=lon, camera_model=cam)


def test_long_run_without_fixes_is_inferred_by_time():
    # 60 fix-less photos between two close fixes: the old +-15 index window failed here
    assets = [mk("a", 0, 32.77, -16.31)] + [mk(i, 1 + i) for i in range(60)] + [mk("b", 70, 32.771, -16.311)]
    n = infer_gps(assets)
    assert n == 60
    mid = assets[30]
    assert mid.gps_inferred and 32.77 < mid.gps_lat < 32.771
    assert not assets[0].gps_inferred


def test_far_fixes_take_nearer_not_midpoint():
    assets = [mk("a", 0, 32.7, -16.7), mk("x", 20), mk("y", 100), mk("b", 110, 32.8, -16.2)]
    infer_gps(assets)
    assert (assets[1].gps_lat, assets[1].gps_lon) == (32.7, -16.7)
    assert (assets[2].gps_lat, assets[2].gps_lon) == (32.8, -16.2)


def test_outside_window_stays_unlocated():
    assets = [mk("a", 0, 32.7, -16.7), mk("x", 300)]
    assert infer_gps(assets) == 0
    assert assets[1].gps_lat is None and not assets[1].gps_inferred


def test_single_sided_within_window():
    assets = [mk("x", -30), mk("a", 0, 32.7, -16.7)]
    infer_gps(assets)
    assert assets[0].gps_lat == 32.7


def test_camera_offsets():
    a = mk("a", 0, cam="iPhone 15 Pro Max")
    b = mk("b", 0, cam="iPhone 17 Pro Max")
    assert apply_camera_offsets([a, b], {"iPhone 15 Pro Max": 90.0}) == 1
    assert a.created_at == T0 + timedelta(seconds=90) and b.created_at == T0
