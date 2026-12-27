import pytest

from src.editorial import db
from src.editorial import ratings as R


def test_reads_embedded_xmp_attribute_and_element_forms(tmp_path):
    a = tmp_path / "a.jpg"
    a.write_bytes(b"\xff\xd8junk<x:xmpmeta><rdf:Description xmp:Rating=\"4\" /></x:xmpmeta>more")
    b = tmp_path / "b.jpg"
    b.write_bytes(b"\xff\xd8<x:xmpmeta><xmp:Rating>2</xmp:Rating></x:xmpmeta>")
    assert R._read_embedded_xmp(a) == R.FileRating(4, False, "xmp")
    assert R._read_embedded_xmp(b).stars == 2
    assert R.read_file_rating(tmp_path / "nope.jpg") is None


def test_sidecar_next_to_the_media_is_a_prior_and_minus_one_means_rejected(tmp_path):
    m = tmp_path / "IMG_1.HEIC"
    m.write_bytes(b"x")
    (tmp_path / "IMG_1.xmp").write_text('<x:xmpmeta><rdf:Description xmp:Rating="5"/></x:xmpmeta>')
    assert R.read_file_rating(m) == R.FileRating(5, False, "sidecar")
    (tmp_path / "IMG_1.xmp").write_text('<x:xmpmeta><rdf:Description xmp:Rating="-1"/></x:xmpmeta>')
    r = R.read_file_rating(m)
    assert r.stars is None and r.rejected
    (tmp_path / "IMG_1.xmp").write_text('<x:xmpmeta><rdf:Description xmp:Rating="0"/></x:xmpmeta>')
    assert R.read_file_rating(m) is None, "0 means unrated"


def test_our_own_sidecars_are_decisions_not_priors(tmp_path):
    m = tmp_path / "IMG_2.jpg"
    m.write_bytes(b"x")
    (tmp_path / "IMG_2.xmp").write_text(R.sidecar_xml("IMG_2.jpg", 4.1, 3, "review"))
    assert R.read_file_rating(m) is None


def test_rating_percent_maps_to_stars():
    assert R._to_rating(99, "x", percent=True).stars == 5
    assert R._to_rating(50, "x", percent=True).stars == 3
    assert R._to_rating(1, "x", percent=True).stars == 1


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "edit.sqlite")
    (tmp_path / "media").mkdir()
    for name, rating in (("a.jpg", 4), ("b.jpg", None), ("c.jpg", None)):
        p = tmp_path / "media" / name
        p.write_bytes(b"\xff\xd8" + (f'<x:xmpmeta xmp:Rating="{rating}"/>'.encode() if rating else b"") + b"data")
        c.execute("INSERT INTO assets(asset_id, path, agent_stars) VALUES (?,?,?)", (name, str(p), 3.7))
    yield c
    c.close()


def test_file_ratings_load_and_human_decisions_win(conn):
    assert R.read_ratings_into_db(conn) == {"xmp": 1}
    row = conn.execute("SELECT * FROM assets WHERE asset_id='a.jpg'").fetchone()
    assert (row["file_rating"], row["human_stars"], row["rating_source"]) == (4, 4, "xmp")
    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, updated_at) VALUES ('asset','a.jpg','stars','2','t')")
    R.refresh_human_stars(conn)
    row = conn.execute("SELECT * FROM assets WHERE asset_id='a.jpg'").fetchone()
    assert (row["file_rating"], row["human_stars"], row["rating_source"]) == (4, 2, "review")
    conn.execute("UPDATE decisions SET value='null' WHERE target_id='a.jpg'")
    R.refresh_human_stars(conn)
    assert conn.execute("SELECT human_stars, rating_source FROM assets WHERE asset_id='a.jpg'").fetchone()[:] == (4, "xmp")


def test_sidecars_go_to_the_project_and_never_touch_originals(conn, tmp_path):
    originals = {p: p.read_bytes() for p in (tmp_path / "media").iterdir()}
    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, updated_at) VALUES ('asset','b.jpg','stars','5','t'), ('asset','c.jpg','must','true','t')")
    R.refresh_human_stars(conn)
    rep = R.write_sidecars(conn, tmp_path / "proj")
    assert len(rep["written"]) == 3 and (tmp_path / "proj" / "sidecars" / "b.xmp").exists()
    x = (tmp_path / "proj" / "sidecars" / "b.xmp").read_text()
    assert 'xmp:Rating="5"' in x and 'mm:AgentRating="3.7"' in x and 'mm:RatingSource="review"' in x
    assert 'mm:MustUse="True"' in (tmp_path / "proj" / "sidecars" / "c.xmp").read_text()
    assert "xmp:Rating" not in (tmp_path / "proj" / "sidecars" / "c.xmp").read_text().replace("mm:AgentRating", "")
    assert originals == {p: p.read_bytes() for p in originals}
    assert not list((tmp_path / "media").glob("*.xmp")), "nothing next to the media by default"
    assert len(R.write_sidecars(conn, tmp_path / "proj")["unchanged"]) == 3


def test_next_to_media_is_opt_in_limited_to_review_decisions_and_never_overwrites_foreign_files(conn, tmp_path):
    R.read_ratings_into_db(conn)  # a.jpg carries its own rating: not ours to write back
    conn.execute("INSERT INTO decisions(target_kind, target_id, field, value, updated_at) VALUES ('asset','b.jpg','stars','3','t'), ('asset','c.jpg','never','true','t')")
    R.refresh_human_stars(conn)
    foreign = tmp_path / "media" / "c.xmp"
    foreign.write_text("<x:xmpmeta>lightroom's</x:xmpmeta>")
    rep = R.write_sidecars(conn, tmp_path / "proj", next_to_media=True, only_decided=True)
    assert [p.split("/")[-1] for p in rep["written"]] == ["b.xmp"]
    assert [p.split("/")[-1] for p in rep["skipped_foreign"]] == ["c.xmp"]
    assert foreign.read_text() == "<x:xmpmeta>lightroom's</x:xmpmeta>"
    assert not (tmp_path / "media" / "a.xmp").exists()
