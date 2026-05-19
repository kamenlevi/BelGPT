from data.pipeline.dedup import _bands, _minhash, _shingles


def test_shingles_roundtrip():
    s = _shingles("the quick brown fox jumps over the lazy dog")
    assert len(s) >= 1
    assert all(isinstance(x, str) for x in s)


def test_near_duplicate_signature_overlap():
    a = "Беларусь — гэта краіна ва Усходняй Еўропе са сталіцай у Мінску."
    b = "Беларусь — гэта краіна ва Усходняй Еўропе са сталіцай у Менску."  # one word changed
    sig_a, sig_b = _minhash(a), _minhash(b)
    bands_a = set(_bands(sig_a))
    bands_b = set(_bands(sig_b))
    assert bands_a & bands_b, "near-duplicates should share at least one band"


def test_unrelated_no_overlap():
    a = "Беларусь — гэта краіна ва Усходняй Еўропе."
    b = "Машынае навучанне — гэта галіна штучнага інтэлекту."
    sig_a, sig_b = _minhash(a), _minhash(b)
    assert not (set(_bands(sig_a)) & set(_bands(sig_b)))
