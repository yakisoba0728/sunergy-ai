from src.preprocess import normalize_region


def test_normalize_region_maps_short_names_to_full_names():
    assert normalize_region("전남") == "전라남도"
    assert normalize_region("제주") == "제주특별자치도"
    assert normalize_region("서울특별시") == "서울특별시"
