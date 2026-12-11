from cesard.tile_extraction import tile_from_aoi
from spatialist.vector import bbox


def test_tile_from_aoi_mixed_crs():
    """
    Verify tile selection from overlapping AOIs in different UTM zones.
    """
    extent1 = {
        'xmin': 9.5,
        'xmax': 12.2,
        'ymin': 50.0,
        'ymax': 51.0,
    }
    
    extent2 = {
        'xmin': 11.8,
        'xmax': 15.5,
        'ymin': 50.0,
        'ymax': 51.0,
    }
    
    with bbox(extent1, 4326) as box1:
        with bbox(extent2, 4326) as box2:
            with box1.reproject(32632, inplace=False) as vector1:
                with box2.reproject(32633, inplace=False) as vector2:
                    tiles1 = set(tile_from_aoi(vector1))
                    tiles2 = set(tile_from_aoi(vector2))
                    
                    combined = tile_from_aoi([vector1, vector2])
    
    # Ensure that both AOIs intersect the tile grid.
    assert tiles1
    assert tiles2
    
    # Ensure that the AOIs share tiles but each covers additional tiles.
    assert tiles1 & tiles2
    assert tiles1 - tiles2
    assert tiles2 - tiles1
    
    # The combined selection must contain exactly the expected tiles.
    assert set(combined) == tiles1 | tiles2
    
    # No duplicate tile IDs must be returned.
    assert len(combined) == len(set(combined))
