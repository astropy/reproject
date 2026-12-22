from itertools import product

import numpy as np
import pytest

from .._overlap_wrapper import compute_overlap


def test_full_overlap():
    EPS = np.radians(1e-2)
    lon, lat = np.array([[0, EPS, EPS, 0]]), np.array([[0, 0, EPS, EPS]])
    overlap, area_ratio = compute_overlap(lon, lat, lon, lat)
    np.testing.assert_allclose(overlap, EPS**2, rtol=1e-7)
    np.testing.assert_allclose(area_ratio, 1, rtol=1e-7)


def test_partial_overlap():
    EPS = np.radians(1e-2)
    ilon = np.array([[0, EPS, EPS, 0]])
    ilat = np.array([[0, 0, EPS, EPS]])
    olon = np.array([[0.5 * EPS, 1.5 * EPS, 1.5 * EPS, 0.5 * EPS]])
    olat = np.array([[0, 0, EPS, EPS]])

    overlap, area_ratio = compute_overlap(ilon, ilat, olon, olat)
    np.testing.assert_allclose(overlap, 0.5 * EPS**2, rtol=1e-7)
    np.testing.assert_allclose(area_ratio, 1, rtol=1e-7)


@pytest.mark.parametrize(("clockwise1", "clockwise2"), list(product([False, True], [False, True])))
def test_overlap_direction(clockwise1, clockwise2):
    # Regression test for a bug that caused the calculation to fail if one or
    # both of the polygons were clockwise

    EPS = np.radians(1e-2)
    ilon = np.array([[0, EPS, EPS, 0]])
    ilat = np.array([[0, 0, EPS, EPS]])
    olon = np.array([[0.5 * EPS, 1.5 * EPS, 1.5 * EPS, 0.5 * EPS]])
    olat = np.array([[0, 0, EPS, EPS]])

    if clockwise1:
        ilon, ilat = ilon[:, ::-1], ilat[:, ::-1]

    if clockwise2:
        olon, olat = olon[:, ::-1], olat[:, ::-1]

    overlap, area_ratio = compute_overlap(ilon, ilat, olon, olat)
    np.testing.assert_allclose(overlap, 0.5 * EPS**2, rtol=1e-7)
    np.testing.assert_allclose(area_ratio, 1, rtol=1e-7)


@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize("step", [0.05, 0.0878, 0.1, 0.125])
@pytest.mark.parametrize("angle", [0, 0.9, 30, 45])
def test_overlaps_add_up(scale, step, angle):
    # Regression test for lost overlap where corners fall on edges or edges
    # coincide: the overlaps of one pixel with a grid that covers it add up to
    # the area of that pixel.

    # A grid of 0.125 or 1.25 degree pixels
    edges = np.radians(scale * 0.125 * np.arange(-8, 9))
    ilon0, ilat0 = np.meshgrid(edges[:-1], edges[:-1])
    ilon1, ilat1 = np.meshgrid(edges[1:], edges[1:])
    ilon = np.stack([ilon0, ilon1, ilon1, ilon0], axis=-1).reshape(-1, 4)
    ilat = np.stack([ilat0, ilat0, ilat1, ilat1], axis=-1).reshape(-1, 4)

    # Square pixels with this step, rotated about the centre of the grid
    index = np.arange(-4, 4)
    x0, y0 = (v.ravel() for v in np.meshgrid(index, index))
    x = scale * step * (x0[:, None] + np.array([0, 1, 1, 0]))
    y = scale * step * (y0[:, None] + np.array([0, 0, 1, 1]))
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    olon, olat = np.radians(c * x - s * y), np.radians(s * x + c * y)

    n_in, n_out = len(ilon), len(olon)
    overlap, _ = compute_overlap(
        np.repeat(ilon, n_out, axis=0),
        np.repeat(ilat, n_out, axis=0),
        np.tile(olon, (n_in, 1)),
        np.tile(olat, (n_in, 1)),
    )
    total = overlap.reshape(n_in, n_out).sum(axis=0)
    area, _ = compute_overlap(olon, olat, olon, olat)

    np.testing.assert_allclose(total, area, rtol=1e-6)


def test_small_pixel_across_large_pixels():
    # Output pixels of 0.01 arcsec lie across the common edge of two input
    # pixels of 10 degrees: the two overlaps add up to the area of the output
    # pixel.

    size = np.radians(0.01 / 3600)
    lat = np.radians(np.linspace(1, 9, 50))
    olon = np.radians(40) + size * np.tile([-0.5, 0.5, 0.5, -0.5], (50, 1))
    olat = lat[:, None] + size * np.array([-0.5, -0.5, 0.5, 0.5])

    total = 0
    for lon in (30, 40):
        ilon = np.radians(np.tile([lon, lon + 10, lon + 10, lon], (50, 1)))
        ilat = np.radians(np.tile([0, 0, 10, 10], (50, 1)))
        total += compute_overlap(ilon, ilat, olon, olat)[0]

    np.testing.assert_allclose(total, size**2 * np.cos(lat), rtol=1e-6)


@pytest.mark.parametrize("clockwise", [False, True])
@pytest.mark.parametrize("start", range(4))
def test_equal_corners(start, clockwise):
    # A pixel that touches a pole can have two equal corners. Two such halves
    # of a pixel overlap with another pixel as much as the whole pixel does.

    lon = np.radians([[30, 31, 31, 30]])
    lat = np.radians([[40, 40, 41, 41]])
    order = np.roll([0, 1, 2, 3], start)
    if clockwise:
        order = order[::-1]

    for shift in (0, np.radians(0.3)):
        whole, _ = compute_overlap(lon, lat, lon + shift, lat + shift)
        halves = 0
        for corners in ([0, 1, 2, 2], [0, 0, 2, 3]):
            half = np.array(corners)[order]
            halves += compute_overlap(lon[:, half], lat[:, half], lon + shift, lat + shift)[0]
        np.testing.assert_allclose(halves, whole, rtol=1e-9)
