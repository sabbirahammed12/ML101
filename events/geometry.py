"""Step 5 (event detection): basic geometry for zones and lines.

Everything the event detector needs to decide is built from three questions:
  1. Which single point of a box do we follow?            box_point
  2. Is that point inside a zone (a polygon)?             point_in_polygon
  3. Did that point just cross a line?                    crossed_line

Check that it works (no video needed):
    python events/geometry.py
"""


def box_point(x, y, w, h, mode="bottom"):
    """The one point we follow for a box (x, y = top-left corner).

    "bottom" = middle of the bottom edge (where a walking person's feet are)
    "centre" = middle of the box (better for cameras that look straight down)
    """
    if mode == "bottom":
        return (x + w / 2.0, y + h)
    return (x + w / 2.0, y + h / 2.0)


def point_in_polygon(point, polygon):
    """True if the point is inside the polygon.

    polygon is a list of corners, for example [(0, 0), (10, 0), (10, 10), (0, 10)].
    Method ("ray casting"): shoot a ray from the point to the right and count
    how many polygon edges it crosses. An odd number means the point is inside.
    """
    px, py = point
    inside = False
    n = len(polygon)
    j = n - 1                       # j is the corner before corner i
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        # does this edge cross the horizontal line through the point?
        if (yi > py) != (yj > py):
            # x position where the edge crosses that horizontal line
            x_cross = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_cross:        # the crossing is to the right of the point
                inside = not inside
        j = i
    return inside


def side_of_line(point, a, b):
    """Which side of the line a -> b the point is on: +1, -1, or 0 (on it).

    Simple rule: if a is the LEFT end and b is the RIGHT end of a line drawn on
    the screen, then +1 means the point is BELOW the line and -1 means ABOVE it
    (screen y grows downwards).
    """
    value = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def crossed_line(prev_point, now_point, a, b):
    """Did a move from prev_point to now_point cross the line SEGMENT a-b?

    Returns 0 if not. Otherwise returns +1 or -1: the side it ended up on
    (see side_of_line for what +1 / -1 mean).
    """
    side_before = side_of_line(prev_point, a, b)
    side_after = side_of_line(now_point, a, b)
    if side_before == 0 or side_after == 0 or side_before == side_after:
        return 0                    # it stayed on one side (or touched the line)

    # The path crosses the INFINITE line. Make sure it also crosses the
    # finite segment: a and b must be on opposite sides of the path.
    side_a = side_of_line(a, prev_point, now_point)
    side_b = side_of_line(b, prev_point, now_point)
    if side_a == side_b:
        return 0                    # it went past the end of the segment
    return side_after


def self_test():
    # --- box_point ---
    assert box_point(10, 20, 40, 100, "bottom") == (30.0, 120)
    assert box_point(10, 20, 40, 100, "centre") == (30.0, 70.0)

    # --- point_in_polygon: a square ---
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square) is True
    assert point_in_polygon((15, 5), square) is False
    assert point_in_polygon((-1, 5), square) is False
    assert point_in_polygon((5, 11), square) is False

    # --- point_in_polygon: an L-shape (not convex, a harder case) ---
    l_shape = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    assert point_in_polygon((2, 8), l_shape) is True      # in the tall arm
    assert point_in_polygon((8, 2), l_shape) is True      # in the wide arm
    assert point_in_polygon((8, 8), l_shape) is False     # in the missing corner

    # --- crossed_line: horizontal line from (0,100) to (200,100) ---
    a = (0, 100)
    b = (200, 100)
    assert crossed_line((50, 90), (50, 110), a, b) == 1       # top -> bottom
    assert crossed_line((50, 110), (50, 90), a, b) == -1      # bottom -> top
    assert crossed_line((50, 90), (60, 95), a, b) == 0        # stays above
    assert crossed_line((250, 90), (250, 110), a, b) == 0     # passes beyond the end
    assert crossed_line((10, 90), (190, 110), a, b) == 1      # diagonal crossing

    print("geometry self-test: all checks passed")


if __name__ == "__main__":
    self_test()