import cv2
import numpy as np


class BranchStack:
    """Track the active DFS path in world pixels."""

    MIN_STEP = 12
    LOOP_RADIUS = 8
    MAX_SIZE = 300
    CELL_SIZE = 4
    TOUCH_RADIUS = 3
    VISITED_THRESHOLD = 40

    def __init__(self):
        self.stack = []

    def visit(self, position):
        x, y = position

        if not self.stack:
            self.stack.append((x, y))
            return

        for i in range(len(self.stack) - 2, -1, -1):
            bx, by = self.stack[i]
            if (x - bx) ** 2 + (y - by) ** 2 <= self.LOOP_RADIUS ** 2:
                del self.stack[i + 1:]
                return

        bx, by = self.stack[-1]
        if (x - bx) ** 2 + (y - by) ** 2 >= self.MIN_STEP ** 2:
            self.stack.append((x, y))
            if len(self.stack) > self.MAX_SIZE:
                del self.stack[:-self.MAX_SIZE]

    def shift(self, offset):
        dx, dy = offset
        self.stack[:] = [(x + dx, y + dy) for x, y in self.stack]

    def clear(self):
        self.stack.clear()

    @staticmethod
    def _touching_components(passable, labels, x, y, radius, eligible):
        """Find eligible components within a bounded four-way free-space flood."""
        height, width = passable.shape
        pending = [(x, y)]
        seen = {(x, y)}
        touching = set()

        for depth in range(radius + 1):
            following = []

            for cx, cy in pending:
                label = labels[cy, cx]
                if eligible[label]:
                    touching.add(int(label))

                if depth == radius:
                    continue

                for nx, ny in (
                    (cx - 1, cy),
                    (cx + 1, cy),
                    (cx, cy - 1),
                    (cx, cy + 1),
                ):
                    if (
                        0 <= nx < width
                        and 0 <= ny < height
                        and (nx, ny) not in seen
                        and passable[ny, nx]
                    ):
                        seen.add((nx, ny))
                        following.append((nx, ny))

            if not following:
                break

            pending = following

        return touching

    def select(self, valid, free, score, trail, start, left, top):
        """Select a frontier attached to the deepest reachable active breadcrumb.

        Visited cells divide unexplored components but remain traversable
        during backtracking. Original score ranks candidates at the same
        branch depth. Equal scores favor greater distance from the breadcrumb.
        """
        if len(self.stack) < 2:
            return None

        height, width = free.shape
        sx, sy = map(int, start)

        if not (0 <= sx < width and 0 <= sy < height):
            return None

        if not free[sy, sx]:
            return None

        passable = (free != 0).astype(np.uint8)
        unexplored = np.bitwise_and(
            passable, trail <= self.VISITED_THRESHOLD
        )
        candidates = np.logical_and(valid, unexplored)
        ys, xs = np.nonzero(candidates)

        if xs.size == 0:
            return None

        count, labels = cv2.connectedComponents(
            unexplored, connectivity=4
        )

        candidate_labels = labels[ys, xs]
        eligible = np.zeros(count, dtype=np.bool_)
        eligible[candidate_labels] = True
        eligible[0] = False

        cv2.floodFill(passable, None, (sx, sy), 2, flags=4)

        checked = set()

        for wx, wy in reversed(self.stack):
            gx = int((wx - left) // self.CELL_SIZE)
            gy = int((wy - top) // self.CELL_SIZE)

            if (gx, gy) in checked:
                continue
            checked.add((gx, gy))

            if not (0 <= gx < width and 0 <= gy < height):
                continue

            if passable[gy, gx] != 2:
                continue

            touching = self._touching_components(
                passable,
                labels,
                gx,
                gy,
                self.TOUCH_RADIUS,
                eligible,
            )

            if not touching:
                continue

            selected_labels = np.zeros(count, dtype=np.bool_)
            selected_labels[list(touching)] = True
            indices = np.flatnonzero(selected_labels[candidate_labels])

            if indices.size == 0:
                continue

            values = score[ys[indices], xs[indices]]
            values = np.where(np.isnan(values), -np.inf, values)
            best = indices[values == values.max()]

            if best.size > 1:
                dx = xs[best].astype(np.int64) - gx
                dy = ys[best].astype(np.int64) - gy
                index = best[np.argmax(dx * dx + dy * dy)]
            else:
                index = best[0]

            return int(xs[index]), int(ys[index])

        return None
