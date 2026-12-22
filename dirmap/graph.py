"""Native-pixel obstacle checks with a sparse, metre-weighted navigation grid."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json

import cv2
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .geometry import Frame, affine_points
from . import native
from .native import shortest_paths as native_shortest_paths
from .protocol import ROUTING_SCHEMA


def segment_pixels(a, b):
    """All native pixel squares touched by a segment, including corners.

    Sampling at a fixed spacing can miss a thin wall or the two orthogonal
    neighbours of a diagonal crossing. Split at the exact half-pixel grid
    boundaries, and inspect both sides when the segment touches a boundary.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (2,) or b.shape != (2,) or not np.isfinite([a, b]).all():
        raise ValueError('线段坐标无效')
    delta = b-a
    times = [0., 1.]
    for axis in (0, 1):
        if abs(delta[axis]) < 1e-12:
            continue
        low, high = sorted((a[axis], b[axis]))
        boundaries = np.arange(np.ceil(low-.5), np.floor(high-.5)+1)+.5
        times.extend(((boundaries-a[axis])/delta[axis]).tolist())
    times = np.unique(np.clip(times, 0, 1))
    sample_times = np.concatenate((times, (times[:-1]+times[1:])/2))
    points = a+sample_times[:, None]*delta
    cell = np.floor(points+.5+1e-9).astype(int)
    on_boundary = np.isclose(points+.5, np.rint(points+.5), rtol=0, atol=1e-8)
    touched = [cell]
    for dx, dy in ((1, 0), (0, 1), (1, 1)):
        keep = (on_boundary[:, 0] if dx else np.ones(len(cell), bool)) & (on_boundary[:, 1] if dy else True)
        touched.append(cell[keep]-[dx, dy])
    return np.unique(np.concatenate(touched), axis=0)


@dataclass
class RasterGraph:
    weights: csr_matrix
    lengths: csr_matrix
    pixels: np.ndarray
    local: np.ndarray
    costs: np.ndarray
    content_hash: str
    step: int
    adaptive: bool = False

    def __post_init__(self):
        if len(self.pixels) >= 50000 and native.worker_threads(2) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                tree_future = pool.submit(cKDTree, self.pixels)
                self.component_count, self.components = connected_components(self.weights, directed=False)
                self.tree = tree_future.result()
        else:
            self.tree = cKDTree(self.pixels)
            self.component_count, self.components = connected_components(self.weights, directed=False)

    def surface_info(self, surface_id='ground'):
        surface_id = surface_id or 'ground'
        data = getattr(self, 'surface_data', None)
        if data is not None:
            if surface_id not in data:
                raise ValueError('该层级不存在，请重新选择到访层级')
            return data[surface_id]
        if surface_id != 'ground':
            raise ValueError('该地图没有这个层级')
        return {'id': 'ground', 'label': '地面', 'level': 0, 'accepted': True, 'origin': [0, 0], 'costs': self.costs,
                'owner': getattr(self, 'owner', None), 'tree': self.tree, 'nodes': None}

    def resolve_surface(self, pixel, requested=None):
        if requested is not None:
            data = self.surface_info(requested)
            if not data.get('accepted', True):
                raise ValueError('该层级的通行范围尚未核验')
            return requested
        point = np.rint(pixel).astype(int)
        overlaps = []
        for identifier, data in getattr(self, 'surface_data', {}).items():
            if identifier == 'ground':
                continue
            x, y = point-np.asarray(data['origin'])
            extent = data.get('extent')
            if extent is not None and 0 <= y < extent.shape[0] and 0 <= x < extent.shape[1] and extent[y, x]:
                overlaps.append(data['label'])
        if overlaps:
            raise ValueError('此处有叠合层级，请明确选择地面或'+ '、'.join(overlaps))
        return 'ground'

    def surface_for_node(self, node):
        indexes = getattr(self, 'node_surfaces', None)
        return self.surface_order[int(indexes[node])] if indexes is not None else 'ground'

    def cost_at(self, pixel, surface_id='ground'):
        data = self.surface_info(surface_id)
        x, y = np.rint(pixel).astype(int)-np.asarray(data['origin'])
        costs = data['costs']
        if not (0 <= y < costs.shape[0] and 0 <= x < costs.shape[1]):
            return 0.
        return float(costs[y, x])

    def clear_segment(self, a, b, surface_id='ground'):
        data = self.surface_info(surface_id)
        origin, costs = np.asarray(data['origin']), data['costs']
        px = segment_pixels(np.asarray(a)-origin, np.asarray(b)-origin)
        if (px < 0).any() or (px[:, 0] >= costs.shape[1]).any() or (px[:, 1] >= costs.shape[0]).any():
            return False
        return bool(np.all(costs[px[:, 1], px[:, 0]] > 0))

    def edge_valid(self, a, b):
        begin, end = self.weights.indptr[a:a+2]
        indexes = self.weights.indices[begin:end]
        at = np.searchsorted(indexes, b)
        if at >= len(indexes) or indexes[at] != b:
            return False
        first, second = self.surface_for_node(a), self.surface_for_node(b)
        if first != second:
            return (int(a), int(b)) in getattr(self, 'portal_edges', {})
        return self.clear_segment(self.pixels[a], self.pixels[b], first)

    def node_at(self, pixel, max_distance_px=3, near=False, surface_id='ground'):
        """Nearest node owning a free native pixel, keeping the exact position.

        A quadtree leaf centre can sit several metres from a point that hugs a
        wall, so searching only node centres rejects legal map positions. The
        ownership grid answers the same question at native resolution.

        `near=True` returns the closest free-owned pixel even when the straight
        line from `pixel` clips a blocked corner (a circle centre drawn inside
        a hatched corridor). The caller must keep such a move review-required.
        """
        point = np.asarray(pixel, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("到访坐标无效")
        data = self.surface_info(surface_id)
        virtual = getattr(self, 'virtual_points', {}).get(surface_id or 'ground', {}).get(tuple(np.round(point, 8)))
        if virtual is not None and self.cost_at(point, surface_id) > 0:
            return virtual
        owner = data['owner']
        if owner is None:
            return None
        height, width = owner.shape
        origin = np.asarray(data['origin'])
        x, y = np.rint(point).astype(int)-origin
        if not (0 <= x < width and 0 <= y < height):
            return None
        limit = int(max(1, max_distance_px))
        closest = closest_distance = None
        for radius in range(limit+1):
            x0, x1 = max(0, x-radius), min(width, x+radius+1)
            y0, y1 = max(0, y-radius), min(height, y+radius+1)
            window = owner[y0:y1, x0:x1]
            hits = np.argwhere(window >= 0)
            if not len(hits):
                continue
            points = np.column_stack((hits[:, 1]+x0, hits[:, 0]+y0)).astype(float)+origin
            distance = np.linalg.norm(points-point, axis=1)
            for index in np.argsort(distance):
                node = int(window[hits[index, 0], hits[index, 1]])
                if node < 0:
                    continue
                if closest is None or distance[index] < closest_distance:
                    closest, closest_distance = node, float(distance[index])
                if self.clear_segment(point, points[index], surface_id) and self.clear_segment(point, self.pixels[node], surface_id):
                    return node
        return closest if near else None

    def snap(self, pixel, max_distance_px=24, surface_id='ground'):
        point = np.asarray(pixel, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("到访坐标无效")
        data = self.surface_info(surface_id)
        exact = self.node_at(point, max_distance_px=1, surface_id=surface_id)
        if exact is not None:
            return exact
        tree = data['tree']
        candidates = tree.query_ball_point(point, max_distance_px) if tree is not None else []
        if data['nodes'] is not None:
            candidates = [int(data['nodes'][i]) for i in candidates]
        candidates.sort(key=lambda i: np.linalg.norm(self.pixels[i]-point))
        for node in candidates:
            if self.clear_segment(point, self.pixels[node], surface_id):
                return node
        raise ValueError("点位没有无障碍连接，请在同一侧选择实际可到达的位置")

    def shortest_paths(self, node_ids, metric='time', targets=None):
        matrix = self.lengths if metric == 'distance' else self.weights
        native = native_shortest_paths(matrix, node_ids, targets)
        if native is not None:
            return native
        return dijkstra(matrix,
                        indices=node_ids, directed=True, return_predecessors=True)

    def expand(self, parents, start, finish):
        path = [int(finish)]
        while path[-1] != start:
            previous = int(parents[path[-1]])
            if previous < 0 or len(path) > len(self.pixels):
                raise ValueError("必到点不连通")
            path.append(previous)
        path.reverse()
        return path


def apply_edits(costs, edits=None):
    costs = costs.copy()
    closed_edits = np.zeros(costs.shape, np.uint8)
    height, width = costs.shape
    edits = edits or []
    for edit in edits:
        points = np.rint(edit['pixels']).astype(np.int32)
        if len(points) < 1 or not np.isfinite(points).all() or (points < 0).any() or (points[:, 0] >= width).any() or (points[:, 1] >= height).any():
            raise ValueError("修正区域超出地图")
        value = 0. if edit['kind'] == 'close' else float(edit.get('cost', 1.))
        radius = int(edit.get('radiusPx', 6))
        if not 1 <= radius <= 100 or value < 0 or not np.isfinite(value):
            raise ValueError("通行修正无效")
        if len(points) == 1:
            cv2.circle(costs, tuple(points[0]), radius, value, cv2.FILLED)
            cv2.circle(closed_edits, tuple(points[0]), radius, int(edit['kind'] == 'close'), cv2.FILLED)
        else:
            cv2.polylines(costs, [points], False, value, radius*2)
            cv2.polylines(closed_edits, [points], False, int(edit['kind'] == 'close'), radius*2)
            for p in (points[0], points[-1]):
                cv2.circle(costs, tuple(p), radius, value, cv2.FILLED)
                cv2.circle(closed_edits, tuple(p), radius, int(edit['kind'] == 'close'), cv2.FILLED)
    return costs, closed_edits


def build_graph(costs, registration, source_hash, edits=None, step=4, adaptive=True):
    costs, closed_edits = apply_edits(costs, edits)
    height, width = costs.shape
    edits = edits or []
    if not isinstance(step, int) or step < 1 or step > 16:
        raise ValueError('通行网格步长无效')
    if adaptive:
        graph = _quadtree_graph(costs, registration, source_hash, edits, step)
        graph.closed_edits = closed_edits
        return graph
    xx, yy = np.meshgrid(np.arange(step//2, width, step), np.arange(step//2, height, step))
    coarse_pixels = np.column_stack((xx.ravel(), yy.ravel()))
    selected = np.zeros((height, width), dtype=bool)
    selected[yy, xx] = True
    selected &= costs > 0
    cy, cx = np.nonzero(selected)
    candidates = np.column_stack((cx, cy))
    local, valid = registration.forward(candidates)
    pixels = candidates[valid]
    positions = local[valid]
    id_grid = np.full((height, width), -1, dtype=np.int32)
    id_grid[pixels[:, 1], pixels[:, 0]] = np.arange(len(pixels))
    if len(pixels) < 2:
        raise ValueError("配准范围内没有足够的可通行区域")
    rows, cols, weights, lengths = [], [], [], []
    offsets = [(dx, dy, pixels) for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1))] if adaptive or step == 1 else []
    if step > 1:
        offsets += [(dx*step, dy*step, coarse_pixels) for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1))]
    for dx, dy, starts in offsets:
        ends = starts+[dx, dy]
        inside = (ends[:, 0] >= 0) & (ends[:, 0] < width) & (ends[:, 1] >= 0) & (ends[:, 1] < height)
        p, q = starts[inside], ends[inside]
        a, b = id_grid[p[:, 1], p[:, 0]], id_grid[q[:, 1], q[:, 0]]
        keep = (a >= 0) & (b >= 0)
        if dx and dy:
            keep &= (id_grid[p[:, 1], q[:, 0]] >= 0) & (id_grid[q[:, 1], p[:, 0]] >= 0)
        a, b = a[keep], b[keep]
        clear = np.ones(len(a), dtype=bool)
        if not len(a):
            continue
        # Supersample every edge at native image resolution. A coarse graph
        # must not skip a one-pixel wall lying between two free cell centres.
        edge_cost = np.zeros(len(a))
        samples = 2*max(abs(dx), abs(dy))+1
        for ratio in np.linspace(0, 1, samples):
            p = np.rint(pixels[a]+(pixels[b]-pixels[a])*ratio).astype(int)
            sample = costs[p[:, 1], p[:, 0]]
            clear &= sample > 0
            edge_cost += sample/samples
        if dx and dy:
            # A long diagonal also has native-pixel corners BETWEEN its end
            # nodes. Checking only the two coarse axial neighbours misses
            # a thin L-shaped barrier in the middle of the edge.
            sx, sy = int(np.sign(dx)), int(np.sign(dy))
            for offset in range(abs(dx)):
                p = pixels[a]+[sx*offset, sy*offset]
                clear &= costs[p[:, 1], p[:, 0]+sx] > 0
                clear &= costs[p[:, 1]+sy, p[:, 0]] > 0
        a, b, edge_cost = a[clear], b[clear], edge_cost[clear]
        length = np.linalg.norm(positions[a]-positions[b], axis=1)
        rows.extend((a, b)); cols.extend((b, a))
        weights.extend((length*edge_cost, length*edge_cost)); lengths.extend((length, length))
    row = np.concatenate(rows) if rows else np.array([], dtype=np.int32)
    col = np.concatenate(cols) if cols else np.array([], dtype=np.int32)
    shape = (len(pixels), len(pixels))
    graph_weights = coo_matrix((np.concatenate(weights) if weights else [], (row, col)), shape=shape).tocsr()
    graph_lengths = coo_matrix((np.concatenate(lengths) if lengths else [], (row, col)), shape=shape).tocsr()
    content_hash = hashlib.sha256(json.dumps({'source': source_hash, 'registration': registration.as_dict(),
                                              'edits': edits, 'step': step, 'adaptive': adaptive, 'version': 2}, sort_keys=True).encode()
                                  +costs.tobytes()).hexdigest()[:20]
    graph = RasterGraph(graph_weights, graph_lengths, pixels, positions, costs, content_hash, step, adaptive)
    graph.closed_edits = closed_edits
    graph.owner = id_grid
    return graph


def _symmetric_csr(count, a, b, weights, lengths):
    """Weights and lengths of one undirected edge list as canonical CSR.

    A single sort shared by both matrices gives the same arrays as two COO
    conversions, without their scratch copies. Pairs are unique, so unlike
    COO conversion nothing could be summed; a repeated pair is an error.
    """
    row, col = np.concatenate((a, b)), np.concatenate((b, a))
    order = np.argsort(row.astype(np.int64)*count+col)  # unique keys: any sort gives one order
    row, col = row[order], col[order]
    if len(row) > 1 and np.any((row[1:] == row[:-1]) & (col[1:] == col[:-1])):
        raise ValueError('通行图含有重复连接')
    dtype = np.int32 if max(count, len(row)) < np.iinfo(np.int32).max else np.int64
    indptr = np.searchsorted(row, np.arange(count+1)).astype(dtype)
    col = col.astype(dtype, copy=False)
    del row
    def matrix(values):
        return csr_matrix((np.concatenate((values, values))[order], col.copy(), indptr.copy()), shape=(count, count))
    return matrix(weights), matrix(lengths)


def _uniform_shortcuts(costs, owners, pixels, positions, cell_sizes, terrain, registration):
    """Add 2:1 directions inside uniform ground without skipping pixel walls.

    Restrict each new segment to one affine registration piece, unless the
    entire registration is affine. Its displayed world segment then follows
    the same native-pixel line that was checked for obstacles and terrain.
    """
    height, width = costs.shape
    globally_affine = np.allclose(registration.target, affine_points(registration.affine, registration.source),
                                  rtol=0, atol=1e-9)
    pieces = None if globally_affine else registration.pieces(pixels)
    sources, targets, distances, weights = [], [], [], []
    for size in np.unique(cell_sizes).astype(int):
        ids = np.flatnonzero(cell_sizes == size)
        origin = np.full(2, (size-1)/2)
        for dx, dy in ((2, 1), (-2, 1), (1, 2), (-1, 2)):
            end = pixels[ids]+[dx*size, dy*size]
            at = np.floor(end+.5).astype(int)
            inside = (at[:, 0] >= 0) & (at[:, 0] < width) & (at[:, 1] >= 0) & (at[:, 1] < height)
            a, at, end = ids[inside], at[inside], end[inside]
            b = owners[at[:, 1], at[:, 0]]
            present = b >= 0
            a, b, end = a[present], b[present], end[present]
            same = (cell_sizes[b] == size) & np.all(pixels[b] == end, axis=1)
            if pieces is not None:
                same &= pieces[a] == pieces[b]
            a, b = a[same], b[same]
            if not len(a):
                continue
            # Check every pixel square touched by the segment, including
            # both sides of grid boundaries and diagonal corner contacts.
            base = np.rint(pixels[a]-origin).astype(int)
            offsets = segment_pixels(origin, origin+[dx*size, dy*size])
            clear = np.ones(len(a), dtype=bool)
            for ox, oy in offsets:
                x, y = base[:, 0]+ox, base[:, 1]+oy
                clear &= (owners[y, x] >= 0) & (costs[y, x] == terrain[a])
            a, b = a[clear], b[clear]
            length = np.linalg.norm(positions[a]-positions[b], axis=1)
            sources.append(a); targets.append(b); distances.append(length); weights.append(length*terrain[a])
    if not sources:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0), np.empty(0)
    return np.concatenate(sources), np.concatenate(targets), np.concatenate(distances), np.concatenate(weights)


def domain_signature(registration):
    """Distinguish a whole-sheet graph from the same fit limited to its landmarks."""
    if getattr(registration, 'outer', None) is None:
        return b''
    domain = getattr(registration, 'domain', None)
    return b'sheet:'+(b'all' if domain is None else hashlib.sha256(np.ascontiguousarray(domain, np.uint8).data).digest())


def _quadtree_graph(costs, registration, source_hash, edits, step):
    """Merge fully free homogeneous squares; split mixed cells to one pixel.

    Adjacency comes from actual native-pixel shared faces/corners. Thus a
    one-pixel gate and a short alternative passage survive even if the rest
    of the map uses larger cells. No blocked pixel is opened by coarsening.
    """
    if step & (step-1):
        raise ValueError('自适应网格步长必须是 1、2、4、8 或 16')
    height, width = costs.shape
    if getattr(registration, 'outer', None) is not None:
        # A whole-sheet registration routes over the printed map, not only
        # between the matched landmarks; the blank page margin stays out.
        domain = getattr(registration, 'domain', None)
        domain = np.ones((height, width), np.uint8) if domain is None else np.asarray(domain, np.uint8)
    else:
        if registration.tri is None:
            raise ValueError('缺少有效配准范围')
        domain = np.zeros((height, width), np.uint8)
        hull = cv2.convexHull(registration.source.astype(np.float32))
        cv2.fillConvexPoly(domain, np.rint(hull).astype(np.int32), 1)
        eroded = cv2.erode(domain, np.ones((3, 3), np.uint8))
        y, x = np.nonzero(domain-eroded)
        if len(x):
            domain[y, x] = registration.tri.find_simplex(np.column_stack((x, y))) >= 0
    padded_h = (height+step-1)//step*step
    padded_w = (width+step-1)//step*step
    padded = np.zeros((padded_h, padded_w), np.float32)
    padded[:height, :width] = np.where(domain, costs, 0)
    owners = np.full(padded.shape, -1, np.int32)
    centres, sizes, terrain_values = [], [], []
    count, size = 0, step
    while size:
        if size == 1:
            fresh = (padded > 0) & (owners < 0)
            yy, xx = np.nonzero(fresh)
            n_new = len(xx)
            if n_new:
                owners[yy, xx] = np.arange(count, count+n_new, dtype=np.int32)
                centres.append(np.column_stack((xx.astype(np.float64), yy.astype(np.float64))))
                sizes.append(np.ones(n_new, np.float32))
                terrain_values.append(padded[yy, xx])
                count += n_new
            break
        shape = (padded_h//size, size, padded_w//size, size)
        tiles = padded.reshape(shape)
        free_tiles = ((padded > 0) & (owners < 0)).reshape(shape)
        fresh = free_tiles.all(axis=(1, 3)) & ((tiles.max(axis=(1, 3))-tiles.min(axis=(1, 3))) < 1e-6)
        del free_tiles, tiles
        yy, xx = np.nonzero(fresh)
        n_new = len(xx)
        if n_new:
            ids = np.full(fresh.shape, -1, np.int32)
            ids[yy, xx] = np.arange(count, count+n_new, dtype=np.int32)
            expanded = np.repeat(np.repeat(ids, size, axis=0), size, axis=1)
            assigned = expanded >= 0
            owners[assigned] = expanded[assigned]
            centres.append(np.column_stack((xx*size+(size-1)/2, yy*size+(size-1)/2)))
            sizes.append(np.full(n_new, size, np.float32))
            terrain_values.append(padded[yy*size, xx*size])
            count += n_new
            del ids, expanded, assigned
        del fresh
        size //= 2
    del padded
    if count < 2:
        raise ValueError('配准范围内没有足够可通行区域')
    pixels = np.concatenate(centres)
    cell_sizes = np.concatenate(sizes)
    terrain = np.concatenate(terrain_values)
    positions, valid = registration.forward(pixels)
    if not valid.all():
        mapping = np.full(count, -1, np.int32)
        mapping[valid] = np.arange(int(valid.sum()))
        occupied = owners >= 0
        owners[occupied] = mapping[owners[occupied]]
        pixels, positions = pixels[valid], positions[valid]
        cell_sizes, terrain = cell_sizes[valid], terrain[valid]
        count = len(pixels)
    owners = owners[:height, :width]
    globally_affine = np.allclose(registration.target, affine_points(registration.affine, registration.source),
                                  rtol=0, atol=1e-9)
    pieces = None if globally_affine else registration.pieces(pixels)
    size_vals = np.unique(cell_sizes).astype(np.int32)
    sc_ptr = [0]
    sc_xy = []
    for s in size_vals.tolist():
        origin = np.full(2, (s-1)/2)
        for dx, dy in ((2, 1), (-2, 1), (1, 2), (-1, 2)):
            offs = segment_pixels(origin, origin+[dx*s, dy*s])
            sc_xy.append(offs.astype(np.int32))
            sc_ptr.append(sc_ptr[-1]+len(offs))
    sc_xy_arr = np.vstack(sc_xy) if sc_xy else np.empty((0, 2), np.int32)
    built = native.quadtree_csr(owners, costs, pixels, positions, cell_sizes, terrain, pieces,
                                size_vals, np.asarray(sc_ptr, np.int32), sc_xy_arr)
    if built is not None:
        indptr, col, edge_w, edge_l = built
        weighted = csr_matrix((edge_w, col, indptr), shape=(count, count))
        distances = csr_matrix((edge_l, col.copy(), indptr.copy()), shape=(count, count))
    else:
        keys = []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            sy, ty = slice(0, height-dy), slice(dy, height)
            sx = slice(max(0, -dx), min(width, width-dx))
            tx = slice(max(0, dx), min(width, width+dx))
            a, b = owners[sy, sx], owners[ty, tx]
            keep = (a >= 0) & (b >= 0) & (a != b)
            if dx and dy:
                keep &= (owners[sy, tx] >= 0) & (owners[ty, sx] >= 0)
            a, b = a[keep].astype(np.int64), b[keep].astype(np.int64)
            keys.append(np.minimum(a, b)*count+np.maximum(a, b))
            del a, b, keep
        pairs = np.concatenate(keys)
        del keys
        # Sorting in place and dropping repeats equals np.unique, several times
        # faster here and without its extra copies.
        pairs.sort()
        pairs = pairs[np.r_[True, pairs[1:] != pairs[:-1]]]
        a, b = (pairs//count).astype(np.int32), (pairs % count).astype(np.int32)
        del pairs
        lengths = np.linalg.norm(positions[a]-positions[b], axis=1)
        # The line between centres of adjacent square cells crosses their shared
        # face at this size ratio. Each leaf has a uniform terrain cost.
        weights = lengths*(terrain[a]*cell_sizes[a]+terrain[b]*cell_sizes[b])/(cell_sizes[a]+cell_sizes[b])
        sa, sb, slengths, sweights = _uniform_shortcuts(costs, owners, pixels, positions, cell_sizes, terrain, registration)
        a, b = np.concatenate((a, sa)), np.concatenate((b, sb))
        lengths, weights = np.concatenate((lengths, slengths)), np.concatenate((weights, sweights))
        weighted, distances = _symmetric_csr(count, a, b, weights, lengths)
        del a, b, lengths, weights, sa, sb, slengths, sweights
    digest = hashlib.sha256(json.dumps({'source': source_hash, 'registration': registration.as_dict(),
                                        'edits': edits, 'step': step, 'schema': ROUTING_SCHEMA}, sort_keys=True).encode())
    digest.update(domain_signature(registration))
    digest.update(np.ascontiguousarray(costs).data)  # same hash as appending tobytes(), without the copy
    result = RasterGraph(weighted, distances, pixels, positions, costs, digest.hexdigest()[:20], step, True)
    result.cell_sizes = cell_sizes
    result.owner = owners
    return result


def _estimated_arrival(graph, registration, endpoint, component, candidates, limit_m=150.):
    """The nearest ground the course can reach, for a target no rule could place.

    A class that has just been handed the map needs a route now. The circle
    stays where it is printed; the arrival is flagged as an estimate and can
    be corrected afterwards. It is the closest point of the connected
    network, so no wall or forbidden area is crossed to get there.
    """
    point = np.asarray(endpoint.get('approachPixel') or endpoint['pixel'], float)
    target, valid = registration.forward([endpoint['pixel']])
    if not valid[0] or not np.isfinite(point).all():
        return None
    base = getattr(graph, 'base_node_count', len(graph.pixels))
    if component is None:
        component = int(np.bincount(graph.components[:base]).argmax())
    node = next((n for c in candidates for n in [graph.node_at(np.asarray(c['pixel'], float), max_distance_px=1)]
                 if n is not None and graph.components[n] == component), None)
    if node is None:
        trees = graph.__dict__.setdefault('_component_trees', {})
        if component not in trees:
            trees.clear()  # one network at a time: these indexes are as large as the graph's own
            members = np.flatnonzero(graph.components[:base] == component)
            trees[component] = members, cKDTree(graph.pixels[members])
        members, tree = trees[component]
        if not len(members):
            return None
        node = int(members[tree.query(point)[1]])
    world = graph.local[node]
    offset = float(np.linalg.norm(world-target[0]))
    if offset > limit_m:
        return None
    return node, world, {'targetPixel': list(endpoint['pixel']), 'pixel': graph.pixels[node].astype(float).tolist(),
                         'method': 'nearest_reachable', 'automatic': True, 'estimated': True, 'offsetM': offset,
                         'surfaceId': 'ground', 'targetLocal': target[0]}


def plan_matrix(graph, controls, start_pixel, finish_pixel, registration, metric='time', start_surface=None, finish_surface=None,
                frame=None, estimates=False):
    frame = frame or Frame()
    endpoints = [{'id': 'start', 'pixel': start_pixel, 'surfaceId': start_surface}, *controls,
                 {'id': 'finish', 'pixel': finish_pixel, 'surfaceId': finish_surface}]
    nodes, points, unresolved, approaches, moved = [], [], [], [], []
    start_component = None
    resolver = getattr(graph, 'access_resolver', None)
    for endpoint in endpoints:
        pixel = endpoint.get('approachPixel') or endpoint['pixel']
        surface = None
        try:
            surface = graph.resolve_surface(pixel, endpoint.get('surfaceId'))
            endpoint = {**endpoint, 'surfaceId': surface}
            if resolver is not None and surface == 'ground' and endpoint['id'] not in ('start', 'finish'):
                resolved = resolver.resolve(endpoint, start_component)
                node, pixel = resolved['node'], resolved['pixel']
                world = np.array([resolved['local']])
                exact, valid = registration.forward([endpoint['pixel']])
                approaches.append({'controlId': endpoint['id'], 'targetPixel': list(endpoint['pixel']),
                                   'pixel': pixel, 'method': resolved['method'], 'automatic': resolved['automatic'],
                                   'offsetM': float(np.linalg.norm(world[0]-exact[0])) if valid[0] else None,
                                   'surfaceId': surface,
                                   'lnglat': frame.to_lnglat(world[0]).tolist(),
                                   'targetLnglat': frame.to_lnglat(exact[0]).tolist() if valid[0] else None})
                endpoint = {**endpoint, 'approachPixel': pixel}
            else:
                world, inside = registration.forward([pixel])
                if not inside[0]:
                    raise ValueError("点位超出配准有效范围")
                node = graph.snap(pixel, surface_id=surface)
                if endpoint['id'] not in ('start', 'finish'):
                    exact, valid = registration.forward([endpoint['pixel']])
                    approaches.append({'controlId': endpoint['id'], 'targetPixel': list(endpoint['pixel']),
                        'pixel': list(pixel), 'method': 'layer_position' if surface != 'ground' else 'exact', 'automatic': False,
                        'surfaceId': surface, 'offsetM': float(np.linalg.norm(world[0]-exact[0])) if valid[0] else None,
                        'lnglat': frame.to_lnglat(world[0]).tolist(), 'targetLnglat': frame.to_lnglat(exact[0]).tolist() if valid[0] else None})
            if endpoint['id'] == 'start':
                sizes = np.bincount(graph.components[:getattr(graph, 'base_node_count', len(graph.pixels))])
                if estimates and graph.components[node] < len(sizes) and sizes[graph.components[node]] < .2*sizes.max():
                    # An enclosed forecourt must not pull every target into it.
                    raise ValueError('所选位置在一小块封闭区域内')
                start_component = graph.components[node]
            endpoints[len(nodes)] = endpoint
            nodes.append(node)
            points.append(world[0])
        except ValueError as exc:
            issue = {'id': endpoint['id'], 'message': str(exc)}
            candidates = []
            if resolver is not None and endpoint.get('surfaceId', 'ground') in (None, 'ground') and endpoint['id'] not in ('start', 'finish'):
                candidates = resolver.review_candidates(endpoint, start_component)
                if candidates:
                    issue['candidates'] = candidates
            # Which level a point on a bridge or underpass means stays the teacher's choice.
            estimate = _estimated_arrival(graph, registration, endpoint, start_component, candidates) if estimates and surface == 'ground' else None
            if estimate is None:
                unresolved.append(issue)
                continue
            node, world, record = estimate
            target = record.pop('targetLocal')
            if endpoint['id'] in ('start', 'finish'):
                moved.append({'id': endpoint['id'], 'offsetM': record['offsetM'], 'message': str(exc)})
            else:
                approaches.append({**record, 'controlId': endpoint['id'], 'reason': str(exc), 'choices': candidates,
                                   'lnglat': frame.to_lnglat(world).tolist(), 'targetLnglat': frame.to_lnglat(target).tolist()})
            if endpoint['id'] == 'start':
                start_component = graph.components[node]
            endpoints[len(nodes)] = {**endpoint, 'surfaceId': 'ground', 'approachPixel': record['pixel']}
            nodes.append(node)
            points.append(world)
    if resolver is not None:
        resolver.release()
    if unresolved:
        return {'unresolved': unresolved, 'approaches': approaches}
    # A start or finish chosen by eye can sit in a pocket beside the network
    # the course uses; it is moved like any other estimated arrival.
    for index, endpoint in enumerate(endpoints if estimates else []):
        if graph.components[nodes[index]] != graph.components[nodes[0]] and endpoint['surfaceId'] == 'ground':
            estimate = _estimated_arrival(graph, registration, endpoint, graph.components[nodes[0]], [])
            if estimate is not None:
                nodes[index], points[index], record = estimate
                endpoints[index] = {**endpoint, 'surfaceId': 'ground', 'approachPixel': record['pixel']}
                target, reason = record.pop('targetLocal'), '该位置与课程其余部分不连通'
                if endpoint['id'] in ('start', 'finish'):
                    moved.append({'id': endpoint['id'], 'offsetM': record['offsetM'], 'message': reason})
                else:
                    approaches[:] = [a for a in approaches if a['controlId'] != endpoint['id']]
                    approaches.append({**record, 'controlId': endpoint['id'], 'reason': reason, 'choices': [],
                                       'lnglat': frame.to_lnglat(points[index]).tolist(), 'targetLnglat': frame.to_lnglat(target).tolist()})
    components = [int(graph.components[n]) for n in nodes]
    if len(set(components)) != 1:
        counts = np.bincount(graph.components)
        return {'unresolved': [{'id': e['id'], 'message': f'位于独立通行区域（{int(counts[c])} 个节点），检查门洞或目标的到访侧'}
                               for e, c in zip(endpoints, components) if c != components[0]], 'approaches': approaches}
    distances, parents = graph.shortest_paths(nodes, metric, targets=nodes)
    connectors = np.linalg.norm(np.asarray(points)-graph.local[nodes], axis=1)
    factors = []
    for endpoint in endpoints:
        factors.append(graph.cost_at(endpoint.get('approachPixel') or endpoint['pixel'], endpoint['surfaceId']))
    from .elevation_routing import connector_weights
    outward, inward = connector_weights(graph, np.asarray(points), nodes,
        [endpoint['surfaceId'] for endpoint in endpoints], connectors, connectors*np.asarray(factors))
    costs_out, costs_in = (connectors, connectors) if metric == 'distance' else (outward, inward)
    matrix = distances[:, nodes] + costs_out[:, None] + costs_in[None, :]
    np.fill_diagonal(matrix, 0.)
    return {'matrix': matrix, 'parents': parents, 'nodes': nodes, 'endpoints': endpoints,
            'world': np.asarray(points), 'connectors': connectors,
            'connectorWeights': connectors*np.asarray(factors), 'connectorOutWeights': outward,
            'connectorInWeights': inward, 'unresolved': [], 'approaches': approaches, 'moved': moved}


def expand_route(graph, bundle, order, frame=None):
    frame = frame or Frame()
    positions, node_ids, edge_ids, legs, position_surfaces, transitions = [], [], [], [], [], []
    distance = 0.
    travel_weight = 0.
    for a, b in zip(order, order[1:]):
        start_index, before_distance, before_weight = len(positions), distance, travel_weight
        start, finish = bundle['nodes'][a], bundle['nodes'][b]
        path = graph.expand(bundle['parents'][a], start, finish)
        positions.append(bundle['world'][a].tolist())
        positions.extend(graph.local[path].tolist())
        positions.append(bundle['world'][b].tolist())
        position_surfaces.extend([bundle['endpoints'][a].get('surfaceId', 'ground'),
                                  *[graph.surface_for_node(node) for node in path],
                                  bundle['endpoints'][b].get('surfaceId', 'ground')])
        node_ids.extend(path)
        # Scalar indexing of a sparse matrix costs far more than the edge itself.
        along = (np.asarray(graph.lengths[path[:-1], path[1:]]).ravel().tolist(),
                 np.asarray(graph.weights[path[:-1], path[1:]]).ravel().tolist()) if len(path) > 1 else ((), ())
        for index, (u, v) in enumerate(zip(path, path[1:])):
            edge_ids.append([u, v])
            distance += along[0][index]
            travel_weight += along[1][index]
            portal = getattr(graph, 'portal_edges', {}).get((u, v))
            if portal:
                transitions.append({'portalId': portal['id'], 'label': portal.get('label') or '换层入口',
                    'fromSurface': portal['fromSurface'], 'toSurface': portal['toSurface'], 'index': start_index+index+2,
                    'lnglat': frame.to_lnglat(portal['local']).tolist(), 'lengthM': portal['lengthM'],
                    'travelWeightM': portal['travelWeightM']})
        distance += float(bundle['connectors'][a]+bundle['connectors'][b])
        travel_weight += float(bundle.get('connectorOutWeights', bundle['connectorWeights'])[a]+
                               bundle.get('connectorInWeights', bundle['connectorWeights'])[b])
        legs.append({'fromId': bundle['endpoints'][a]['id'], 'toId': bundle['endpoints'][b]['id'],
                     'startIndex': start_index, 'endIndex': len(positions)-1,
                     'distanceM': distance-before_distance, 'travelWeightM': travel_weight-before_weight})
    sections = []
    for index, surface in enumerate(position_surfaces):
        if sections and sections[-1]['surfaceId'] == surface:
            sections[-1]['endIndex'] = index
        else:
            data = graph.surface_info(surface)
            sections.append({'surfaceId': surface, 'label': data['label'], 'level': data['level'],
                             'startIndex': index, 'endIndex': index})
    from .elevation_routing import profile
    from .travel import profile as travel_profile
    heights = profile(graph, positions, position_surfaces)
    speed = travel_profile(graph, positions, position_surfaces)
    return {'geometry': frame.to_lnglat(positions).tolist(), 'localGeometry': positions,
            'distanceM': distance, 'travelWeightM': travel_weight, 'nodeIds': node_ids, 'edgeIds': edge_ids,
            'legs': legs, 'surfaceSections': sections, 'transitions': transitions,
            **({'elevation': heights} if heights is not None else {}),
            **({'speedLearning': speed} if speed is not None else {})}
