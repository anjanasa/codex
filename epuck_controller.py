# Improved version of the e‑puck controller using 16-wall lidar mapping.
import math
import cv2
import numpy as np
from controller import Robot
import heapq

# -----------------------------------------------------------------------------
# 1. INITIALIZATION & CONSTANTS
# -----------------------------------------------------------------------------

robot = Robot()
timestep_ms = int(robot.getBasicTimeStep())
timestep = timestep_ms / 1000.0

tile_length = 0.25
wheel_radius = 0.0205
grid_size = 12

# --- 16-wall lidar thresholds ---
NEAR_WALL_MAX = 0.20
FAR_ORTHO_MIN = 0.30
FAR_ORTHO_MAX = 0.45
FAR_DIAG_MIN = 0.22
FAR_DIAG_MAX = 0.35

emitter = robot.getDevice('emitter_2')
cam = robot.getDevice('camera')
gps = robot.getDevice('gps')
compass = robot.getDevice('compass')
lidar = robot.getDevice('lidar')
left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')

left_ps = left_motor.getPositionSensor()
right_ps = right_motor.getPositionSensor()
left_ps.enable(timestep_ms)
right_ps.enable(timestep_ms)

gps.enable(timestep_ms)
compass.enable(timestep_ms)
lidar.enablePointCloud()
lidar.disable()
cam.disable()

robot.step(timestep_ms)
initial_heading = 0.0
if compass:
    initial_vals = compass.getValues()
    initial_heading = math.atan2(initial_vals[0], initial_vals[1])

left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)


def steps_for_distance(distance: float, angular_speed: float) -> int:
    linear_speed = abs(angular_speed) * wheel_radius
    if linear_speed <= 0.0:
        return 0
    travel_time = distance / linear_speed
    return max(1, int(round(travel_time / timestep)))


def send_message(message_string):
    binary_data = message_string.encode('utf-8')
    result = emitter.send(binary_data)
    return result == 1


# -----------------------------------------------------------------------------
# 2. ARUCO TAG DETECTION
# -----------------------------------------------------------------------------

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)


def scan_aruco_tag(wall_threshold: float = 0.3, scan_distance: float = 0.2) -> tuple:
    def detect_once() -> tuple:
        cam.enable(timestep_ms)
        robot.step(timestep_ms)
        raw = cam.getImage()
        cam.disable()
        if not raw:
            return None, None, None, None
        img = np.frombuffer(raw, np.uint8).reshape((cam.getHeight(), cam.getWidth(), 4))
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            tag_id = int(ids[0][0])
            binary_str = format(tag_id, '08b')
            x = (tag_id >> 4) & 0x0F
            y = tag_id & 0x0F
            return x, y, tag_id, binary_str
        return None, None, None, None

    lidar.enable(timestep_ms)
    robot.step(timestep_ms)
    turns = 0

    for attempt in range(4):
        if attempt > 0:
            robot.step(timestep_ms)
        wall_map = scan_16_wall_map()
        front_is_wall = wall_map and wall_map.get('Center_Front_Wall') == 'WALL'

        if front_is_wall:
            move_distance(-scan_distance)
            result = detect_once()
            move_distance(scan_distance)

            if result[2] is not None:
                for _ in range(turns):
                    turn_left_90(correct=False)
                lidar.disable()
                return result

        turn_right_90(correct=False)
        turns += 1

    for _ in range(turns):
        turn_left_90(correct=False)
    lidar.disable()

    return None, None, None, None


# -----------------------------------------------------------------------------
# 3. MOVEMENT PRIMITIVES
# -----------------------------------------------------------------------------


def move_distance(distance: float, speed: float = 2.0) -> None:
    rotation = distance / wheel_radius
    current_left = left_ps.getValue()
    current_right = right_ps.getValue()
    target_left = current_left + rotation
    target_right = current_right + rotation
    vel = abs(speed)
    left_motor.setVelocity(vel)
    right_motor.setVelocity(vel)
    left_motor.setPosition(target_left)
    right_motor.setPosition(target_right)
    while True:
        if robot.step(timestep_ms) == -1:
            return
        if abs(left_ps.getValue() - target_left) < 0.01 and abs(right_ps.getValue() - target_right) < 0.01:
            break
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    robot.step(timestep_ms)
    left_motor.setPosition(float('inf'))
    right_motor.setPosition(float('inf'))


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def turn_left_90(correct: bool = True, tolerance: float = 0.05) -> None:
    vals = compass.getValues()
    current_heading_local = math.atan2(vals[0], vals[1])
    target_heading = normalize_angle(current_heading_local + math.pi / 2)
    left_motor.setVelocity(-2.0)
    right_motor.setVelocity(2.0)
    while True:
        if robot.step(timestep_ms) == -1:
            break
        vals = compass.getValues()
        heading = math.atan2(vals[0], vals[1])
        error = normalize_angle(heading - target_heading)
        if abs(error) < tolerance:
            break
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    if correct:
        robot.step(timestep_ms)
        vals = compass.getValues()
        current_heading_local = math.atan2(vals[0], vals[1])
        rel_angle = normalize_angle(current_heading_local - initial_heading)
        multiples = [0.0, math.pi / 2, math.pi, -math.pi / 2, -math.pi]
        closest = min(multiples, key=lambda x: abs(normalize_angle(rel_angle - x)))
        offset = normalize_angle(rel_angle - closest)
        if abs(offset) > tolerance:
            correction_speed = 0.8 if offset > 0 else -0.8
            left_motor.setVelocity(-correction_speed)
            right_motor.setVelocity(correction_speed)
            while True:
                if robot.step(timestep_ms) == -1:
                    break
                vals = compass.getValues()
                current_heading_local = math.atan2(vals[0], vals[1])
                rel_angle = normalize_angle(current_heading_local - initial_heading)
                offset = normalize_angle(rel_angle - closest)
                if abs(offset) < tolerance:
                    break
            left_motor.setVelocity(0.0)
            right_motor.setVelocity(0.0)


def turn_right_90(correct: bool = True, tolerance: float = 0.05) -> None:
    vals = compass.getValues()
    current_heading_local = math.atan2(vals[0], vals[1])
    target_heading = normalize_angle(current_heading_local - math.pi / 2)
    left_motor.setVelocity(2.0)
    right_motor.setVelocity(-2.0)
    while True:
        if robot.step(timestep_ms) == -1:
            break
        vals = compass.getValues()
        heading = math.atan2(vals[0], vals[1])
        error = normalize_angle(heading - target_heading)
        if abs(error) < tolerance:
            break
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    if correct:
        robot.step(timestep_ms)
        vals = compass.getValues()
        current_heading_local = math.atan2(vals[0], vals[1])
        rel_angle = normalize_angle(current_heading_local - initial_heading)
        multiples = [0.0, math.pi / 2, math.pi, -math.pi / 2, -math.pi]
        closest = min(multiples, key=lambda x: abs(normalize_angle(rel_angle - x)))
        offset = normalize_angle(rel_angle - closest)
        if abs(offset) > tolerance:
            correction_speed = 0.8 if offset > 0 else -0.8
            left_motor.setVelocity(correction_speed)
            right_motor.setVelocity(-correction_speed)
            while True:
                if robot.step(timestep_ms) == -1:
                    break
                vals = compass.getValues()
                current_heading_local = math.atan2(vals[0], vals[1])
                rel_angle = normalize_angle(current_heading_local - initial_heading)
                offset = normalize_angle(rel_angle - closest)
                if abs(offset) < tolerance:
                    break
            left_motor.setVelocity(0.0)
            right_motor.setVelocity(0.0)


def move_forward_tiles(num_tiles: int, speed: float = 3.0) -> None:
    steps_per_tile = steps_for_distance(tile_length, speed)
    for _ in range(num_tiles):
        left_motor.setVelocity(speed)
        right_motor.setVelocity(speed)
        for _ in range(steps_per_tile):
            if robot.step(timestep_ms) == -1:
                return
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)
        robot.step(timestep_ms)


def adjust_to_wall(target_distance: float = 0.128, tolerance: float = 0.02,
                   check_wall: bool = True, wall_threshold: float = 0.3) -> None:
    lidar.enable(timestep_ms)
    robot.step(timestep_ms)
    if check_wall:
        wall_map = scan_16_wall_map()
        if not wall_map or wall_map.get('Center_Front_Wall') != 'WALL':
            lidar.disable()
            return

    max_speed = 1.5
    min_speed = 0.2
    while True:
        if robot.step(timestep_ms) == -1:
            break
        values = lidar.getRangeImage()
        if not values:
            continue
        center = len(values) // 2
        front = values[center]
        if math.isinf(front) or front > wall_threshold:
            break
        error = front - target_distance
        if abs(error) <= tolerance:
            break
        speed = max(min_speed, min(max_speed, abs(error) * 5))
        if error > 0:
            left_motor.setVelocity(speed)
            right_motor.setVelocity(speed)
        else:
            left_motor.setVelocity(-speed)
            right_motor.setVelocity(-speed)
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    lidar.disable()


def adjust_to_side_wall(wall_threshold: float = 0.25) -> None:
    turn_left_90(correct=True)
    if check_wall_ahead(threshold=wall_threshold):
        adjust_to_wall()
        turn_right_90(correct=True)
        return

    turn_right_90(correct=True)
    turn_right_90(correct=True)
    if check_wall_ahead(threshold=wall_threshold):
        adjust_to_wall()
        turn_left_90(correct=True)
        return

    turn_left_90(correct=True)


#----------------------------------------------
# 16-wall scan + wall model updates
#----------------------------------------------

def get_avg_dist(sector):
    valid_rays = [r for r in sector if r != float('inf') and r > 0]
    return sum(valid_rays) / len(valid_rays) if valid_rays else float('inf')


def scan_16_walls(ranges, f, n):
    walls = {}

    s_front = ranges[int(170 * f): int(190 * f)]
    s_back = ranges[int(350 * f):n] + ranges[0:int(10 * f)]
    s_left = ranges[int(80 * f): int(100 * f)]
    s_right = ranges[int(260 * f): int(280 * f)]

    s_f_nl = ranges[int(150 * f): int(160 * f)]
    s_f_nr = ranges[int(200 * f): int(210 * f)]

    s_b_nl = ranges[int(20 * f): int(30 * f)]
    s_b_nr = ranges[int(330 * f): int(340 * f)]

    s_l_nf = ranges[int(110 * f): int(120 * f)]
    s_l_nb = ranges[int(60 * f): int(70 * f)]

    s_r_nf = ranges[int(240 * f): int(250 * f)]
    s_r_nb = ranges[int(290 * f): int(300 * f)]

    if get_avg_dist(s_front) < NEAR_WALL_MAX:
        walls['Center_Front_Wall'] = 'WALL'
        walls['Front_Neighbor_Front_Wall'] = 'UNKNOWN'
        walls['Front_Neighbor_Left_Wall'] = 'UNKNOWN'
        walls['Front_Neighbor_Right_Wall'] = 'UNKNOWN'
    else:
        walls['Center_Front_Wall'] = 'OPEN'
        walls['Front_Neighbor_Front_Wall'] = 'WALL' if (FAR_ORTHO_MIN < get_avg_dist(s_front) < FAR_ORTHO_MAX) else 'OPEN'
        walls['Front_Neighbor_Left_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_f_nl) < FAR_DIAG_MAX) else 'OPEN'
        walls['Front_Neighbor_Right_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_f_nr) < FAR_DIAG_MAX) else 'OPEN'

    if get_avg_dist(s_back) < NEAR_WALL_MAX:
        walls['Center_Back_Wall'] = 'WALL'
        walls['Back_Neighbor_Back_Wall'] = 'UNKNOWN'
        walls['Back_Neighbor_Left_Wall'] = 'UNKNOWN'
        walls['Back_Neighbor_Right_Wall'] = 'UNKNOWN'
    else:
        walls['Center_Back_Wall'] = 'OPEN'
        walls['Back_Neighbor_Back_Wall'] = 'WALL' if (FAR_ORTHO_MIN < get_avg_dist(s_back) < FAR_ORTHO_MAX) else 'OPEN'
        walls['Back_Neighbor_Left_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_b_nl) < FAR_DIAG_MAX) else 'OPEN'
        walls['Back_Neighbor_Right_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_b_nr) < FAR_DIAG_MAX) else 'OPEN'

    if get_avg_dist(s_left) < NEAR_WALL_MAX:
        walls['Center_Left_Wall'] = 'WALL'
        walls['Left_Neighbor_Left_Wall'] = 'UNKNOWN'
        walls['Left_Neighbor_Front_Wall'] = 'UNKNOWN'
        walls['Left_Neighbor_Back_Wall'] = 'UNKNOWN'
    else:
        walls['Center_Left_Wall'] = 'OPEN'
        walls['Left_Neighbor_Left_Wall'] = 'WALL' if (FAR_ORTHO_MIN < get_avg_dist(s_left) < FAR_ORTHO_MAX) else 'OPEN'
        walls['Left_Neighbor_Front_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_l_nf) < FAR_DIAG_MAX) else 'OPEN'
        walls['Left_Neighbor_Back_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_l_nb) < FAR_DIAG_MAX) else 'OPEN'

    if get_avg_dist(s_right) < NEAR_WALL_MAX:
        walls['Center_Right_Wall'] = 'WALL'
        walls['Right_Neighbor_Right_Wall'] = 'UNKNOWN'
        walls['Right_Neighbor_Front_Wall'] = 'UNKNOWN'
        walls['Right_Neighbor_Back_Wall'] = 'UNKNOWN'
    else:
        walls['Center_Right_Wall'] = 'OPEN'
        walls['Right_Neighbor_Right_Wall'] = 'WALL' if (FAR_ORTHO_MIN < get_avg_dist(s_right) < FAR_ORTHO_MAX) else 'OPEN'
        walls['Right_Neighbor_Front_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_r_nf) < FAR_DIAG_MAX) else 'OPEN'
        walls['Right_Neighbor_Back_Wall'] = 'WALL' if (FAR_DIAG_MIN < get_avg_dist(s_r_nb) < FAR_DIAG_MAX) else 'OPEN'

    return walls


def scan_16_wall_map():
    lidar.enable(timestep_ms)
    robot.step(timestep_ms)
    ranges = lidar.getRangeImage()
    lidar.disable()
    if not ranges:
        return None
    n = len(ranges)
    f = n / 360
    return scan_16_walls(ranges, f, n)


def rotate_local_to_world(dx: int, dy: int, heading: int) -> tuple[int, int]:
    if heading == 0:
        return dx, dy
    if heading == 1:
        return dy, -dx
    if heading == 2:
        return -dx, -dy
    return -dy, dx


def get_wall_id(node_a, node_b):
    return tuple(sorted([node_a, node_b]))


def within_grid(cell):
    return 0 <= cell[0] < grid_size and 0 <= cell[1] < grid_size


def update_known_walls_from_scan(wall_map):
    global known_walls

    wall_to_cells = {
        'Center_Front_Wall': ((0, 0), (0, 1)),
        'Center_Back_Wall': ((0, 0), (0, -1)),
        'Center_Left_Wall': ((0, 0), (-1, 0)),
        'Center_Right_Wall': ((0, 0), (1, 0)),

        'Front_Neighbor_Front_Wall': ((0, 1), (0, 2)),
        'Front_Neighbor_Left_Wall': ((0, 1), (-1, 1)),
        'Front_Neighbor_Right_Wall': ((0, 1), (1, 1)),

        'Back_Neighbor_Back_Wall': ((0, -1), (0, -2)),
        'Back_Neighbor_Left_Wall': ((0, -1), (-1, -1)),
        'Back_Neighbor_Right_Wall': ((0, -1), (1, -1)),

        'Left_Neighbor_Left_Wall': ((-1, 0), (-2, 0)),
        'Left_Neighbor_Front_Wall': ((-1, 0), (-1, 1)),
        'Left_Neighbor_Back_Wall': ((-1, 0), (-1, -1)),

        'Right_Neighbor_Right_Wall': ((1, 0), (2, 0)),
        'Right_Neighbor_Front_Wall': ((1, 0), (1, 1)),
        'Right_Neighbor_Back_Wall': ((1, 0), (1, -1)),
    }

    for key, state in wall_map.items():
        if state != 'WALL' or key not in wall_to_cells:
            continue

        a_local, b_local = wall_to_cells[key]
        a_rot = rotate_local_to_world(a_local[0], a_local[1], current_heading)
        b_rot = rotate_local_to_world(b_local[0], b_local[1], current_heading)
        a_world = (current_x + a_rot[0], current_y + a_rot[1])
        b_world = (current_x + b_rot[0], current_y + b_rot[1])

        if within_grid(a_world) and within_grid(b_world):
            known_walls.add(get_wall_id(a_world, b_world))


#----------------------------------------------
# Navigation Primitives
#----------------------------------------------
def turn_to_heading(target_h: int):
    global current_heading
    diff = (target_h - current_heading) % 4

    if diff == 1:
        turn_left_90()
    elif diff == 2:
        turn_left_90()
        turn_left_90()
    elif diff == 3:
        turn_right_90()

    current_heading = target_h


def check_wall_ahead(threshold: float = 0.18) -> bool:
    wall_map = scan_16_wall_map()
    if not wall_map:
        return False
    return wall_map.get('Center_Front_Wall') == 'WALL'


def get_heuristic(node, target):
    return abs(node[0] - target[0]) + abs(node[1] - target[1])


def get_shortest_path_astar(start, target, grid_size_local=12):
    queue = [(get_heuristic(start, target), 0, start, [start])]
    visited_costs = {start: 0}

    while queue:
        f, g, current_node, path = heapq.heappop(queue)
        if current_node == target:
            return path

        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            next_node = (current_node[0] + dx, current_node[1] + dy)
            if not (0 <= next_node[0] < grid_size_local and 0 <= next_node[1] < grid_size_local):
                continue

            wall_boundary = get_wall_id(current_node, next_node)
            if wall_boundary in known_walls:
                continue

            new_g = g + 1
            if next_node not in visited_costs or new_g < visited_costs[next_node]:
                visited_costs[next_node] = new_g
                new_f = new_g + get_heuristic(next_node, target)
                heapq.heappush(queue, (new_f, new_g, next_node, path + [next_node]))

    return None


def get_shortest_path_bfs(start, target, grid_size_local=12):
    from collections import deque

    if start == target:
        return [start]

    queue = deque([(start, [start])])
    visited = {start}

    while queue:
        current_node, path = queue.popleft()
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            next_node = (current_node[0] + dx, current_node[1] + dy)
            if not (0 <= next_node[0] < grid_size_local and 0 <= next_node[1] < grid_size_local):
                continue
            wall_boundary = get_wall_id(current_node, next_node)
            if wall_boundary in known_walls:
                continue
            if next_node in visited:
                continue
            new_path = path + [next_node]
            if next_node == target:
                return new_path
            visited.add(next_node)
            queue.append((next_node, new_path))
    return None


def get_target_heading(current_node, next_node):
    dx = next_node[0] - current_node[0]
    dy = next_node[1] - current_node[1]

    if dy == 1:
        return 0
    if dx == 1:
        return 1
    if dy == -1:
        return 2
    if dx == -1:
        return 3
    return 0


def navigate_to_target(target_x, target_y):
    global current_x, current_y, current_heading
    straight_tiles_count = 0

    while (current_x, current_y) != (target_x, target_y):
        wall_map = scan_16_wall_map()
        if wall_map:
            update_known_walls_from_scan(wall_map)

        path = get_shortest_path_bfs((current_x, current_y), (target_x, target_y), grid_size)

        if not path or len(path) < 2:
            return False

        next_node = path[1]
        target_h = get_target_heading((current_x, current_y), next_node)

        if target_h != current_heading:
            turn_to_heading(target_h)
            straight_tiles_count = 0

        wall_map = scan_16_wall_map()
        if wall_map:
            update_known_walls_from_scan(wall_map)
            if wall_map.get('Center_Front_Wall') == 'WALL':
                adjust_to_wall()
                straight_tiles_count = 0
                continue

        move_forward_tiles(1)
        current_x, current_y = next_node
        straight_tiles_count += 1

        # 16-wall mapping assumes robot is centered in tile.
        # Light periodic recentering helps reduce ghost walls.
        if straight_tiles_count >= 3:
            adjust_to_side_wall()
            straight_tiles_count = 0

    print(f"Reached coordinate: ({target_x}, {target_y})")
    return True


# -----------------------------------------------------------------------------
# 4. MAIN EXECUTION
# -----------------------------------------------------------------------------

current_x = 0
current_y = 0
current_heading = 0
known_walls = set()


def detect_final_wall_color() -> str:
    cam.enable(timestep_ms)
    robot.step(timestep_ms)
    robot.step(timestep_ms)

    raw = cam.getImage()
    cam.disable()

    if not raw:
        return 'Unknown'

    img = np.frombuffer(raw, np.uint8).reshape((cam.getHeight(), cam.getWidth(), 4))
    h, w = img.shape[:2]

    center_patch = img[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]
    mean_color = cv2.mean(center_patch)
    b, g, r = mean_color[0], mean_color[1], mean_color[2]

    if max(r, g, b) < 60:
        return 'Black'
    if r > g and r > b:
        return 'Red'
    if g > r and g > b:
        return 'Green'
    if b > r and b > g:
        return 'Blue'

    return 'Unknown'


def main() -> None:
    global current_x, current_y

    robot.step(timestep_ms)

    while not check_wall_ahead():
        move_forward_tiles(1)
        current_y += 1

    adjust_to_wall()

    while robot.step(timestep_ms) != -1:
        wall_map = scan_16_wall_map()
        if wall_map:
            update_known_walls_from_scan(wall_map)

        x, y, tag_id, binary_str = scan_aruco_tag()

        if tag_id is not None:
            print(f"Decoded (X, Y) Coordinates: ({x}, {y})")

            if x == current_x and y == current_y:
                break

            success = navigate_to_target(x, y)
            if not success:
                break
        else:
            break

    color = detect_final_wall_color()
    print(f"Final Wall Color: {color}")
    send_message(color)
    print('Time taken:', robot.getTime())


if __name__ == '__main__':
    main()
