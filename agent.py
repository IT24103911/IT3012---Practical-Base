from collections import deque
import heapq
import math

class SearchAgent:
    """Goal-based search agent using BFS, DFS, UCS and A*."""

    def __init__(self):
        self.plan = []
        self.active_algo = "BFS"

    def get_neighbors(self, state, grid_size, walls):

        x, y = state
        width, height = grid_size

        possible_moves = [
            ("Up", (x, y + 1)),
            ("Down", (x, y - 1)),
            ("Left", (x - 1, y)),
            ("Right", (x + 1, y))
        ]

        neighbors = []

        for action, next_state in possible_moves:

            nx, ny = next_state

            if (
                0 <= nx < width
                and 0 <= ny < height
                and next_state not in walls
            ):
                neighbors.append(
                    (next_state, action)
                )

        return neighbors

    def manhattan_distance(self, pos, goal):
        """Calculate Manhattan Distance."""

        return (
            abs(pos[0] - goal[0])
            + abs(pos[1] - goal[1])
        )


    def euclidean_distance(self, pos, goal):
        """Calculate Euclidean Distance."""

        return math.sqrt(
            (pos[0] - goal[0]) ** 2
            + (pos[1] - goal[1]) ** 2
        )


    def bfs_search(
        self,
        start,
        goal,
        grid_size,
        walls
    ):

        frontier = deque()

        frontier.append(
            (start, [])
        )

        reached = {start}

        while frontier:

            state, path = frontier.popleft()

            if state == goal:
                return path

            for next_state, action in self.get_neighbors(
                state,
                grid_size,
                walls
            ):

                if next_state not in reached:

                    reached.add(next_state)

                    new_path = path + [action]

                    frontier.append(
                        (next_state, new_path)
                    )

        return []


    def dfs_search(
        self,
        start,
        goal,
        grid_size,
        walls
    ):

        frontier = [
            (start, [])
        ]

        reached = {start}

        while frontier:

            state, path = frontier.pop()

            if state == goal:
                return path

            for next_state, action in self.get_neighbors(
                state,
                grid_size,
                walls
            ):

                if next_state not in reached:

                    reached.add(next_state)

                    new_path = path + [action]

                    frontier.append(
                        (next_state, new_path)
                    )

        return []

    def ucs_search(
        self,
        start,
        goal,
        grid_size,
        walls
    ):

        frontier = []

        heapq.heappush(
            frontier,
            (0, start, [])
        )

        reached = {
            start: 0
        }

        while frontier:

            cost, state, path = heapq.heappop(
                frontier
            )

            if state == goal:
                return path

            for next_state, action in self.get_neighbors(
                state,
                grid_size,
                walls
            ):

                new_cost = cost + 1

                if (
                    next_state not in reached
                    or new_cost < reached[next_state]
                ):

                    reached[next_state] = new_cost

                    new_path = path + [action]

                    heapq.heappush(
                        frontier,
                        (
                            new_cost,
                            next_state,
                            new_path
                        )
                    )

        return []


    def astar_search(
        self,
        start_pos,
        goal_pos,
        walls,
        grid_size,
        heuristic_type="manhattan"
    ):

        if heuristic_type == "euclidean":
            heuristic = self.euclidean_distance
        else:
            heuristic = self.manhattan_distance


        frontier = []

        reached_states = set()

        start_g = 0

        start_h = heuristic(
            start_pos,
            goal_pos
        )

        start_f = (
            start_g
            + start_h
        )

        heapq.heappush(
            frontier,
            (
                start_f,
                start_g,
                start_pos,
                []
            )
        )


        while frontier:

            (
                f_cost,
                g_cost,
                current_pos,
                path_taken
            ) = heapq.heappop(frontier)


            if current_pos == goal_pos:

                return path_taken

            if current_pos in reached_states:

                continue


            reached_states.add(
                current_pos
            )

            for next_state, action in self.get_neighbors(
                current_pos,
                grid_size,
                walls
            ):

                if next_state in reached_states:

                    continue

                new_g = (
                    g_cost
                    + 1
                )

                new_h = heuristic(
                    next_state,
                    goal_pos
                )

                new_f = (
                    new_g
                    + new_h
                )


                new_path = (
                    path_taken
                    + [action]
                )


                heapq.heappush(
                    frontier,
                    (
                        new_f,
                        new_g,
                        next_state,
                        new_path
                    )
                )

        return []


    def sense_and_act(self, percept):

        if not self.plan:

            start = tuple(
                percept["agent_pos"]
            )

            food_positions = [
                tuple(food)
                for food in percept["all_food"]
            ]

            if not food_positions:

                return "Up"

            goal = min(
                food_positions,
                key=lambda food:
                self.manhattan_distance(
                    start,
                    food
                )
            )

            grid_size = tuple(
                percept["grid_size"]
            )


            walls = set(
                tuple(wall)
                for wall in percept["walls"]
            )

            if self.active_algo == "BFS":

                self.plan = self.bfs_search(
                    start,
                    goal,
                    grid_size,
                    walls
                )


            elif self.active_algo == "DFS":

                self.plan = self.dfs_search(
                    start,
                    goal,
                    grid_size,
                    walls
                )


            elif self.active_algo == "UCS":

                self.plan = self.ucs_search(
                    start,
                    goal,
                    grid_size,
                    walls
                )


            elif self.active_algo == "AStar":

                self.plan = self.astar_search(
                    start_pos=start,
                    goal_pos=goal,
                    walls=walls,
                    grid_size=grid_size,
                    heuristic_type="manhattan"
                )

        if self.plan:

            return self.plan.pop(0)

        return "Up"


if __name__ == "__main__":

    test_agent = SearchAgent()

    print(
        "Manhattan Distance:",
        test_agent.manhattan_distance(
            (0, 0),
            (3, 4)
        )
    )

    print(
        "Euclidean Distance:",
        test_agent.euclidean_distance(
            (0, 0),
            (3, 4)
        )
    )