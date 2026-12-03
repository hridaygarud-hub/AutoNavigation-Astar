import heapq

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from matplotlib.widgets import Button

import environment


def astar_search(warehouse, start, goal):
    """Return a shortest route and a snapshot of every A* expansion."""
    rows, columns = warehouse.shape

    def heuristic(position):
        return abs(goal[0] - position[0]) + abs(goal[1] - position[1])

    frontier = [(heuristic(start), start)]
    frontier_positions = {start}
    came_from = {start: None}
    cost_so_far = {start: 0}
    explored = set()
    search_steps = []

    while frontier:
        _, current = heapq.heappop(frontier)
        if current in explored:
            continue

        frontier_positions.discard(current)
        explored.add(current)

        if current != goal:
            for row_step, column_step in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                neighbor = (current[0] + row_step, current[1] + column_step)
                if not (0 <= neighbor[0] < rows and 0 <= neighbor[1] < columns):
                    continue
                if warehouse[neighbor] == 1 or neighbor in explored:
                    continue

                new_cost = cost_so_far[current] + 1
                if neighbor in cost_so_far and new_cost >= cost_so_far[neighbor]:
                    continue

                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(frontier, (new_cost + heuristic(neighbor), neighbor))
                frontier_positions.add(neighbor)

        search_steps.append(
            (set(explored), set(frontier_positions), current)
        )

        if current == goal:
            break

    if goal not in came_from:
        return [], search_steps

    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    return list(reversed(path)), search_steps


def animate_delivery(
    warehouse,
    start,
    package,
    delivery,
    first_leg,
    second_leg,
    first_search,
    second_search,
):
    route = first_leg + second_leg[1:]
    timeline = []
    all_explored = set()

    for label, search_steps in (
        ("Searching for package", first_search),
        ("Searching for delivery", second_search),
    ):
        for explored, frontier, current in search_steps:
            all_explored.update(explored)
            timeline.append(
                {
                    "phase": "search",
                    "label": label,
                    "explored": set(all_explored),
                    "frontier": frontier,
                    "current": current,
                    "expanded": len(explored),
                }
            )

    for frame, position in enumerate(route):
        timeline.append(
            {
                "phase": "delivery",
                "explored": set(all_explored),
                "path": route[:frame + 1],
                "position": position,
                "frame": frame,
            }
        )

    colors = ListedColormap(
        ["#F5F7FA", "#374151", "#10B981", "#F59E0B", "#2563EB"]
    )
    figure, axis = plt.subplots(figsize=(8, 8))
    figure.subplots_adjust(right=0.78, bottom=0.15)
    axis.imshow(
        warehouse,
        cmap=colors,
        origin="upper",
        vmin=0,
        vmax=4,
        interpolation="none",
    )

    axis.scatter(start[1], start[0], c="#2563EB", s=150, marker="o",
                 edgecolors="white", linewidths=1.5, zorder=5, label="Start")
    axis.scatter(package[1], package[0], c="#F59E0B", s=150, marker="s",
                 edgecolors="white", linewidths=1.5, zorder=5, label="Package")
    axis.scatter(delivery[1], delivery[0], c="#10B981", s=190, marker="*",
                 edgecolors="black", linewidths=0.8, zorder=6, label="Delivery")

    axis.set_xticks(np.arange(-0.5, warehouse.shape[1], 1), minor=True)
    axis.set_yticks(np.arange(-0.5, warehouse.shape[0], 1), minor=True)
    axis.grid(which="minor", color="#CBD5E1", linestyle="-", linewidth=0.6)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_xticks(np.arange(0, warehouse.shape[1], 2))
    axis.set_yticks(np.arange(0, warehouse.shape[0], 2))
    axis.set_xlabel("Column (y)")
    axis.set_ylabel("Row (x)")
    axis.set_aspect("equal")

    explored_artist = axis.scatter([], [], c="#C4B5FD", marker="s", s=70,
                                   alpha=0.8, zorder=2, label="Explored")
    frontier_artist = axis.scatter([], [], c="#38BDF8", marker="s", s=70,
                                   alpha=0.9, zorder=3, label="Frontier")
    current_artist = axis.scatter([], [], c="#EF4444", marker="o", s=110,
                                  edgecolors="white", linewidths=1.5,
                                  zorder=7, label="Current cell")
    trail, = axis.plot([], [], color="#7C3AED", linewidth=2, zorder=4,
                       label="Delivery route")
    robot, = axis.plot([], [], marker="o", markersize=11, color="#EF4444",
                       markeredgecolor="white", markeredgewidth=1.5,
                       zorder=8, label="Robot")
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

    def set_scatter_positions(artist, positions):
        if positions:
            artist.set_offsets([(column, row) for row, column in positions])
        else:
            artist.set_offsets(np.empty((0, 2)))

    def update(frame):
        state = timeline[frame]
        set_scatter_positions(explored_artist, state["explored"])
        frontier = state.get("frontier", set())
        set_scatter_positions(frontier_artist, frontier)

        if state["phase"] == "search":
            current = state["current"]
            set_scatter_positions(current_artist, {current})
            trail.set_data([], [])
            robot.set_data([], [])
            axis.set_title(
                f'{state["label"]}: expanded {state["expanded"]} cells'
            )
        else:
            set_scatter_positions(current_artist, set())
            path = state["path"]
            trail.set_data([point[1] for point in path],
                           [point[0] for point in path])
            position = state["position"]
            robot.set_data([position[1]], [position[0]])
            stage = (
                "Delivering package"
                if state["frame"] >= len(first_leg) - 1
                else "Going to package"
            )
            axis.set_title(
                f"{stage}: step {state['frame'] + 1}/{len(route)}"
            )

        return (
            explored_artist,
            frontier_artist,
            current_artist,
            trail,
            robot,
        )

    animation = FuncAnimation(
        figure,
        update,
        frames=len(timeline),
        interval=250,
        repeat=False,
        blit=False,
    )

    def set_speed(multiplier):
        animation.event_source.interval = max(1, int(250 / multiplier))
        figure.canvas.draw_idle()

    buttons = []
    for index, multiplier in enumerate((2, 4, 10)):
        button_axis = figure.add_axes((0.82, 0.68 - index * 0.09, 0.13, 0.06))
        button = Button(button_axis, f"{multiplier}x")

        def change_speed(event, value=multiplier):
            if event.inaxes is not None:
                set_speed(value)

        button.on_clicked(change_speed)
        buttons.append(button)

    axis.text(1.02, 0.4, "Animation speed", transform=axis.transAxes)
    figure._speed_buttons = buttons
    figure._delivery_animation = animation
    plt.show()


def main():
    for _ in range(100):
        warehouse, start, package, delivery = environment.create_warehouse(
            show_plot=False
        )
        first_leg, first_search = astar_search(warehouse, start, package)
        second_leg, second_search = astar_search(warehouse, package, delivery)
        if first_leg and second_leg:
            animate_delivery(
                warehouse,
                start,
                package,
                delivery,
                first_leg,
                second_leg,
                first_search,
                second_search,
            )
            return

    raise RuntimeError("Could not generate a warehouse with a complete delivery route.")


if __name__ == "__main__":
    main()
