import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def create_warehouse(show_plot=True):
    warehouse = np.zeros((20, 20))

    delivery_loc = (random.randint(0, 19), random.randint(0, 19))
    while delivery_loc == (0,0):
        delivery_loc = (random.randint(0, 19), random.randint(0, 19))
    warehouse[delivery_loc] = 2


    package_loc = (random.randint(0, 19), random.randint(0, 19))
    while package_loc == delivery_loc or package_loc == (0,0):
        package_loc = (random.randint(0, 19), random.randint(0, 19))
    warehouse[package_loc] = 3

    startingpoint = (0,0)
    warehouse[startingpoint] = 4

    n_obstacles = random.randint(10,20)

    for i in range(n_obstacles):
        x = random.randint(0, 19)
        y = random.randint(0, 19)
        if (x,y) != startingpoint and (x,y) != package_loc and (x,y) != delivery_loc:
            warehouse[x, y] = 1

        else:
            continue

    if not show_plot:
        return warehouse, startingpoint, package_loc, delivery_loc

    cmap = ListedColormap([
        "#F5F7FA",  # 0: Free Space
        "#374151",  # 1: Obstacle
        "#10B981",  # 2: Delivery Station
        "#F59E0B",  # 3: Package
        "#2563EB"   # 4: Starting Point
    ])

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(
        warehouse,
        cmap=cmap,
        origin="upper",
        vmin=0,
        vmax=4,
        interpolation="none"
    )

    ax.scatter(
        startingpoint[1], startingpoint[0],
        c="#2563EB",
        s=150,
        marker="o",
        edgecolors="white",
        linewidths=1.5,
        zorder=4,
        label="Robot Start (0, 0)"
    )

    ax.scatter(
        package_loc[1], package_loc[0],
        c="#F59E0B",
        s=150,
        marker="s",
        edgecolors="white",
        linewidths=1.5,
        zorder=4,
        label="Package Collection"
    )

    ax.scatter(
        delivery_loc[1], delivery_loc[0],
        c="#10B981",
        s=190,
        marker="*",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
        label="Delivery Station"
)

    ax.set_xticks(np.arange(-0.5, 20, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 20, 1), minor=True)

    ax.grid(
        which="minor",
        color="#CBD5E1",
        linestyle="-",
        linewidth=0.6
    )

    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(0, 20, 2))
    ax.set_yticks(np.arange(0, 20, 2))

    ax.set_xlabel("Column (y)")
    ax.set_ylabel("Row (x)")
    ax.set_title("20×20 Warehouse Grid")

    ax.scatter(
        [], [], c="#F5F7FA",
        s=120, marker="s",
        edgecolors="#CBD5E1",
        label="Free Space (0)"
    )

    ax.scatter(
        [], [], c="#374151",
        s=120, marker="s",
        edgecolors="#CBD5E1",
        label="Obstacle (1)"
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0,
        frameon=True
    )

    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()

    return warehouse, startingpoint, package_loc, delivery_loc