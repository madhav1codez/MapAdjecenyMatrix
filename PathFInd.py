import numpy as np
import math
import matplotlib.pyplot as plt

# -----------------------------
# 1. Building Coordinates
# -----------------------------
coords = {
"Moonstone": (530,70),
"Topaz": (470,150),
"Emerald_M": (610,160),
"Emerald_F": (610,270),
"Clubhouse": (500,310),
"Velammal_School": (360,330),
"Ruby_N": (610,420),
"Ruby_M": (610,520),
"Sapphire": (340,430),
"Sapphire_1": (420,430),
"Coral": (320,510),
"Citrine": (320,610),
"Woods": (460,560),
"Jade": (650,540),
"The_Park": (770,520),
"Garnet": (450,700),
"Amber": (560,700),
"Amethyst": (660,700),
"MPH": (560,740),
"Sky_Villa": (650,800),
"Jasper": (520,815)
}

# -----------------------------
# 2. Road Network (Waypoints)
# -----------------------------
road_coords = {
    # Top junction under Moonstone
    "R_T_Mid": (530, 110), "R_T_Left": (460, 110), "R_T_Right": (670, 110),
    # Vertical Central Road
    "R_C1": (530, 220), "R_C2": (530, 310), "R_C3": (530, 400), "R_C4": (530, 490),
    "R_C5": (560, 600), "R_C6": (610, 700), "R_C7": (610, 760), "R_C8": (610, 830),
    # Vertical Eastern Road
    "R_E1": (670, 220), "R_E2": (670, 310), "R_E3": (670, 400), "R_E4": (690, 490),
    "R_E5": (700, 600), "R_E6": (720, 700), "R_E7": (690, 760), "R_E8": (690, 830),
    # Vertical Western Road
    "R_W1": (460, 220), "R_W2": (430, 310), "R_W3": (430, 400), "R_W4": (430, 490),
    "R_W5": (430, 600), "R_W6": (400, 680),
    # Leftmost Vertical Road (Velammal -> Citrine)
    "R_L1": (260, 280), "R_L2": (260, 400), "R_L3": (260, 490), "R_L4": (260, 600),
    "R_L5": (260, 680), "R_L0_R": (450, 280),
    # Bottom Horizontal (under Garnet/Amber/Amethyst)
    "R_B1": (400, 760), "R_B2": (500, 760),
    # Jasper Loop
    "R_J1": (480, 830), "R_J2": (540, 830)
}

road_edges = [
    # Top horizontal
    ("R_T_Left", "R_T_Mid"), ("R_T_Mid", "R_T_Right"),
    # Central Vertical Connections
    ("R_T_Mid", "R_C1"), ("R_C1", "R_C2"), ("R_C2", "R_C3"), ("R_C3", "R_C4"), 
    ("R_C4", "R_C5"), ("R_C5", "R_C6"), ("R_C6", "R_C7"), ("R_C7", "R_C8"),
    # East Vertical Connections
    ("R_T_Right", "R_E1"), ("R_E1", "R_E2"), ("R_E2", "R_E3"), ("R_E3", "R_E4"),
    ("R_E4", "R_E5"), ("R_E5", "R_E6"), ("R_E6", "R_E7"), ("R_E7", "R_E8"),
    ("R_C8", "R_E8"), ("R_C7", "R_E7"),
    # West Vertical Connections
    ("R_T_Left", "R_W1"), ("R_W1", "R_W2"), ("R_W2", "R_W3"), ("R_W3", "R_W4"),
    ("R_W4", "R_W5"), ("R_W5", "R_W6"),
    # Cross connections Center-to-West
    ("R_W1", "R_C1"), ("R_W2", "R_C2"), ("R_W3", "R_C3"), ("R_W4", "R_C4"),
    # Left Loop Connections
    ("R_L1", "R_L0_R"), ("R_L0_R", "R_W2"),
    ("R_L2", "R_W3"), ("R_L3", "R_W4"), ("R_L4", "R_W5"), ("R_L5", "R_W6"),
    ("R_L1", "R_L2"), ("R_L2", "R_L3"), ("R_L3", "R_L4"), ("R_L4", "R_L5"),
    # Bottom network around Garnet/Amber/Jasper
    ("R_L5", "R_B1"), ("R_W6", "R_B1"),
    ("R_B1", "R_B2"), ("R_B2", "R_C7"),
    ("R_B2", "R_J1"), ("R_J1", "R_J2"), ("R_J2", "R_C7")
]

# -----------------------------
# 3. Merge Graph and Connect Buildings
# -----------------------------
all_coords = {**coords, **road_coords}
all_edges = road_edges.copy()

def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

# Automatically connect each building to its closest road waypoint
for b_name, b_pos in coords.items():
    closest_road = None
    min_d = float('inf')
    for r_name, r_pos in road_coords.items():
        d = dist(b_pos, r_pos)
        if d < min_d:
            min_d = d
            closest_road = r_name
    all_edges.append((b_name, closest_road))

nodes = list(all_coords.keys())
n = len(nodes)
index = {node: i for i, node in enumerate(nodes)}

# -----------------------------
# 4. Adjacency Matrix & Shortest Paths
# -----------------------------
A = np.full((n, n), np.inf)

for i in range(n):
    A[i][i] = 0

for a, b in all_edges:
    i = index[a]
    j = index[b]
    # Use spatial distance as edge weight
    d = dist(all_coords[a], all_coords[b])
    A[i][j] = d
    A[j][i] = d

# Floyd-Warshall to find shortest paths across the entire network
for k in range(n):
    for i in range(n):
        for j in range(n):
            if A[i][j] > A[i][k] + A[k][j]:
                A[i][j] = A[i][k] + A[k][j]

# Extract only the building-to-building shortest path matrix
building_names = list(coords.keys())
b_indices = [index[b] for b in building_names]
A_buildings = A[np.ix_(b_indices, b_indices)]

print("\nShortest paths between buildings:")
print(np.round(A_buildings, 2))

# -----------------------------
# 5. Visualization
# -----------------------------
plt.figure(figsize=(10, 10))

# Plot road segments
for a, b in all_edges:
    x1, y1 = all_coords[a]
    x2, y2 = all_coords[b]
    if a in road_coords and b in road_coords:
        # Main roads in thick gray
        plt.plot([x1, x2], [y1, y2], color='gray', linewidth=4, alpha=0.5, zorder=1)
    else:
        # Building 'driveways' (connection to nearest road) as thin dark lines
        plt.plot([x1, x2], [y1, y2], color='black', linestyle=':', linewidth=1.5, alpha=0.5, zorder=1)

# Plot road nodes/waypoints
for r_name, (x, y) in road_coords.items():
    plt.scatter(x, y, color='darkgray', s=10, zorder=2)

# Plot buildings
for node, (x, y) in coords.items():
    plt.scatter(x, y, color='red', s=50, zorder=3)
    plt.text(x + 5, y + 5, node, fontsize=9, zorder=4, weight='bold')

plt.gca().invert_yaxis()
plt.title("Map Graph with Realistic Road Network Overlay")
plt.axis('off')
plt.show()
