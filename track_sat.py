import numpy as np
from skyfield.api import load, EarthSatellite, wgs84

# 1. SETUP: LOAD DATA AND DEFINE OBJECTS
ts = load.timescale()
eph = load('de421.bsp')
earth, sun = eph['earth'], eph['sun']

# Target TLE from Assignment
line1 = "1 63223U 25052P   25244.59601767  .00010814  00000-0  51235-3 0  9991"
line2 = "2 63223  97.4217 137.0451 0006365  74.2830 285.9107 15.19475170 25990"
target = EarthSatellite(line1, line2, 'Target', ts)

# Space-based Tracker Elements
tracker_epoch = ts.utc(2025, 9, 1, 0, 0, 0)
SMA, INC, ECC = 6878.0, 97.4, 0.0
RAAN, ARGP, MA0 = 72.628, 331.7425, 0.0

# Ground Tracker Location
ground_station = wgs84.latlon(+78.9066, +11.88916, elevation_m=380)


def get_tracker_state(t):
    """Calculates space-tracker position and velocity in TEME [cite: 19, 20]"""
    mu = 398600.4418
    n = np.sqrt(mu / SMA ** 3)
    dt = (t - tracker_epoch) * 86400
    ma = (MA0 * np.pi / 180 + n * dt) % (2 * np.pi)
    pos_orb = np.array([SMA * np.cos(ma), SMA * np.sin(ma), 0])
    vel_orb = np.array([-SMA * n * np.sin(ma), SMA * n * np.cos(ma), 0])
    return pos_orb, vel_orb


def get_intervals(seconds_list):
    """Groups consecutive seconds into (start, end) time intervals """
    if not seconds_list: return []
    intervals = []
    start = seconds_list[0]
    for i in range(1, len(seconds_list)):
        if seconds_list[i] != seconds_list[i - 1] + 1:
            intervals.append((start, seconds_list[i - 1]))
            start = seconds_list[i]
    intervals.append((start, seconds_list[-1]))
    return intervals


# 2. ANALYSIS LOOP (24 HOURS)
space_cross_secs = []
space_detect_secs = []
ground_cross_secs = []
ground_detect_secs = []

print("Analyzing 24-hour window at 1-second resolution...")

for s in range(86400):
    t = ts.utc(2025, 9, 1, 0, 0, s)

    # --- Space-Based Analysis ---
    t_pos = target.at(t).position.km
    s_pos, s_vel = get_tracker_state(t)
    rel_vec = t_pos - s_pos
    dist = np.linalg.norm(rel_vec)

    # FOV Check: 30 deg total
    cos_theta = np.dot(rel_vec / dist, s_vel / np.linalg.norm(s_vel))
    angle = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))

    if angle <= 15:
        space_cross_secs.append(s)
        # Detection: Sunlit AND < 1000km
        if target.at(t).is_sunlit(eph) and dist < 1000:
            space_detect_secs.append(s)

    # --- Ground-Based Analysis ---
    diff = target - ground_station
    alt, az, g_dist = diff.at(t).altaz()

    # FOR Check: 70 deg total (Elevation >= 55)
    if alt.degrees >= 55:
        ground_cross_secs.append(s)
        # Detection: Sunlit AND Station is Night
        is_sunlit = target.at(t).is_sunlit(eph)
        sun_alt = (earth + ground_station).at(t).observe(sun).apparent().altaz()[0].degrees
        if is_sunlit and sun_alt < -0.833:
            ground_detect_secs.append(s)


# 3. REPORTING
def report(label, cross_secs, detect_secs):
    print(f"\n{'=' * 10} {label} {'=' * 10}")

    cross_intervals = get_intervals(cross_secs)
    print(f"\nCROSSING EVENTS (Total: {len(cross_intervals)}):")
    if not cross_intervals:
        print("No crossings found.")
    for i, (start, end) in enumerate(cross_intervals, 1):
        t_start = ts.utc(2025, 9, 1, 0, 0, start).utc_iso()
        t_end = ts.utc(2025, 9, 1, 0, 0, end).utc_iso()
        print(f" Event {i}: Start: {t_start} | End: {t_end}")

    detect_intervals = get_intervals(detect_secs)
    print(f"\nDETECTION/VISIBLE EVENTS (Total: {len(detect_intervals)}):")
    if not detect_intervals:
        print("No detections found.")
    for i, (start, end) in enumerate(detect_intervals, 1):
        t_start = ts.utc(2025, 9, 1, 0, 0, start).utc_iso()
        t_end = ts.utc(2025, 9, 1, 0, 0, end).utc_iso()
        print(f" Event {i}: Start: {t_start} | End: {t_end}")


report("SPACE-BASED TRACKER", space_cross_secs, space_detect_secs)
report("GROUND-BASED TRACKER", ground_cross_secs, ground_detect_secs)
